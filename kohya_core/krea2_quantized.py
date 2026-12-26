"""Decode supported Krea 2 RAW files to a reusable BF16 training checkpoint."""
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import tempfile

from .h3_models import _header
from .krea2_models import QUANT_LABELS, _FLOATS


def decoded_layout(header, formats):
    tensors = {name: item for name, item in header.items() if name != "__metadata__"}
    descriptors = dict(formats)
    for name, item in tensors.items():
        if name.endswith(".weight") and item["dtype"] in {"F8_E4M3", "F8_E4M3FN", "F8_E5M2"}:
            fmt = "float8_e5m2" if item["dtype"] == "F8_E5M2" else "float8_e4m3fn"
            descriptors.setdefault(name[:-7], {"format": fmt})

    skipped, labels, decoded = set(), set(), {}
    for name, descriptor in descriptors.items():
        fmt = descriptor["format"]
        if fmt not in QUANT_LABELS:
            raise ValueError("Krea 2 暂未支持这类预量化格式：" + fmt)
        weight = tensors.get(name + ".weight", {})
        scale = tensors.get(name + ".weight_scale", {})
        shape = weight.get("shape", [])
        if len(shape) != 2 or not all(shape):
            raise ValueError("量化权重不是有效的二维矩阵：" + name)
        rows, columns = shape
        if fmt == "nvfp4":
            scale_two = tensors.get(name + ".weight_scale_2", {})
            if (weight.get("dtype") != "U8" or columns % 8
                    or scale.get("dtype") not in {"U8", "F8_E4M3", "F8_E4M3FN"}
                    or scale.get("shape") != [math.ceil(rows / 128) * 128, math.ceil(columns / 32) * 4]
                    or scale_two.get("dtype") not in _FLOATS or math.prod(scale_two.get("shape", [0])) != 1
                    or name + ".pre_quant_scale" in tensors):
                raise ValueError("NVFP4 权重缺少兼容的双层缩放或使用了未支持的布局：" + name)
            shape = descriptor.get("orig_shape", [rows, columns * 2])
            if (not isinstance(shape, list) or len(shape) != 2 or any(type(n) is not int or n <= 0 for n in shape)
                    or rows != math.ceil(shape[0] / 16) * 16 or columns != math.ceil(shape[1] / 16) * 8):
                raise ValueError("NVFP4 原始矩阵尺寸不匹配：" + name)
        elif fmt == "convrot_w4a4":
            group = descriptor.get("convrot_groupsize", 256)
            if (weight.get("dtype") != "I8" or scale.get("dtype") not in _FLOATS
                    or scale.get("shape") not in ([rows], [rows, 1])
                    or type(group) is not int or group not in (16, 64, 256, 1024) or columns * 2 % group
                    or descriptor.get("quant_group_size", 64) != 64):
                raise ValueError("INT4 ConvRot 缩放或分组不兼容：" + name)
            shape = [rows, columns * 2]
        else:
            wanted = ({"I8"} if fmt == "int8_tensorwise" else {"F8_E5M2"} if fmt == "float8_e5m2"
                      else {"F8_E4M3", "F8_E4M3FN"})
            if (weight.get("dtype") not in wanted or scale.get("dtype") not in _FLOATS
                    or scale.get("shape") not in ([], [1], [1, 1], [rows], [rows, 1])):
                raise ValueError("量化权重缺少兼容的缩放：" + name)
            if fmt == "int8_tensorwise" and descriptor.get("convrot"):
                group = descriptor.get("convrot_groupsize", 256)
                if type(group) is not int or group not in (4, 16, 64, 256, 1024) or columns % group:
                    raise ValueError("INT8 ConvRot 分组与权重尺寸不匹配：" + name)
                if descriptor.get("convrot_signs") or descriptor.get("convrot_seed"):
                    raise ValueError("此 INT8 ConvRot 权重使用了未支持的旋转方式：" + name)
        skipped.update(name + "." + suffix for suffix in ("comfy_quant", "weight_scale", "weight_scale_2", "input_scale"))
        labels.add(QUANT_LABELS[fmt])
        decoded[name + ".weight"] = shape

    layout = {}
    entries = {}
    for name, item in tensors.items():
        if name in skipped:
            continue
        if name not in decoded and item["dtype"] not in _FLOATS:
            raise ValueError("无法识别底模的量化权重：" + name)
        output = name.removeprefix("diffusion_model.")
        if output in layout:
            raise ValueError("底模存在重复的权重：" + output)
        shape = decoded.get(name, item["shape"])
        layout[output] = {"dtype": "BF16", "shape": shape}
        entries[output] = [name, descriptors.get(name[:-7]) if name in decoded else None]
    return layout, entries, sorted(labels)


# The app can be frozen and has no torch. Run this worker with the selected
# Fizgig Python and its existing safetensors, ConvRot and comfy-kitchen loaders.
_DECODE_WORKER = r"""
import json
from pathlib import Path
import sys

import torch
from safetensors import safe_open

source, temp, spec, engine_src = sys.argv[1:]
sys.path.insert(0, engine_src)
plan = json.loads(Path(spec).read_text(encoding="utf-8"))
header, entries = plan["header"], plan["entries"]
raw = json.dumps(header, separators=(",", ":")).encode("utf-8")
raw += b" " * (-len(raw) % 8)
with safe_open(source, framework="pt", device="cpu") as model, open(temp, "wb") as out:
    out.write(len(raw).to_bytes(8, "little"))
    out.write(raw)
    for index, (name, (original, descriptor)) in enumerate(entries.items(), 1):
        weight = model.get_tensor(original)
        if descriptor:
            module = original.removesuffix(".weight")
            scale = model.get_tensor(module + ".weight_scale")
            fmt = descriptor["format"]
            if fmt == "nvfp4":
                from comfy_kitchen import dequantize_nvfp4
                scale_two = model.get_tensor(module + ".weight_scale_2").float().reshape(())
                weight = dequantize_nvfp4(weight, scale_two, scale.view(torch.float8_e4m3fn),
                                          output_type=torch.bfloat16)
                rows, columns = header[name]["shape"]
                weight = weight[:rows, :columns]
            elif fmt == "int8_tensorwise":
                from fizgig.minimax.convrot import dequantize_int8_convrot
                weight = dequantize_int8_convrot(weight, scale, descriptor)
            elif fmt == "convrot_w4a4":
                from comfy_kitchen import dequantize_convrot_w4a4_weight
                weight = dequantize_convrot_w4a4_weight(weight, scale,
                                                          descriptor.get("convrot_groupsize", 256),
                                                          output_dtype=torch.bfloat16)
            else:
                weight = weight.float() * scale.float().reshape(-1, 1)
        if list(weight.shape) != header[name]["shape"]:
            raise ValueError("Krea 2 weight shape after decoding: " + name)
        data = weight.to(torch.bfloat16).contiguous().reshape(-1).view(torch.uint8)
        out.write(memoryview(data.numpy()))
        if index == 1 or index % 16 == 0 or index == len(entries):
            print(f"[Krea 2] BF16 底模转换 {index}/{len(entries)} 个张量", flush=True)
"""


def prepare(core, record, path, env, log):
    source = Path(path).resolve()
    state = source.stat()
    identity = (str(source), state.st_size, state.st_mtime_ns, state.st_ctime_ns)
    header, formats = _header(*identity)
    if not formats and all(item["dtype"] in _FLOATS for name, item in header.items() if name != "__metadata__"):
        return path
    layout, entries, labels = decoded_layout(header, formats)
    decoded_bytes = 0
    for item in layout.values():
        start = decoded_bytes
        decoded_bytes += math.prod(item["shape"]) * 2
        item["data_offsets"] = [start, decoded_bytes]
    cache = Path(core.data_sub("cache", "krea2_decoded"))
    cache.mkdir(parents=True, exist_ok=True)
    fingerprint = hashlib.sha256(json.dumps(("bf16-v1", identity)).encode()).hexdigest()
    target = cache / (fingerprint + ".safetensors")
    if core._safetensors_complete(str(target)):
        log("[Krea 2] 复用已解码的 BF16 底模。")
        return str(target)
    if shutil.disk_usage(cache).free < decoded_bytes + 64 * 1024**2:
        raise RuntimeError("Krea 2 首次解码需要约 %.1f GB 可用空间。缓存目录：%s" % (decoded_bytes / 1e9, cache))
    worker_env = dict(env)
    worker_env.update(PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    log("[Krea 2] 正在将 %s 解码为 BF16（约 %.1f GB），转换成功后可复用。" % (" + ".join(labels), decoded_bytes / 1e9))
    with tempfile.TemporaryDirectory(prefix="decode-", dir=cache) as tmp:
        output = Path(tmp) / "weights.safetensors"
        plan = Path(tmp) / "plan.json"
        worker = Path(tmp) / "decode.py"
        plan.write_text(json.dumps({"header": layout, "entries": entries}), encoding="utf-8")
        worker.write_text(_DECODE_WORKER, encoding="utf-8")
        args = [record["python"], "-u", str(worker), str(source), str(output), str(plan),
                str((Path(record["source"]) / "src").resolve())]
        if core.run_stream(args, cwd=record["source"], env=worker_env, logf=log):
            raise RuntimeError("Krea 2 底模解码失败，请检查日志和文件格式。")
        core.check_stop()
        current = source.stat()
        if (current.st_size, current.st_mtime_ns, current.st_ctime_ns) != identity[1:]:
            raise RuntimeError("底模文件在解码期间发生变化，请重新启动训练。")
        if not core._safetensors_complete(str(output)):
            raise RuntimeError("Krea 2 解码缓存不完整。")
        try:
            os.replace(output, target)
        except PermissionError:
            if not core._safetensors_complete(str(target)):
                raise
    return str(target)
