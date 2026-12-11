"""Local Ideogram 4.6 components for the pinned Fizgig LoRA entry."""
from pathlib import Path

from .zimage_models import read_header


LINKS = {
    "dit": ("ideogram_4.6_bf16.safetensors", "Ideogram 4.6 Dev BF16 底模",
            "https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy/tree/main/diffusion_models"),
    "te": ("qwen3vl_8b_bf16.safetensors", "Qwen3-VL-8B 文本编码器（与 Qwen-Image-2.1 共用）",
           "https://huggingface.co/Comfy-Org/Qwen-Image-2.1/tree/main/text_encoders"),
    "vae": ("flux2-vae.safetensors", "FLUX.2 VAE（与 Klein 共用）",
            "https://huggingface.co/Comfy-Org/flux2-klein/tree/main/split_files/vae"),
    "training_adapter": ("fizgig_ideogram_4.6_training_adapter_v2.safetensors", "Fizgig Ideogram 4.6 V2 训练适配器",
                         "https://huggingface.co/ShootTheSound/Fizgig-Ideogram-4.6-Training-Adapter"),
}


def models_dir(core):
    return str(Path(core.KIT_DIR) / "models" / "ideogram46")


def settings(config=None):
    values = (config or {}).get("ideogram46_models")
    if not isinstance(values, dict):
        return {}
    return {key: values[key].strip() for key in LINKS if isinstance(values.get(key), str) and values[key].strip()}


def validate(core, path, key):
    if key not in LINKS or Path(path).suffix.lower() != ".safetensors":
        raise ValueError("请选择完整的 safetensors 模型文件。")
    if key == "dit":
        weights = {name.removeprefix("diffusion_model."): tensor for name, tensor in read_header(path).items()}
        required = ("ref_latent_proj.weight", "llm_cond_proj.weight", "layers.33.attention.qkv.weight")
        if any(weights.get(name, {}).get("dtype") != "BF16" for name in required):
            raise ValueError("请选择 Ideogram 4.6 Dev 的 ComfyUI 单文件 BF16 底模。")
        return "Ideogram 4.6 Dev BF16 底模检查通过"
    if not core._safetensors_complete(path):
        raise ValueError("请选择完整的 safetensors 模型文件。")
    return "文件完整性检查通过；请确认与本行所列组件匹配"


def rows(core, selection=None):
    selection = selection or {}
    directory = Path(models_dir(core))
    shared = {"te": Path(core.qwen21_fz_models_dir()), "vae": Path(core.flux2_models_dir())}
    result = {}
    for key, (filename, _label, _url) in LINKS.items():
        manual = key in selection
        path = Path(selection[key]) if manual else directory / filename
        if not manual and not path.is_file() and key in shared:
            candidate = shared[key] / filename
            if candidate.is_file():
                path = candidate
        error, detail = "", ""
        if path.is_file() or manual:
            try:
                detail = validate(core, str(path), key)
            except (ValueError, OSError) as exc:
                error = str(exc)
        result[key] = {"path": str(path), "present": bool(detail), "manual": manual, "error": error, "detail": detail}
    return result


def files(core, selection=None):
    return {key: row["path"] if row["present"] else None for key, row in rows(core, selection).items()}


def missing(core, selection=None):
    return [row["error"] or "缺少 " + LINKS[key][1] for key, row in rows(core, selection).items() if not row["present"]]
