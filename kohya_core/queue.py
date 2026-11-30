# -*- coding: utf-8 -*-
"""训练队列（v1）：把已保存项目排成一队，逐项“预处理 → 训练”自动跑。

- 仅运行期有效、不持久化；可跨引擎混排（第 1~4 引擎项目都能进队列）；
- 视频（H3）模式 v1 不入队；
- 停止 = 安全停掉当前项并中止整队（由窗口层调 stop_active_process / StopRequested）；
- 失败项跳过、由队列窗口收集汇总并可重新入队。

运行期懒 import Kohya一键工具，避免模块加载期循环依赖。
"""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from .project_config import image_preprocess_options, run_training

__all__ = ["params_from_project", "run_queue_item"]


def params_from_project(name):
    """从已保存项目 json 重建训练参数（缺失的高级参数交给各引擎默认值兜底）。"""
    from kohya_core.paths import load_project
    data = load_project(name)
    if not data:
        raise ValueError("项目不存在或已损坏：%s" % name)
    import Kohya一键工具 as K
    from kohya_core.project_config import training_params
    return training_params(K, data, name)


def run_queue_item(name, logf=print):
    """跑单个项目：预处理 → 训练。返回 (ok, msg)。

    引擎层的中断（StopRequested / 异常）会向上抛，由队列窗口统一处理
    （StopRequested=停止整队；Exception=跳过该项记入失败）。
    """
    import Kohya一键工具 as K
    p = params_from_project(name)
    mode = p["mode"]
    if mode == "video":
        return False, "视频 LoRA 暂不支持入队"
    K.check_stop()
    if p.get("training_kind") == "slider":
        from kohya_core.slider_training import train
        train(K, K.load_project(name), name, logf)
        return True, "产物已生成，待查看效果"
    if mode in ("character", "style", "concept") and not p.get("base_model"):
        return False, "第一引擎项目缺底模（base_model）"
    if not p.get("raw_dir") or not os.path.isdir(p["raw_dir"]):
        return False, "项目缺少有效的素材文件夹"

    if mode == "h3_fz":
        report = K.prepare_h3_dataset(p, logf)
        count = int(report["summary"].get("total", 0))
    else:
        with TemporaryDirectory(prefix="kohya_queue_") as directory:
            report_path = Path(directory) / "preprocess.json"
            options = image_preprocess_options(K, p, str(report_path))
            K.preprocess(logf, **options)
            K.check_stop()
            if report_path.is_file():
                report = json.loads(report_path.read_text(encoding="utf-8"))
                count = int(report.get("ok", 0) or 0) + int(report.get("skipped_existing", 0) or 0)
            else:
                count = K.count_images(K.dataset_train_dir(options["dataset_mode"], name))
    K.check_stop()
    minimum = K.MIN_IMAGES.get(mode, 15)
    if count < minimum:
        return False, "预处理后有 %d 个可用样本，至少需要 %d 个。" % (count, minimum)
    if mode != "h3_fz":
        from .lora_continue import inherit_masks
        from .loss_masks import prepare_training_masks
        inherit_masks(K, p, logf)
        prepare_training_masks(K, p, logf)
    K.check_stop()
    logf("[队列] 预处理完成，开始训练…")
    run_training(K, p, logf, vram_gb=K.detect_vram_gb())
    try:
        K.export_project_named_lora(mode, name, logf=logf,
                                    prefer_prefix=p.get("output_name") or K.output_name_for(mode, p.get("style_preset")))
    except Exception as exc:
        logf("[队列] 按项目名导出成品失败：%s" % exc)
    return True, "完成"
