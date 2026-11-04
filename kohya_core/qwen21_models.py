"""Project-specific Qwen Image 2.1 component paths."""
from pathlib import Path

KEYS = ("dit", "vae", "te", "training_adapter", "speed_lora")
REQUIRED = ("dit", "vae", "te", "training_adapter")

def settings(config=None):
    values = (config or {}).get("qwen21_fz_models") or {}
    return {k: values[k].strip() for k in KEYS if isinstance(values.get(k), str)}

def validate(core, path, key):
    if key not in KEYS or not path or not Path(path).is_file():
        raise ValueError("文件不存在，请重新选择。")
    if Path(path).suffix.lower() != ".safetensors" or not core._safetensors_complete(path):
        raise ValueError("文件不是完整的 safetensors，请重新选择。")
    return "文件完整性检查通过；请确认组件类型与 Qwen-Image-2.1 匹配"

def rows(core, selection=None):
    selection = selection or {}
    defaults = core.qwen21_fz_model_files()
    root = Path(core.qwen21_fz_models_dir())
    result = {}
    for key, entry in core.QWEN21_FZ_MODEL_LINKS.items():
        manual = key in selection
        path = selection[key] if manual else (defaults.get(key) or str(root / entry[0]))
        disabled = manual and not path
        error, detail, present = "", "未准备", False
        if not disabled:
            try:
                detail = validate(core, path, key); present = True
            except (ValueError, OSError) as exc:
                if manual or Path(path).exists(): error = str(exc)
        result[key] = dict(path=path, present=present, error=error, detail=detail, manual=manual, disabled=disabled)
    return result

def files(core, selection=None):
    return {k: v["path"] if v["present"] else None for k,v in rows(core, selection).items()}

def missing(core, selection=None):
    state = rows(core, selection)
    return [state[k]["error"] or "缺少 " + core.QWEN21_FZ_MODEL_LINKS[k][1] for k in REQUIRED if not state[k]["present"]]
