"""Remember model selections independently of project datasets and training options."""
import json
from pathlib import Path
import time

from .storage import atomic_json_write, STORAGE_LOCK


COMPONENTS = {
    'moss_fz': ('moss_models', ('dit', 'sft_dit', 'heal_dit', 'te', 'vae', 'preview_checkpoint')),
    'qwen21_fz': ('qwen21_fz_models', ('dit', 'vae', 'te', 'training_adapter', 'speed_lora')),
    'zimage_fz': ('zimage_fz_models', ('dit', 'te', 'vae', 'training_adapter')),
    'krea2_fz': ('krea2_models', ('raw', 'turbo', 'vae', 'te', 'te_fp8', 'text_encoder')),
    'h3_fz': ('h3_models', ('dit', 'te', 'video_vae', 'audio_vae', 'training_adapter', 'turbo_lora')),
    'zimage': ('at_model', ('local_dir', 'text_encoder_path', 'vae_path', 'model_id', 'arch', 'label')),
}


def _scope(config):
    mode = config.get('mode', 'character')
    return 'kohya:' + str(config.get('base_type') or 'sdxl') if mode in (
        'character', 'style', 'concept') else mode


def _selection(config):
    result = {}
    if isinstance(config.get('base_model'), str):
        result['base_model'] = config['base_model'].strip()
    field, keys = COMPONENTS.get(config.get('mode'), ('', ()))
    values = config.get(field)
    if isinstance(values, dict):
        result[field] = {key:values[key].strip() for key in keys if isinstance(values.get(key), str)}
    return result


def _existing(selection):
    result = {}
    base = selection.get('base_model')
    if base and Path(base).is_file():
        result['base_model'] = base
    for field, values in selection.items():
        if not isinstance(values, dict):
            continue
        valid = {key:path for key,path in values.items() if key not in (
            'text_encoder', 'model_id', 'arch', 'label') and (
                path == '' or (Path(path).exists() if key == 'local_dir' else Path(path).is_file()))}
        if field == 'krea2_models' and values.get('text_encoder') in ('auto', 'te', 'te_fp8'):
            choice = values['text_encoder']
            if choice == 'auto' or valid.get(choice):
                valid['text_encoder'] = choice
        if field == 'at_model' and valid.get('local_dir'):
            valid.update({key:values[key] for key in ('model_id', 'arch', 'label') if key in values})
        if valid:
            result[field] = valid
    return result


def _has_path(selection):
    return bool(selection.get('base_model')) or any(
        path for field, values in selection.items() if isinstance(values, dict)
        for key, path in values.items() if key not in ('text_encoder', 'model_id', 'arch', 'label'))


def _store(directory):
    return Path(directory) / '.settings' / 'model_paths.json'


def _read(path):
    try:
        value = json.loads(path.read_text(encoding='utf-8-sig'))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def remember(project_file, config, previous=None):
    """Called only after a successful project save; unrelated edits keep recency intact."""
    selection = _selection(config)
    if previous is None and not _has_path(selection):
        return
    path = _store(Path(project_file).parent)
    scope = _scope(config)
    with STORAGE_LOCK:
        stored = _read(path)
        if previous is not None and _scope(previous) == scope and _selection(previous) == selection:
            if scope in stored or not _has_path(selection):
                return
        stored[scope] = {'updated': time.time_ns(), 'models': selection}
        atomic_json_write(path, stored)


def inherit(directories, config):
    """Return defaults for a new project; explicit imported configurations bypass this."""
    scope = _scope(config)
    records = [_read(_store(directory)).get(scope) for directory in directories]
    records = [record for record in records if isinstance(record, dict) and isinstance(record.get('models'), dict)]
    if records:
        selection = max(records, key=lambda record: record.get('updated', 0))['models']
    else:
        # Upgrade compatibility: old projects already contain the selected files.
        candidates = []
        for directory in directories:
            for path in Path(directory).glob('*.json'):
                saved = _read(path)
                if _scope(saved) == scope and _has_path(_existing(_selection(saved))):
                    candidates.append((str(saved.get('updated', '')), path.stat().st_mtime_ns, _selection(saved)))
        selection = max(candidates, key=lambda entry: entry[:2])[2] if candidates else {}
    return {**config, **_existing(selection)}
