"""Anima text-encoder LoRA policy; no tensor or GPU imports."""
from pathlib import Path
import ast
import math


def text_encoder_args(params, kohya_dir):
    if not params.get('train_text_encoder', True):
        return ['--cache_text_encoder_outputs']
    path = Path(kohya_dir) / 'sd-scripts' / 'networks' / 'lora_anima.py'
    try:
        tree = ast.parse(path.read_text(encoding='utf-8-sig'))
        targets = [ast.literal_eval(node.value) for node in ast.walk(tree)
                   if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name)
                       and target.id == 'TEXT_ENCODER_TARGET_REPLACE_MODULE' for target in node.targets)]
    except (OSError, SyntaxError, ValueError):
        targets = []
    if not any(isinstance(value, (list, tuple)) and 'Qwen3Attention' in value and 'Qwen3MLP' in value for value in targets):
        raise ValueError('当前 Kohya 内核未检测到 Anima Qwen3 LoRA 支持。请更新第一引擎，或勾选“只训练 UNet / DiT”。')
    rate = params.get('te_lr', 1.5e-4)
    lr = float(rate or 0)
    if not math.isfinite(lr) or lr <= 0:
        raise ValueError('启用 Anima 文本编码器训练时，其学习率必须为大于 0 的有限数值。')
    return [f'--text_encoder_lr={rate}']
