"""Exercise the app's actual Anima command-building branches without a GPU."""
import ast
from pathlib import Path
import tempfile
import unittest
from kohya_core.anima_training import text_encoder_args

ROOT = Path(__file__).resolve().parents[1]


class AnimaTextEncoderTests(unittest.TestCase):
    def command(self, enabled):
        source = ast.parse((ROOT / 'Kohya一键工具.py').read_text(encoding='utf-8-sig'))
        train = next(node for node in source.body if isinstance(node, ast.FunctionDef) and node.name == 'train')
        branches = [node for node in train.body if isinstance(node, ast.If) and (
            ast.unparse(node.test) in ("not train_te", "not train_te or family == 'anima'", "family == 'flux'"))]
        self.assertEqual(len(branches), 2)
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'sd-scripts/networks/lora_anima.py'; path.parent.mkdir(parents=True)
            path.write_text('class LoRANetwork:\n    TEXT_ENCODER_TARGET_REPLACE_MODULE = ["Qwen3Attention", "Qwen3MLP"]',encoding='utf-8')
            args = text_encoder_args({'train_text_encoder':enabled,'te_lr':'5e-5'}, root)
        namespace = dict(cmd=[], train_te=enabled, family='anima', vram_gb=8, kdir='', vpy='',
            logf=lambda text:None, text_encoder_cli=args,
            _patch_anima_vae_fp32=lambda *args:None, _patch_musubi_offload_device=lambda *args:None,
            _ensure_anima_components=lambda *args:('qwen','vae'), _anima_verify_qwen3_loader=lambda *args:None,
            _amd_is_gfx103x=lambda:False)
        exec(compile(ast.Module(body=branches,type_ignores=[]),'<app Anima command branches>','exec'), namespace)
        return namespace['cmd']

    def test_enabled_uses_te_lr_without_frozen_flags(self):
        command = self.command(True)
        self.assertNotIn('--network_train_unet_only', command)
        self.assertNotIn('--cache_text_encoder_outputs', command)
        self.assertIn('--text_encoder_lr=5e-5', command)

    def test_dit_only_keeps_cache(self):
        command = self.command(False)
        self.assertIn('--network_train_unet_only', command)
        self.assertIn('--cache_text_encoder_outputs', command)
        self.assertFalse(any(arg.startswith('--text_encoder_lr=') for arg in command))

    def test_old_kernel_and_zero_lr_do_not_silently_freeze(self):
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaisesRegex(ValueError, '更新第一引擎'):
                text_encoder_args({'train_text_encoder':True, 'te_lr':'5e-5'}, root)
            self.assertEqual(text_encoder_args({'train_text_encoder':False},root), ['--cache_text_encoder_outputs'])
            path = Path(root) / 'sd-scripts/networks/lora_anima.py'; path.parent.mkdir(parents=True)
            path.write_text('TEXT_ENCODER_TARGET_REPLACE_MODULE = ["Qwen3Attention", "Qwen3MLP"]',encoding='utf-8')
            with self.assertRaisesRegex(ValueError, '学习率'):
                text_encoder_args({'train_text_encoder':True,'te_lr':'0'},root)
            self.assertEqual(text_encoder_args({'train_text_encoder':True},root), ['--text_encoder_lr=0.00015'])

    def test_preflight_reports_actual_te_training_and_rejects_old_kernel(self):
        from tests.test_modern_training import FakeCore, _write_safetensors
        from tests.bridge_fixture import ModernUIBridge
        with tempfile.TemporaryDirectory() as root:
            core = FakeCore(root)
            base = Path(root) / 'anima-base.safetensors'
            _write_safetensors(base, [('test.weight',0,1)])
            core.project.update(mode='concept', base_type='anima', base_model=str(base),
                                unet_only=False, params={'te_lr':'5e-5'})
            bridge = ModernUIBridge(core)
            failed = bridge.prepare_training('test')
            self.assertFalse(failed['ok'])
            self.assertIn('更新第一引擎', failed['error'])
            module = Path(root) / 'kohya/sd-scripts/networks/lora_anima.py'; module.parent.mkdir(parents=True)
            module.write_text('TEXT_ENCODER_TARGET_REPLACE_MODULE = ["Qwen3Attention", "Qwen3MLP"]',encoding='utf-8')
            result = bridge.prepare_training('test')
            self.assertTrue(result['ok'], result)
            self.assertTrue(result['plan']['config_summary']['train_text_encoder'])
            self.assertIn('Qwen3', result['plan']['training_target'])
            te = next(row for row in result['plan']['execution_summary'] if row['label']=='文本编码器训练')
            self.assertIn('参与训练', te['value'])
            self.assertNotIn('不参与', te['value'])


if __name__ == '__main__': unittest.main()
