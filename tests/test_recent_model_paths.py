"""New-project defaults use saved selections without copying project training data."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from kohya_core import paths
from tests.bridge_fixture import ModernUIBridge
from tests.test_modern_training import ProjectCreationCore


class RecentModelPathsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.projects = self.root / 'projects'
        self.projects.mkdir()
        for attribute, value in (
            ('projects_dir', lambda: str(self.projects)),
            ('_project_path', lambda name: str(self.projects / (name + '.json'))),
            ('_known_data_roots', lambda: [str(self.root)]),
        ):
            mocked = patch.object(paths, attribute, value)
            mocked.start()
            self.addCleanup(mocked.stop)
        self.core = ProjectCreationCore()
        self.core.save_project = paths.save_project
        self.core.load_project = paths.load_project
        self.core.list_projects = paths.list_projects
        # Bind the same public core API that the application imports from paths.
        if hasattr(paths, 'inherit_model_paths'):
            self.core.inherit_model_paths = paths.inherit_model_paths

    def model(self, name):
        result = self.root / name
        result.write_bytes(b'test model')
        return str(result)

    def create(self, name='new', template='Anima', **kwargs):
        result = ModernUIBridge(self.core).create_project(name, template, **kwargs)
        self.assertTrue(result['ok'], result)
        return paths.load_project(name)

    def test_remembers_base_across_restart_and_training_purpose(self):
        model = self.model('anima.safetensors')
        self.assertTrue(paths.save_project('old', dict(mode='character', base_type='anima',
            base_model=model, raw_dir='private-images', trigger='old-trigger', output_dir='old-output',
            initial_lora='old-lora', params={'rank':99})))
        config = self.create(mode_override='style')
        self.assertEqual(config.get('base_model'), model)
        self.assertEqual(config['mode'], 'style')
        for key in ('raw_dir', 'trigger', 'output_dir', 'initial_lora'):
            self.assertFalse(config.get(key), key)
        self.assertNotIn('rank', config['params'])
        self.core.preset_for = lambda *_: {}
        self.core.normalize_crop_ratio = lambda value: value
        self.core.ARCH_INFO = {'anima': {}}
        params = ModernUIBridge(self.core)._classic_training_params(config, 'new')
        self.assertEqual(params['base_model'], model)

    def test_architecture_and_engine_are_isolated(self):
        model = self.model('anima.safetensors')
        paths.save_project('old', dict(mode='character', base_type='anima', base_model=model))
        self.assertFalse(self.create('sdxl', 'SDXL').get('base_model'))
        self.assertFalse(self.create('fizgig', 'Anima LoRA（Fizgig）').get('base_model'))

    def test_deleted_model_is_not_inherited(self):
        model = self.model('anima.safetensors')
        paths.save_project('old', dict(mode='character', base_type='anima', base_model=model))
        Path(model).unlink()
        self.assertFalse(self.create().get('base_model'))

    def test_components_persist_after_source_project_is_deleted(self):
        from gui.modern_host import _MODERN_PROJECT_TEMPLATES
        template = next(k for k,v in _MODERN_PROJECT_TEMPLATES.items() if v['mode']=='moss_fz')
        models = {key:self.model(key + '.safetensors') for key in ('dit','sft_dit','heal_dit','te','vae')}
        paths.save_project('old', dict(mode='moss_fz', base_type='moss_image', moss_models=models,
                                      params={'moss_train_heal': True}))
        self.assertTrue(paths.delete_project('old'))
        config = self.create(template=template)
        self.assertEqual(config.get('moss_models'), models)
        self.assertFalse(config['params'].get('moss_train_heal'))

    def test_upgrade_reuses_existing_project_without_prior_memory(self):
        model = self.model('anima.safetensors')
        (self.projects / 'legacy.json').write_text(json.dumps(dict(name='legacy', mode='character',
            base_type='anima', base_model=model)), encoding='utf-8')
        self.assertEqual(self.create().get('base_model'), model)

    def test_import_does_not_replace_explicit_model_with_remembered_path(self):
        paths.save_project('old', dict(mode='character', base_type='anima',
                                      base_model=self.model('anima.safetensors')))
        self.core.imported_config = dict(mode='character', base_type='anima', params={})
        self.assertFalse(self.create(config_json='{}').get('base_model'))
        self.assertEqual(self.create('after-import').get('base_model'), str(self.root / 'anima.safetensors'))

    def test_unrelated_edits_do_not_replace_last_selected_model(self):
        first, second = self.model('first.safetensors'), self.model('second.safetensors')
        config = dict(mode='character', base_type='anima', base_model=first)
        paths.save_project('old', config)
        paths.save_project('second', {**config, 'base_model':second})
        paths.save_project('old', {**config, 'trigger':'edited'})
        self.assertEqual(self.create().get('base_model'), second)

    def test_explicit_reset_does_not_revive_old_selection(self):
        config = dict(mode='character', base_type='anima', base_model=self.model('first.safetensors'))
        paths.save_project('old', config)
        paths.save_project('old', {**config, 'base_model':''})
        self.assertFalse(self.create().get('base_model'))

    def test_failed_project_save_does_not_change_model_memory(self):
        first, second = self.model('first.safetensors'), self.model('second.safetensors')
        config = dict(mode='character', base_type='anima', base_model=first)
        paths.save_project('old', config)
        with patch.object(paths, 'atomic_json_write', side_effect=OSError('full disk')):
            self.assertFalse(paths.save_project('old', {**config, 'base_model':second}))
        self.assertEqual(self.create().get('base_model'), first)

    def test_component_choices_and_disabled_optional_files_survive(self):
        from kohya_core.recent_models import inherit, remember
        te = self.model('encoder.safetensors')
        cases = (
            ('qwen21_fz', 'qwen21_fz_models', {'te':te, 'speed_lora':''}),
            ('krea2_fz', 'krea2_models', {'te_fp8':te, 'text_encoder':'te_fp8', 'turbo':''}),
            ('h3_fz', 'h3_models', {'te':te, 'turbo_lora':''}),
            ('zimage_fz', 'zimage_fz_models', {'te':te}),
            ('zimage', 'at_model', {'local_dir':str(self.root), 'text_encoder_path':te, 'arch':'zimage:base'}),
            ('zimage', 'at_model', {'local_dir':te, 'arch':'zimage:base'}),
        )
        for mode, field, values in cases:
            with self.subTest(mode=mode):
                config = dict(mode=mode, **{field:values})
                remember(self.projects / 'component.json', config)
                result = inherit([self.projects], {'mode':mode})
                self.assertEqual(result[field], values)


if __name__ == '__main__':
    unittest.main()
