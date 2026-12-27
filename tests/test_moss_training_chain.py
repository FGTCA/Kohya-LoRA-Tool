"""Model-choice integration through persisted projects, preflight and CLI (no GPU).

Hardware/runtime discovery, model payloads, prepared cache inputs and subprocesses
are fixtures. Project persistence, component selection, readiness, preflight, the
adapter and resume identity checks use their production implementations.
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image
from gui.modern_host import ModernUIBridge
from kohya_core import moss_models, fizgig_adapter, fizgig_engine, slider_project, slider_training
from tests import test_moss_integration as fixtures
from training_backends.sliders.run import UPSTREAM_VERSIONS


class MossTrainingChainTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.project_file = self.root / 'project.json'
        self.raw = self.root / 'images'; self.raw.mkdir()
        Image.new('RGB', (32, 32), 'blue').save(self.raw / 'one.png')
        (self.raw / 'one.txt').write_text('testperson, a person in a blue coat', encoding='utf-8')
        self.project_file.write_text(json.dumps({'mode':'moss_fz', 'raw_dir':str(self.raw),
            'params':{'fizgig_version':fizgig_engine.LATEST_VERSION, 'max_epochs':2,
                      'sample_preview':True, 'sample_interval':1}}), encoding='utf-8')
        self.core = fixtures.core_for(self.root)
        self.core.load_project.side_effect = lambda name: json.loads(self.project_file.read_text(encoding='utf-8'))
        def save(name, config):
            self.project_file.write_text(json.dumps(config), encoding='utf-8')
            return True
        self.core.save_project.side_effect = save
        self.core.MODE_LABELS = {'moss_fz':'MOSS-Image'}
        self.core.BASE_TYPE_KEYS = ('sdxl',)
        self.core.MIN_IMAGES = {'moss_fz':1}
        self.core.GUIDE_STEPS = {}
        self.core.FIZGIG_IMAGE_EXTS = {'.png'}
        self.core.system_status.return_value = {'gpu':'fixture','git':True,'python':True,'fizgig_ok':True}
        self.core.fizgig_engine_update_status.return_value = {'versions':[fizgig_engine.LATEST_VERSION]}
        self.core.detect_vram_gb.return_value = 12
        self.core.param_supports.return_value = False
        self.core._safetensors_complete.return_value = True
        self.core.interval_unit_for.return_value = 'epochs'
        self.core.find_fizgig_state.return_value = None
        self.core.output_name_for.return_value = 'moss-test'
        self.core._sanitize_dirname.side_effect = lambda text: text or ''
        self.core._sample_preview_enabled.return_value = True
        self.core._sample_seed.return_value = 1234
        self.core._fizgig_sample_epochs.return_value = 1
        self.core._save_every_note.return_value = 1
        self.core._fizgig_warmup_log_filter.side_effect = lambda callback: callback
        self.core.dataset_train_dir.return_value = str(self.raw)
        self.core._fizgig_qwen_image_subsets.return_value = ([(str(self.raw),1,1)], [])
        self.commands = []
        self.core.run_stream.side_effect = lambda command, **kw: self.commands.append(command) or 0
        self.record = {'version':fizgig_engine.LATEST_VERSION,'source':str(self.root / 'source'), 'python':sys.executable}
        self.start_patch('gui.modern_host.fizgig_runtime', return_value=self.record)
        self.start_patch('gui.modern_host.fizgig_source_version', return_value=fizgig_engine.LATEST_VERSION)
        self.start_patch('kohya_core.fizgig_adapter.source_version', return_value=fizgig_engine.LATEST_VERSION)
        self.start_patch('kohya_core.fizgig_engine.ensure_preview_offloading')
        self.start_patch('kohya_core.fizgig_adapter._env', return_value={})
        self.start_patch('kohya_core.fizgig_adapter._helper_configs', return_value=None)
        header = fixtures.MossStructureTests().dit_header()
        header.update({'language_model.embed_tokens.weight':{'shape':[248320,4096]},
            'encoder.conv_in.weight':{'shape':[128,3,3,3]}, 'decoder.conv_in.weight':{'shape':[384,32,3,3]},
            'bn.running_mean':{'shape':[128]}})
        header.update({f'language_model.layers.{i}.input_layernorm.weight':{'shape':[4096]} for i in range(32)})
        for tensor in header.values(): tensor.setdefault('dtype','BF16')
        self.start_patch('kohya_core.h3_models._header', return_value=(header, {}))
        moss_models._validated.cache_clear()
        self.addCleanup(moss_models._validated.cache_clear)
        self.bridge = self.reopen()
        self.paths = {}

    def start_patch(self, name, **kwargs):
        manager = patch(name, **kwargs)
        self.addCleanup(manager.stop)
        return manager.start()

    def reopen(self):
        bridge = ModernUIBridge(self.core)
        bridge._agent_guard = lambda: None
        return bridge

    def select(self, key):
        path = self.root / ('custom-' + key + '.safetensors')
        path.write_bytes(b'fixture payload; tensor header supplied at the read boundary')
        self.bridge.choose_path = lambda *args: {'ok':True,'path':str(path)}
        result = self.bridge.select_moss_component('test', key)
        self.assertTrue(result['ok'], result)
        self.paths[key] = str(path)

    def choose(self, kind):
        # The two booleans emitted by the three-way workspace selector.
        result = self.bridge.save_project_config('test', {'params':{
            'moss_train_heal':kind == 'heal', 'moss_train_sft':kind == 'sft'}})
        self.assertTrue(result['ok'], result)
        self.bridge = self.reopen()

    def prepare(self):
        result = self.bridge.prepare_training('test')
        self.assertTrue(result['ok'], result)
        return result['plan']

    def train(self, params, resume=None):
        return fizgig_adapter.train_lora(self.core, self.record, lambda text:None,
            'moss_fz', params, 12, resume, None)

    def test_moss_slider_routes_both_sources_with_only_base_components(self):
        self.core.list_projects.return_value = []
        self.core.inherit_model_paths.side_effect = lambda data: data
        choice = dict(model="moss_image", variant="moss_base", engine="fizgig")
        created = self.bridge.create_project("test", model_choice=choice, training_type="slider")
        self.assertTrue(created["ok"], created)
        for key in ("dit", "te", "vae"):
            self.select(key)
        components = self.bridge.get_model_downloads("moss_fz", "test")["items"]
        self.assertEqual({item["key"] for item in components if item["required"]}, set(self.paths))
        self.assertEqual(len(components), len(self.paths))
        self.core.KIT_DIR = Path(__file__).resolve().parents[1]
        self.core._attach_train_monitor.side_effect = lambda log, *_, **__: log
        self.start_patch("kohya_core.slider_training.runtime", return_value=self.record)
        self.start_patch("kohya_core.slider_training.source_version", return_value=fizgig_engine.LATEST_VERSION)
        self.start_patch("kohya_core.slider_training.ensure_preview_offloading")
        self.start_patch("kohya_core.slider_training._helper_configs", return_value=None)
        self.start_patch("kohya_core.slider_training._env", return_value={})

        def run_command(command, **_):
            self.commands.append(command)
            if "--recipe" in command:
                output = Path(command[command.index("--recipe") + 1]).parent
                checkpoint = output / "fixture.safetensors"
                checkpoint.touch()
                result = dict(status="generated", checkpoint=checkpoint.name)
                (output / "result.json").write_text(json.dumps(result), encoding="utf-8")
            return 0

        self.core.run_stream.side_effect = run_command
        positive, negative = self.root / "positive", self.root / "negative"
        for folder, color in ((positive, "red"), (negative, "blue")):
            folder.mkdir()
            Image.new("RGB", (256, 256), color).save(folder / "one.png")

        for source in ("text", "pairs"):
            with self.subTest(source=source):
                config = self.core.load_project("test")
                settings = dict(name="Expression", source=source, neutral="a portrait", positive="a smile",
                                negative="a frown", positive_dir=str(positive), negative_dir=str(negative), resolution=256)
                saved = self.bridge.save_project_config("test", {"slider": settings})
                self.assertTrue(saved["ok"], saved)
                plan = self.prepare()
                self.assertEqual(plan["model_path"], self.paths["dit"])
                self.assertEqual(plan["config_summary"]["fizgig_version"], fizgig_engine.LATEST_VERSION)
                self.commands.clear()
                slider_training.train(self.core, self.core.load_project("test"), "test", lambda _: None)
                *cache_commands, command = self.commands
                self.assertEqual(len(cache_commands), 2 if source == "pairs" else 0)
                for cache in cache_commands:
                    self.assertEqual(cache[cache.index("--family") + 1], "moss_image")
                    self.assertEqual(cache[cache.index("--num_workers") + 1], "1")
                    self.assertIn("--slider", cache)
                recipe_file = Path(command[command.index("--recipe") + 1])
                recipe = json.loads(recipe_file.read_text(encoding="utf-8"))
                self.assertEqual(recipe["family"], "moss_image")
                self.assertEqual(recipe["files"], self.paths)
                self.assertEqual(UPSTREAM_VERSIONS[recipe["commit"]], fizgig_engine.LATEST_VERSION)
                if source == "pairs":
                    dataset = Path(recipe["dataset_config"]).read_text(encoding="utf-8")
                    self.assertIn("control_directory", dataset)
                    self.assertNotIn("slider_prompts", recipe)
                else:
                    self.assertIsNone(recipe["dataset_config"])
                    self.assertEqual(recipe["slider_prompts"], ["a portrait", "a smile", "a frown"])

    def test_slider_version_and_moss_training_base_are_checked(self):
        self.assertEqual(UPSTREAM_VERSIONS, {fizgig_engine.source_commit(v): v for v in fizgig_engine.SUPPORTED_V7})
        config = dict(mode="moss_fz", base_type="sdxl")
        with self.assertRaisesRegex(ValueError, fizgig_engine.LATEST_VERSION):
            slider_project.parameters(dict(config, params={"fizgig_version": "v8.5.0"}), "test")
        for variant in ("moss_train_sft", "moss_train_heal"):
            with self.subTest(variant=variant), self.assertRaisesRegex(ValueError, "Base"):
                slider_project.parameters(dict(config, params={variant: True}), "test")

    def test_heal_save_reopen_preflight_command_and_resume(self):
        self.choose('heal')
        for key in ('heal_dit','te','vae'): self.select(key)
        self.bridge = self.reopen()
        view = self.bridge.get_mode_workspace('moss_fz','test')
        self.assertEqual(view['missing_models'], [])
        required = {item['key'] for item in view['moss_components']['items'] if item['required']}
        self.assertEqual(required, {'heal_dit','te','vae'})
        plan = self.prepare()
        self.assertEqual(plan['model_path'], self.paths['heal_dit'])
        self.assertTrue(plan['config_summary']['moss_train_heal'])
        params = plan['config_summary']
        output = Path(self.train(params))
        train = self.commands[-1]
        self.assertEqual(train[train.index('--dit') + 1], self.paths['heal_dit'])
        self.assertNotIn('--preview_checkpoint', train)
        self.assertNotIn('lora_sft=1', train)
        self.assertEqual(len(self.commands), 3)  # latents, text cache, then training
        identity = json.loads((output / 'moss-test.fizgig-runtime.json').read_text(encoding='utf-8'))
        self.assertEqual(identity['model'], str(Path(self.paths['heal_dit']).resolve()))
        state = output / 'snapshots' / 'moss-test-000001-state'; state.mkdir(parents=True)
        for name in ('lora.safetensors','optimizer.pt','rng.pt'): (state / name).write_bytes(b'fixture')
        (state / 'training_state.json').write_text(json.dumps({'global_step':1,'kohya_runtime':identity}),encoding='utf-8')
        self.train(params, state)
        self.assertIn('--resume', self.commands[-1])
        self.select('dit'); self.choose('base')
        self.assertTrue(self.bridge.save_project_config('test', {'params':{'moss_preview_base':True}})['ok'])
        base_params = self.prepare()['config_summary']
        with self.assertRaisesRegex(RuntimeError, '续训快照'):
            self.train(base_params, state)

    def test_switching_sft_heal_and_base_does_not_reuse_another_slot(self):
        for key in ('dit','sft_dit','heal_dit','preview_checkpoint','te','vae'): self.select(key)
        for kind, key in (('sft','sft_dit'), ('heal','heal_dit'), ('base','dit'), ('sft','sft_dit')):
            with self.subTest(kind=kind):
                self.choose(kind)
                plan = self.prepare()
                self.assertEqual(plan['model_path'], self.paths[key])
                self.train(plan['config_summary'])
                train = self.commands[-1]
                self.assertEqual(train[train.index('--dit') + 1], self.paths[key])
                self.assertEqual('lora_sft=1' in train, kind == 'sft')
                self.assertEqual('--preview_checkpoint' in train, kind != 'heal')

    def test_missing_heal_blocks_instead_of_falling_back_to_base(self):
        for key in ('dit','te','vae'): self.select(key)
        self.choose('heal')
        result = self.bridge.prepare_training('test')
        self.assertFalse(result['ok'])
        self.assertIn('Heal', result['error'])
        self.assertEqual(self.commands, [])


if __name__ == '__main__': unittest.main()
