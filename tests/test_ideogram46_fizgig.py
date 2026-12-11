import json
import os
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import Kohya一键工具 as core
from kohya_core import fizgig_adapter, fizgig_engine, ideogram46_models
from kohya_core.model_catalog import resolve_choice
from kohya_core.project_config import training_params
from tests.bridge_fixture import ModernUIBridge


MODE = "ideogram46_fz"
VERSION = fizgig_engine.IDEOGRAM_VERSION
BASE_KEYS = ("ref_latent_proj.weight", "llm_cond_proj.weight", "layers.33.attention.qkv.weight")


def write_weights(path, keys=("weight",), dtype="BF16"):
    path.parent.mkdir(parents=True, exist_ok=True)
    header = {name: {"dtype": dtype, "shape": [1], "data_offsets": [i * 2, (i + 1) * 2]}
              for i, name in enumerate(keys)}
    data = json.dumps(header).encode()
    path.write_bytes(len(data).to_bytes(8, "little") + data + bytes(len(keys) * 2))
    return str(path)


class Ideogram46FizgigTests(unittest.TestCase):
    def test_catalog_project_and_old_modes_choose_compatible_versions(self):
        choice = resolve_choice({"model": "ideogram46", "variant": "dev", "engine": "fizgig"})
        self.assertEqual((choice["mode"], choice["min_version"], choice["vendors"]), (MODE, VERSION, ["nvidia"]))
        self.assertEqual(training_params(core, {"mode": MODE}, "fixture")["fizgig_version"], VERSION)
        self.assertEqual(fizgig_engine.compatible_versions(MODE), (VERSION,))
        for mode in set(fizgig_adapter.FAMILIES) - {MODE}:
            self.assertNotIn(VERSION, fizgig_engine.compatible_versions(mode))

    def test_setup_guide_with_or_without_a_project_installs_the_ideogram_version(self):
        config = {"mode": MODE, "params": {"fizgig_version": VERSION}}
        action = next(row["act"] for row in core.GUIDE_STEPS[MODE] if row["id"] == "fizgig")
        scenarios = ((action, ""), ("cmd_install_fizgig", "fixture"))
        for setup_action, project in scenarios:
            with self.subTest(action=setup_action), ExitStack() as stack:
                install = stack.enter_context(patch.object(fizgig_engine, "ensure_selected_runtime"))
                stack.enter_context(patch.object(core, "load_project", return_value=config))
                stack.enter_context(patch.object(core, "reset_stop"))
                stack.enter_context(patch.object(core, "clear_status_cache"))
                thread = stack.enter_context(patch("gui.modern_host.threading.Thread"))
                thread.side_effect = lambda target, **_: type("Worker", (), {"start": staticmethod(target)})()
                bridge = ModernUIBridge(core)
                result = bridge.start_setup_task(setup_action, project)
                self.assertTrue(result["ok"])
                self.assertEqual(bridge.get_task_status(result["task_id"])["status"], "completed")
                install.assert_called_once()
                self.assertEqual(install.call_args.args[:2], (core, VERSION))

    def test_cuda_134_download_uses_official_windows_wheel_tags(self):
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            stack.enter_context(patch.object(core, "data_sub", return_value=tmp))
            stack.enter_context(patch.object(core.subprocess, "run", return_value=SimpleNamespace(stdout="cp312", returncode=0)))
            stack.enter_context(patch.object(core, "_order_bases_by_speed", side_effect=lambda bases, *_a, **_kw: bases))
            stack.enter_context(patch.object(core, "_wheel_valid", return_value=True))
            stack.enter_context(patch.object(core, "run_stream", return_value=0))
            stack.enter_context(patch.object(core.os.path, "getsize", return_value=2_200_000_000))

            def download(_url, target, *_args, **_kwargs):
                Path(target).touch()
                return True

            fetch = stack.enter_context(patch.object(core, "_download_with_resume", side_effect=download))
            core._preinstall_torch("python", tmp, lambda _: None, torch_ver="2.15.0", tv_ver="0.29.2", cu="cu134")
            self.assertEqual([call.args[0].rsplit("/", 1)[-1] for call in fetch.call_args_list], [
                "torch-2.15.0%2Bcu134-cp312-cp312-win_amd64.whl",
                "torchvision-0.29.2%2Bcu134-py3-none-win_amd64.whl",
            ])

    def test_install_registers_new_cuda_venv_without_changing_active_version(self):
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            root = Path(tmp)
            old = fizgig_engine.LATEST_VERSION
            old_python = root / "existing" / "Scripts" / "python.exe"
            old_python.parent.mkdir(parents=True)
            old_python.touch()
            registry = root / "fizgig_installs.json"
            old_record = {"version": old, "python": str(old_python), "source": str(root / "existing-source")}
            registry.write_text(json.dumps({"schema": 1, "active": old, "installs": {old: old_record}}))
            stack.enter_context(patch.object(core, "get_kohya_dir", return_value=tmp))
            stack.enter_context(patch.object(core, "detect_gpu_vendor", return_value="nvidia"))
            for name in ("_acquire_kohya_install_lock", "_release_kohya_install_lock", "_python312_64bit",
                         "_ensure_venv_pip", "_upgrade_pip", "_fizgig_verify", "clear_status_cache", "check_stop"):
                stack.enter_context(patch.object(core, name, return_value=True))
            stack.enter_context(patch.object(core, "_fizgig_ensure_python312", return_value="python3.12"))
            stack.enter_context(patch.object(fizgig_engine, "source_version", return_value=VERSION))
            stack.enter_context(patch.object(fizgig_engine, "_dependencies_match", return_value=True))
            torch_install = stack.enter_context(patch.object(core, "_preinstall_torch"))

            def run_stream(command, **_):
                if command[1:3] == ["-m", "venv"]:
                    python = Path(command[3]) / "Scripts" / "python.exe"
                    python.parent.mkdir(parents=True)
                    python.touch()
                    (Path(command[3]).parent / "source").mkdir()
                return 0

            stack.enter_context(patch.object(core, "run_stream", side_effect=run_stream))
            new_python = fizgig_engine.install(core, lambda _: None, version=VERSION)
            self.assertEqual(Path(new_python), root / "fizgig_versions" / VERSION / "venv-cuda/Scripts/python.exe")
            self.assertEqual(torch_install.call_args.kwargs["cu"], "cu134")
            self.assertEqual(fizgig_engine.runtime(core), old_record)
            self.assertEqual(fizgig_engine.runtime(core, VERSION)["python"], new_python)
            self.assertEqual(fizgig_engine.install(core, lambda _: None, version=VERSION), new_python)
            torch_install.assert_called_once()

    def test_component_dialog_reuses_files_and_checks_bf16(self):
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            root = Path(tmp)
            shared_te, shared_vae = root / "qwen", root / "klein"
            stack.enter_context(patch.object(core, "KIT_DIR", str(root)))
            stack.enter_context(patch.object(core, "qwen21_fz_models_dir", return_value=str(shared_te)))
            stack.enter_context(patch.object(core, "flux2_models_dir", return_value=str(shared_vae)))
            te = write_weights(shared_te / ideogram46_models.LINKS["te"][0])
            vae = write_weights(shared_vae / ideogram46_models.LINKS["vae"][0])
            dit = write_weights(root / "local.safetensors", tuple("diffusion_model." + key for key in BASE_KEYS))
            wrong = write_weights(root / "f16.safetensors", BASE_KEYS, "F16")
            with self.assertRaisesRegex(ValueError, "BF16"):
                ideogram46_models.validate(core, wrong, "dit")
            config = {"mode": MODE, "ideogram46_models": {"dit": dit}}
            stack.enter_context(patch.object(core, "load_project", return_value=config))
            result = ModernUIBridge(core).get_model_downloads(MODE, "fixture")
            self.assertTrue(result["ok"])
            items = {item["key"]: item for item in result["items"]}
            self.assertEqual([items[key]["path"] for key in ("dit", "te", "vae")], [dit, te, vae])
            self.assertTrue(all(items[key]["present"] for key in ("dit", "te", "vae")))
            self.assertFalse(items["training_adapter"]["present"])
            self.assertTrue(items["training_adapter"]["official_url"].startswith("https://huggingface.co/"))

    def test_launch_caches_exact_components_and_uses_adapter_in_training_only(self):
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            root = Path(tmp)
            data = root / "images"
            data.mkdir()
            for i in range(15):
                (data / f"{i}.png").touch()
                (data / f"{i}.txt").write_text("a sample portrait", encoding="utf-8")
            components = {key: write_weights(root / name, BASE_KEYS if key == "dit" else ("weight",))
                          for key, (name, _, _) in ideogram46_models.LINKS.items()}
            runtime = {"version": VERSION, "source": tmp, "python": str(root / "python.exe"), "backend": "nvidia"}
            Path(runtime["python"]).touch()
            stack.enter_context(patch.object(fizgig_adapter, "source_version", return_value=VERSION))
            stack.enter_context(patch.object(core, "detect_gpu_vendor", return_value="nvidia"))
            stack.enter_context(patch.object(core, "data_sub", side_effect=lambda *parts: str(root.joinpath(*parts))))
            stack.enter_context(patch.object(core, "build_direct_env", side_effect=os.environ.copy))
            stack.enter_context(patch.object(core, "dataset_train_dir", return_value=str(data)))
            stack.enter_context(patch.object(core, "_ensure_at_image_qwen21_assets", return_value=tmp))
            stack.enter_context(patch.object(core, "check_stop"))
            commands = stack.enter_context(patch.object(core, "run_stream", return_value=0))
            params = {"project": "fixture", "ideogram46_models": components, "sample_preview": True,
                      "max_epochs": 1, "repeats": 2, "trigger": "fixture"}
            output = fizgig_adapter.train_lora(core, runtime, lambda _: None, MODE, params, 24, None, None)
            self.assertEqual(Path(output), root / "output" / "fixture")
            latents, text, train = [call.args[0] for call in commands.call_args_list]
            for command in (latents, text, train):
                self.assertEqual(command[command.index("--family") + 1], "ideogram46")
            self.assertEqual(latents[latents.index("--model") + 1], components["vae"])
            self.assertEqual(text[text.index("--model") + 1], components["te"])
            self.assertEqual(train[train.index("--dit") + 1], components["dit"])
            self.assertEqual(train[train.index("--training_adapter") + 1], components["training_adapter"])
            self.assertEqual(train[train.index("--sample_steps") + 1], "12")
            self.assertNotIn("--training_adapter", latents)
            self.assertNotIn("--training_adapter", text)
            self.assertNotIn("--preview_checkpoint", train)
            self.assertEqual(commands.call_args.kwargs["env"]["FIZGIG_QWEN21_PROCESSOR_DIR"], str(root / "processor"))
            commands.reset_mock()
            Path(components["training_adapter"]).unlink()
            with self.assertRaisesRegex(RuntimeError, "training_adapter"):
                fizgig_adapter.train_lora(core, runtime, lambda _: None, MODE, params, 24, None, None)
            commands.assert_not_called()
