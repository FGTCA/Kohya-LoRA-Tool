import tempfile, unittest
from pathlib import Path
from types import SimpleNamespace
from gui.modern_host import ModernUIBridge
from kohya_core.qwen21_models import files, missing, settings
from kohya_core.fizgig_adapter import models

class Qwen21LocalTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name); self.conf={'mode':'qwen21_fz'}
        self.links={k:(k+'.safetensors',k,'https://example.test') for k in ('dit','te','vae','training_adapter','speed_lora')}
        def load(name): return dict(self.conf) if name=='demo' else None
        def save(name,conf): self.conf=dict(conf); return True
        self.core=SimpleNamespace(QWEN21_FZ_MODEL_LINKS=self.links,qwen21_fz_models_dir=lambda:str(self.root),qwen21_fz_model_files=lambda:{k:None for k in self.links},_safetensors_complete=lambda p:Path(p).read_bytes()==b'valid',load_project=load,save_project=save,clear_status_cache=lambda:None,data_sub=lambda *x:str(self.root.joinpath(*x)),_load_app_settings=lambda:{},_save_app_settings=lambda x:None,model_url_list=lambda entry:[entry[2]])
        self.bridge=ModernUIBridge(self.core);self.bridge._agent_guard=lambda:None
    def test_select_resolve_and_reopen(self):
        paths={}
        for key in ('dit','te','vae','training_adapter'):
            p=self.root/(key+'-local.safetensors');p.write_bytes(b'valid');paths[key]=str(p)
            self.bridge.choose_path=lambda *args, path=str(p):{'ok':True,'path':path}
            self.assertTrue(self.bridge.select_qwen21_fz_component('demo',key)['ok'])
        selection=settings(self.conf)
        self.assertEqual(selection,paths);self.assertEqual(missing(self.core,selection),[])
        self.assertEqual(models(self.core,'qwen_image21',{'qwen21_fz_models':selection})['dit'],paths['dit'])
        self.assertTrue(self.bridge.select_qwen21_fz_component('demo','dit','default')['ok'])
        self.assertNotIn('dit',settings(self.conf));self.assertTrue(missing(self.core,settings(self.conf)))
    def test_dialog_reports_selected_and_missing_paths(self):
        p=self.root/'manual.safetensors';p.write_bytes(b'valid')
        self.bridge.choose_path=lambda *args:{'ok':True,'path':str(p)}
        self.assertTrue(self.bridge.select_qwen21_fz_component('demo','dit')['ok'])
        view=self.bridge.get_model_downloads('qwen21_fz','demo')
        item=next(x for x in view['items'] if x['key']=='dit')
        self.assertTrue(item['local_select']);self.assertTrue(item['manual']);self.assertTrue(item['present']);self.assertEqual(item['path'],str(p))
        p.unlink()
        view=self.bridge.get_model_downloads('qwen21_fz','demo')
        item=next(x for x in view['items'] if x['key']=='dit')
        self.assertFalse(item['present']);self.assertTrue(item['validation_error'])

    def test_invalid_cancel_and_disabled_optional(self):
        p=self.root/'broken.safetensors';p.write_bytes(b'bad')
        self.bridge.choose_path=lambda *args:{'ok':True,'path':str(p)}
        self.assertFalse(self.bridge.select_qwen21_fz_component('demo','dit')['ok'])
        self.assertNotIn('qwen21_fz_models',self.conf)
        self.bridge.choose_path=lambda *args:{'ok':True,'cancelled':True}
        self.assertTrue(self.bridge.select_qwen21_fz_component('demo','te')['cancelled'])
        self.assertFalse(self.bridge.select_qwen21_fz_component('demo','te','disable')['ok'])
        self.assertTrue(self.bridge.select_qwen21_fz_component('demo','speed_lora','disable')['ok'])
        self.assertIsNone(files(self.core,settings(self.conf))['speed_lora'])

if __name__=='__main__': unittest.main()
