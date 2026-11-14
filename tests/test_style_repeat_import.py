import json
from pathlib import Path
import subprocess
import sys
import tempfile
import tomllib
import unittest
from PIL import Image


class StyleRepeatImportTests(unittest.TestCase):
    def test_group_only_import_preserves_sources_and_rejects_legacy_flat_mix(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, output = root/'input', root/'output'
            for folder in ('1_styleA','2_styleB'):
                directory = source/folder
                directory.mkdir(parents=True)
                Image.new('RGB',(64,64),'red').save(directory/'image.png')
                (directory/'image.txt').write_text(folder,encoding='utf-8')
            before = {str(path):path.read_bytes() for path in source.rglob('*') if path.is_file()}
            command = [sys.executable,'-B',str(Path(__file__).resolve().parents[1]/'preprocess.py'),
                '--input',str(source),'--output',str(output),'--mode','style','--size','64',
                '--keep-user-captions','--no-write-dataset-config']
            result = subprocess.run(command,capture_output=True,timeout=45)
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)
            self.assertTrue((output/'1_styleA/image.png').is_file())
            self.assertTrue((output/'2_styleB/image.png').is_file())
            Image.new('RGB',(64,64),'blue').save(output/'legacy.png')
            stale = (output/'legacy.png').read_bytes()
            result = subprocess.run(command,capture_output=True,timeout=45)
            self.assertNotEqual(result.returncode,0)
            self.assertEqual((output/'legacy.png').read_bytes(),stale)
            self.assertEqual(before,{str(path):path.read_bytes() for path in source.rglob('*') if path.is_file()})

    def test_cli_keeps_repeat_groups_with_root_images_and_same_names(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, output = root/'input', root/'output'
            for folder, color in (('', 'red'), ('1_styleA','green'), ('3_styleB','blue')):
                directory = source/folder
                directory.mkdir(parents=True,exist_ok=True)
                Image.new('RGB',(64,64),color).save(directory/'same.png')
                (directory/'same.txt').write_text(color,encoding='utf-8')
            config, report = root/'dataset.toml',root/'report.json'
            command = [sys.executable,'-B',str(Path(__file__).resolve().parents[1]/'preprocess.py'),'--input',str(source),'--output',str(output),
                '--size','64','--mode','style','--repeats','2','--keep-user-captions','--no-wd14',
                '--no-remove-watermark','--no-remove-black-borders','--config-path',str(config),'--report',str(report)]
            for iteration in range(2):
                result = subprocess.run(command,capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=45)
                self.assertEqual(result.returncode,0,result.stdout+result.stderr)
                for folder,caption in (('', 'red'),('1_styleA','green'),('3_styleB','blue')):
                    self.assertTrue((output/folder/'same.png').is_file(), (iteration,folder,result.stdout))
                    self.assertEqual((output/folder/'same.txt').read_text().strip(),caption)
                subsets = tomllib.loads(config.read_text())['datasets'][0]['subsets']
                self.assertEqual({Path(row['image_dir']).name:row['num_repeats'] for row in subsets},
                    {'output':2,'1_styleA':1,'3_styleB':3})
                self.assertEqual(json.loads(report.read_text())['ok'] + json.loads(report.read_text())['skipped_existing'],3)
                import Kohya一键工具 as core
                actual = core.scan_dataset_subsets(str(output),2)
                from kohya_core.project_config import dataset_images
                self.assertEqual(len(dataset_images(source)),3)
                self.assertEqual(len(dataset_images(output)),3)
                self.assertEqual({Path(path).name:(repeat,count) for path,repeat,count in actual},
                    {'output':(2,1),'1_styleA':(1,1),'3_styleB':(3,1)})
                fizgig = root/'fizgig.toml'
                core._write_fizgig_subset_config(actual,str(root/'cache'),str(fizgig),64)
                rows = tomllib.loads(fizgig.read_text())['datasets']
                self.assertEqual([row['num_repeats'] for row in rows],[2,1,3])
