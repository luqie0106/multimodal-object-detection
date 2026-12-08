import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import r11_deim_setup as setup


class SourceZipTests(unittest.TestCase):
    def test_torch_probe_is_cpu_only_and_rejects_wrong_versions(self):
        versions = {'torch': '2.7.1+cu128', 'torchvision': '0.22.1+cu128', 'cuda_build': '12.8'}
        with patch.object(setup.subprocess, 'check_output', return_value=json.dumps(versions)) as probe:
            self.assertEqual(setup.verify_torch(Path('python.exe')), versions)
            code = probe.call_args.args[0][-1]
            self.assertNotIn('cuda.is_available', code)
            self.assertNotIn('cuda.init', code)
        versions['torch'] = '2.12.0.dev20260408+cu128'
        with patch.object(setup.subprocess, 'check_output', return_value=json.dumps(versions)):
            with self.assertRaisesRegex(ValueError, 'version contract'):
                setup.verify_torch(Path('python.exe'))

    def test_setup_reuses_torch_and_installs_remaining_dependencies_on_one_index(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            env = root / 'env'; py = env / 'Scripts/python.exe'
            py.parent.mkdir(parents=True); py.touch()
            upstream = root / 'source'; upstream.mkdir()
            (upstream / 'requirements.txt').write_text('torch>=2\ntorchvision>=0.15\ntransformers\nscipy\n')
            recipe = root / 'recipe.json'; recipe.write_text(json.dumps({'commit': setup.SOURCE_COMMIT}))
            versions = {'torch': '2.7.1+cu128', 'torchvision': '0.22.1+cu128', 'cuda_build': '12.8'}
            with patch.multiple(setup, ENV=env, ROOT=root, UPSTREAM=upstream, RECIPE=recipe), \
                    patch.object(setup, 'os', SimpleNamespace(name='nt')), \
                    patch.object(setup, 'prepare_source', return_value={'commit': setup.SOURCE_COMMIT}), \
                    patch.object(setup, 'verify_torch', return_value=versions), \
                    patch.object(setup, 'command') as run, \
                    patch.object(setup.subprocess, 'check_output', return_value='scipy==1.0\n'):
                setup.setup(root / 'out')
            installs = [[str(v) for v in call.args[0]] for call in run.call_args_list if 'install' in call.args[0]]
            self.assertEqual(len(installs), 1)
            self.assertIn(setup.PYPI_INDEX, installs[0])
            self.assertNotIn('https://download.pytorch.org/whl/cu128', installs[0])
            self.assertIn('transformers==4.51.3', (root / 'out/requirements.txt').read_text())

    def fixture(self, root):
        archive = root / f'DEIM-{setup.SOURCE_COMMIT}.zip'
        with ZipFile(archive, 'w') as z:
            z.writestr(f'DEIM-{setup.SOURCE_COMMIT}/requirements.txt', 'torch>=2.0.1\n')
            z.writestr(f'DEIM-{setup.SOURCE_COMMIT}/engine/__init__.py', '# official fixture\n')
        return hashlib.sha256(archive.read_bytes()).hexdigest()

    def test_extract_reuse_and_reject_modified_source_without_git(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            sha = self.fixture(root)
            upstream = root / 'external/DEIM'
            with patch.multiple(setup, ROOT=root, UPSTREAM=upstream, SOURCE_SHA256=sha), patch.object(setup.subprocess, 'run', side_effect=AssertionError('Git must not run')):
                record = setup.prepare_source({'commit': setup.SOURCE_COMMIT})
                self.assertEqual(record['sha256'], sha)
                self.assertEqual((upstream / 'requirements.txt').read_text(), 'torch>=2.0.1\n')
                self.assertEqual(setup.prepare_source({'commit': setup.SOURCE_COMMIT}), record)
                (upstream / 'requirements.txt').write_text('changed')
                with self.assertRaisesRegex(ValueError, 'Existing DEIM source differs'):
                    setup.prepare_source({'commit': setup.SOURCE_COMMIT})
                self.assertEqual((upstream / 'requirements.txt').read_text(), 'changed')

    def test_hash_mismatch_never_extracts(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self.fixture(root)
            upstream = root / 'external/DEIM'
            with patch.multiple(setup, ROOT=root, UPSTREAM=upstream, SOURCE_SHA256='0'*64):
                with self.assertRaisesRegex(ValueError, 'SHA256'):
                    setup.prepare_source({'commit': setup.SOURCE_COMMIT})
            self.assertFalse(upstream.exists())

    def test_changed_recipe_commit_rejected(self):
        with self.assertRaisesRegex(ValueError, 'Recipe commit'):
            setup.prepare_source({'commit': 'different'})

class LocalWeightsTests(unittest.TestCase):
    def test_offline_local_registration_and_hash_rejection_without_network(self):
        import torch
        with TemporaryDirectory() as directory:
            root=Path(directory);folder=root/'weights/pretrained/deim';folder.mkdir(parents=True)
            registry=folder/'registry.json';recipe=root/'recipe.json'
            plan={'commit':setup.SOURCE_COMMIT,'weights':{'L':'https://drive.google.com/uc?id=official'}}
            recipe.write_text(json.dumps(plan))
            path=folder/'deim_l_coco.pth'
            torch.save({'model':{'decoder.dec_score_head.0.weight':torch.ones(80,2)}},path)
            supplied={'commit':setup.SOURCE_COMMIT,'weights':{'L':{'url':plan['weights']['L'],'sha256':setup.digest(path),'path':path.relative_to(root).as_posix()}}}
            (folder/'local_weights.json').write_text(json.dumps(supplied))
            with patch.multiple(setup,ROOT=root,REGISTRY=registry,RECIPE=recipe):
                setup.download_weights(root/'ready.json',local_only=True)
                self.assertEqual(json.loads(registry.read_bytes())['weights']['L']['sha256'],setup.digest(path))
                path.write_bytes(b'corrupt')
                with self.assertRaisesRegex(ValueError,'initialization changed'):
                    setup.download_weights(root/'ready2.json',local_only=True)
                registry.unlink()
                with self.assertRaisesRegex(ValueError,'Mac/Windows'):
                    setup.download_weights(root/'ready3.json',local_only=True)

    def test_finalize_does_not_install_or_download(self):
        with TemporaryDirectory() as directory:
            root=Path(directory);recipe=root/'recipe.json';recipe.write_text(json.dumps({'commit':setup.SOURCE_COMMIT}))
            registry=root/'registry.json';registry.write_text('{}')
            with patch.multiple(setup,RECIPE=recipe,REGISTRY=registry),patch.object(setup,'prepare_source',return_value={'commit':setup.SOURCE_COMMIT}),patch.object(setup,'verify_torch',return_value={}),patch.object(setup,'command') as run,patch.object(setup.subprocess,'check_output',return_value='torch==2.7.1+cu128\n'):
                setup.finalize(root/'out')
            args=[[str(x) for x in call.args[0]] for call in run.call_args_list]
            self.assertFalse(any('install' in a for a in args))
            self.assertTrue(any('weights-local' in a for a in args))


if __name__ == '__main__':
    unittest.main()
