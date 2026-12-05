"""Privilege-boundary regressions for the reviewed NVMe authorization script."""
import ast
import hashlib
import os
from pathlib import Path
import stat
import tempfile
import types
import unittest
from unittest.mock import patch


SCRIPT = Path(__file__).resolve().parents[1] / "research/r45/authorize_nvme_resume.sh"
TEXT = SCRIPT.read_text()
BODY = TEXT.split('/usr/bin/python3 -I -S -B - "$MODE" <<\'PY\'\n', 1)[1].rsplit('\nPY\n', 1)[0]
ROOT_CHECK = TEXT.split("<<'ROOT_CHECK'\n", 1)[1].split('\nROOT_CHECK\n', 1)[0]


def functions(source, names):
    nodes = [node for node in ast.parse(source).body
             if isinstance(node, ast.FunctionDef) and node.name in names]
    namespace = {}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), '<selected functions>', 'exec'), namespace)
    return namespace


class AuthorizationSecurityTests(unittest.TestCase):
    def test_root_body_imports_only_standard_library(self):
        for node in ast.walk(ast.parse(BODY)):
            if isinstance(node, ast.ImportFrom):
                self.assertEqual(node.module, 'pathlib')
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertIn(alias.name, {'hashlib', 'json', 'mmap', 'os', 'shutil',
                                               'subprocess', 'sys', 'time', 'traceback'})
            elif isinstance(node, ast.Call):
                self.assertNotIn(ast.unparse(node.func), {'exec', 'eval', '__import__',
                                                        'sys.path.insert', 'sys.path.append'})
        self.assertIn('/usr/bin/python3 -I -S -B - "$MODE"', TEXT)
        self.assertLess(TEXT.index("<<'ROOT_CHECK'"), TEXT.index('exec > >(tee'))

    def test_root_snapshot_rejects_untrusted_ancestors(self):
        ns = functions(ROOT_CHECK, {'root_controlled'})
        ns['stat'] = stat
        file = Path('/root/review/authorize.sh')

        def trusted(path):
            return types.SimpleNamespace(st_uid=0, st_mode=(stat.S_IFREG | 0o500)
                                         if path == file else (stat.S_IFDIR | 0o700))

        with patch.object(Path, 'lstat', trusted):
            ns['root_controlled'](file)
        for bad in (file, file.parent):
            for mode, uid in ((stat.S_IFREG | 0o500, 1000),
                              (stat.S_IFDIR | 0o722, 0), (stat.S_IFLNK | 0o777, 0)):
                def untrusted(path):
                    return types.SimpleNamespace(st_uid=uid, st_mode=mode) if path == bad else trusted(path)
                with patch.object(Path, 'lstat', untrusted), self.assertRaises(SystemExit):
                    ns['root_controlled'](file)

    def test_embedded_digest_reads_without_project_imports(self):
        import mmap
        ns = functions(BODY, {'check', 'digest'})
        ns.update(hashlib=hashlib, mmap=mmap, os=os)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'data.bin'
            data = bytes(range(256)) * 4096 + b'non-aligned-tail'
            path.write_bytes(data)
            self.assertEqual(ns['digest'](path), hashlib.sha256(data).hexdigest())
            self.assertEqual(path.read_bytes(), data)

    def test_manifest_stays_embedded_and_luqie_guard_precedes_import(self):
        values = {}
        for node in ast.parse(BODY).body:
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
                if node.targets[0].id in ('MANIFEST', 'SCRIPT_HASHES'):
                    values[node.targets[0].id] = ast.literal_eval(node.value)
        files = [line.split() for line in values['MANIFEST'].strip().splitlines()]
        self.assertEqual(len(files), 26)
        self.assertEqual(sum(int(row[1]) for row in files), 9208399095)
        self.assertEqual(values['SCRIPT_HASHES']['storage_recopy.py'],
                         '34d8d8426ecf082186f9d0c3838d5c21af3d6fe767de28a49714cf4a5049f8ba')
        user_check = BODY.split("output_check = f'''", 1)[1].split("'''", 1)[0]
        self.assertLess(user_check.index('assert os.geteuid()==1000'),
                        user_check.index('from research.r45.storage_recopy import digest'))


if __name__ == '__main__':
    unittest.main()
