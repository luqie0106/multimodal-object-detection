"""Exercise source identity with Windows GBK defaults, without importing RF or CUDA."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import r11_deim_setup as deim
from r12_rfdetr import verify_source


class EncodingTests(unittest.TestCase):
    def gbk_default_open(self):
        real_read = Path.read_text
        def read_as_windows(path, encoding=None, errors=None, **kwargs):
            return real_read(path, encoding=encoding or 'gbk', errors=errors, **kwargs)
        return patch.object(Path, 'read_text', read_as_windows)

    def test_utf8_hash_under_gbk_keeps_newline_and_whitespace_semantics(self):
        text = '# 中文 → café\nvalue = "正确"\n'
        expected = sha256(text.rstrip().encode('utf-8') + b'\n').hexdigest()
        with TemporaryDirectory() as tmp:
            root = Path(tmp); source = root / 'module.py'
            for newline in ('\n', '\r\n'):
                source.write_bytes((text.rstrip() + '\n \t\n').replace('\n', newline).encode('utf-8'))
                with self.gbk_default_open():
                    # Prove this fixture reproduces the original default-codepage failure.
                    with self.assertRaises(UnicodeDecodeError): source.read_text()
                    verify_source(root, {'normalized_sha256': {'module.py': expected}})
            source.write_bytes((text + 'changed = True\n').encode('utf-8'))
            with self.gbk_default_open(), self.assertRaisesRegex(ValueError, 'Pinned RF source differs'):
                verify_source(root, {'normalized_sha256': {'module.py': expected}})

    def test_invalid_utf8_is_not_replaced_or_reinterpreted(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp); (root / 'module.py').write_bytes(b'#\xff\n')
            with self.assertRaises(UnicodeDecodeError):
                verify_source(root, {'normalized_sha256': {'module.py': '0'*64}})

    def test_deim_official_requirements_are_read_as_utf8(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'requirements.txt').write_bytes('# 官方依赖 → UTF-8\nPyYAML\n'.encode('utf-8'))
            with patch.object(deim, 'UPSTREAM', root), self.gbk_default_open():
                rows = deim.dependencies()
            self.assertIn('# 官方依赖 → UTF-8', rows)
            self.assertIn('PyYAML', rows)
            self.assertIn('transformers==4.51.3', rows)


if __name__ == '__main__': unittest.main()
