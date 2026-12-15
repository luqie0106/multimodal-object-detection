"""Finish-only access to existing torch CPU serialization, without changing producer libraries."""
import sys
from pathlib import Path

if len(sys.argv) == 2 and sys.argv[1] == 'finish' and Path(sys.argv[0]).parts[-3:] == ('source', 'h3_realhs', 'pack.py'):
    sys.path.append(str(Path.home()/'miniconda3/envs/fusion/lib/python3.10/site-packages'))
