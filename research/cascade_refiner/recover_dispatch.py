"""Authorized one-shot scoring recovery. No queue mutation or training entry."""
import sys
from pathlib import Path
import supervisor as S

S.OWNER='Sentinel_f786f6843a508191a51baeee4c774503'
S.CPU=2284
S.WALL=2880
S.UNIT='mmd-cas-r-wbf-roi-export-recovery-20261218a'
S.ENTRY=str(Path(__file__).resolve())
S.PAYLOAD='resume_export_only.sh'
# Previous formal run and bounded CPU boundary reproduction (charged conservatively).
S.CUMULATIVE_PRIOR=dict(gpu_s=99.48,cpu_s=113.182077,wall_s=116.41145486407913)

if __name__=='__main__':
    assert Path.cwd()==S.ROOT
    sys.exit(S.worker() if sys.argv[1:]==['worker'] else S.dispatch())
