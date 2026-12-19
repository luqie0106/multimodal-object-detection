"""Signed one-day absolute cap. Scope: clocks only, never candidates or scoring."""
import math
import time

APPROVAL='Sentinel_8f15d4a923e8819190ef26d231177e26'
OPEN=1797663600  # 2026-12-19 15:00 UTC+08
CLOSE=1797688800  # 2026-12-19 22:00 UTC+08
WINDOW={'approval':APPROVAL,'time_zone':'UTC+08:00','open_unix':OPEN,'close_unix':CLOSE}
CLEANUP=25
GPU_MAX=480


def admit(wall=None):
    w=time.time() if wall is None else wall
    if not math.isfinite(w) or not OPEN<=w or w+GPU_MAX+CLEANUP>CLOSE:
        raise TimeoutError('no whole original Aux GPU envelope inside signed 15:00–22:00 UTC+08 window')
    return w


def wall_cutoff(started):
    if not math.isfinite(started) or not OPEN<=started<CLOSE:
        raise ValueError('invalid native GPU lease wall start')
    return min(started+GPU_MAX-8,CLOSE-CLEANUP)


class Deadline:
    def __init__(self,steady,wall):
        if not (math.isfinite(wall) and math.isfinite(steady) and wall<=CLOSE-CLEANUP):
            raise ValueError('outside signed clock or invalid deadline')
        self.steady=steady
        self.wall=wall

    def remaining(self,*,monotonic=None,wall=None):
        m=time.monotonic() if monotonic is None else monotonic
        w=time.time() if wall is None else wall
        if not (math.isfinite(m) and math.isfinite(w) and OPEN<=w<CLOSE):
            return float('-inf')
        return min(self.steady-m,self.wall-w)

    def require(self,min_s=0.):
        left=self.remaining()
        if left<=min_s:
            raise TimeoutError('Aux stopped at earlier signed wall/monotonic limit; keep immutable partial frames')
        return left
