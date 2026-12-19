"""B50 GPU memory policy. Importing and validating a permit is CPU safe."""
import json
import re

HARD='EXPLICIT_HARD_RESERVED'
SOFT='HISTORICAL_RESERVED_TELEMETRY_ONLY'

class MemoryPolicy:
    def __init__(self,cuda,stage,limit,permit):
        self.cuda=cuda;self.stage=stage;self.limit=limit;self.emitted=False
        mode=permit.get('reserved_mode',HARD)
        if mode not in (HARD,SOFT) or type(limit) is not int or limit<=0:
            raise ValueError('invalid VRAM policy')
        if mode==SOFT:
            # The new policy requires a separately bound explicit owner choice.
            owner=permit.get('reserved_mode_owner_confirmation','')
            if not re.fullmatch(r'Sentinel_[0-9a-f]{32}',owner) or owner==permit.get('owner_approval',permit.get('authorization')):
                raise PermissionError('telemetry-only policy needs exact independent owner confirmation')
        elif 'reserved_mode_owner_confirmation' in permit:
            raise ValueError('conflicting VRAM scope')
        self.hard=mode==HARD
        self.total=int(cuda.get_device_properties(0).total_memory)
        if not 0<limit<=self.total:
            raise ValueError('not the expected physical CUDA memory envelope')
        if self.hard:
            cuda.set_per_process_memory_fraction(limit/self.total)

    def check(self):
        peak=int(self.cuda.max_memory_reserved())
        if peak<=self.limit:
            return peak
        if self.hard:
            if self.stage=='fit':raise TimeoutError('bounded RTX5050 segment resource stop')
            raise ValueError('explicitly hard reserved memory ceiling reached')
        if not self.emitted:
            free,total=map(int,self.cuda.mem_get_info(0))
            if not 0<=free<=total:
                raise ValueError('invalid actual device memory readback')
            print(json.dumps(dict(event='TORCH_RESERVED_WARNING_NOT_OOM',stage=self.stage,
                  warning_line_bytes=self.limit,allocated=int(self.cuda.memory_allocated()),
                  reserved=int(self.cuda.memory_reserved()),reserved_peak=peak,
                  device_driver_used=total-free,device_driver_total=total)),flush=True)
            self.emitted=True
        # This branch does not catch failed allocations or real CUDA runtime
        # errors. Existing kernel, child, host, time and disk guards still apply.
        return peak
