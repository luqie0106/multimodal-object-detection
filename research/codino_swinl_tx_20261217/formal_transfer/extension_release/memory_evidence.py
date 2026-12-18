"""Telemetry is observational only; deliberately does not catch torch/driver exceptions."""
THRESHOLD=int(7.35*(1<<30))
def snapshot(cuda):
    counters=dict(allocated_bytes=int(cuda.memory_allocated()),
                  reserved_bytes=int(cuda.memory_reserved()),
                  allocated_peak_bytes=int(cuda.max_memory_allocated()),
                  reserved_peak_bytes=int(cuda.max_memory_reserved()),
                  telemetry_warning_above_bytes=THRESHOLD)
    counters['reserved_warning']=counters['reserved_peak_bytes']>THRESHOLD
    if counters['reserved_warning']:
        counters['warning']='Torch allocator reserve exceeded historical 7.35 GiB telemetry line; not itself CUDA OOM.'
    return counters
def classification(e,oom_class):
    if isinstance(e,oom_class):return 'CUDA_ALLOCATOR_OOM'
    s=str(e).lower()
    if any(v in s for v in ('cuda error:', 'cuda driver error','illegal memory access','cublas_status','cudnn_status','cuda out of memory')):
        return 'CUDA_OR_DRIVER_FATAL'
    return 'ENGINEERING_STOP'
