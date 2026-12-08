"""Windows-only CPU process constraints, applied before numerical imports."""
import ctypes
from ctypes import wintypes
import os


def memory_snapshot(minimum_free_gib=0):
    if os.name != 'nt':
        raise RuntimeError('Actual environment admission is Windows-first')
    class Memory(ctypes.Structure):
        _fields_=[('length',wintypes.DWORD),('load',wintypes.DWORD)]+[(n,ctypes.c_ulonglong) for n in
            ('total_physical','available_physical','total_page','available_page','total_virtual','available_virtual','available_extended')]
    value=Memory(); value.length=ctypes.sizeof(value)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(value)):
        raise ctypes.WinError()
    available=value.available_physical/2**30
    if available < minimum_free_gib:
        raise MemoryError(f'Research exits: available host RAM {available:.2f} GiB')
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    kernel.GetCurrentProcess.restype=wintypes.HANDLE
    kernel.GetPriorityClass.argtypes=[wintypes.HANDLE]
    kernel.GetPriorityClass.restype=wintypes.DWORD
    class Counters(ctypes.Structure):
        _fields_=[('cb',wintypes.DWORD),('PageFaultCount',wintypes.DWORD)]+[(n,ctypes.c_size_t) for n in
            ('PeakWorkingSetSize','WorkingSetSize','QuotaPeakPagedPoolUsage','QuotaPagedPoolUsage',
             'QuotaPeakNonPagedPoolUsage','QuotaNonPagedPoolUsage','PagefileUsage','PeakPagefileUsage')]
    counters=Counters(); counters.cb=ctypes.sizeof(counters)
    psapi=ctypes.WinDLL('psapi',use_last_error=True)
    psapi.GetProcessMemoryInfo.argtypes=[wintypes.HANDLE,ctypes.POINTER(Counters),wintypes.DWORD]
    if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(),ctypes.byref(counters),counters.cb):
        raise ctypes.WinError(ctypes.get_last_error())
    return {'free_gib':available,'memory_load_percent':value.load,
            'pid':os.getpid(),'parent_pid':os.getppid(),'working_set_bytes':counters.WorkingSetSize,
            'peak_working_set_bytes':counters.PeakWorkingSetSize,
            'priority_class':kernel.GetPriorityClass(kernel.GetCurrentProcess()),
            'cuda_visible_devices':os.environ.get('CUDA_VISIBLE_DEVICES')}


def constrain():
    for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
        os.environ[key]='1'
    os.environ['CUDA_VISIBLE_DEVICES']='-1'
    os.environ['PYTHONDONTWRITEBYTECODE']='1'
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    kernel.GetCurrentProcess.restype=wintypes.HANDLE
    kernel.SetPriorityClass.argtypes=[wintypes.HANDLE,wintypes.DWORD]
    kernel.SetPriorityClass.restype=wintypes.BOOL
    if not kernel.SetPriorityClass(kernel.GetCurrentProcess(),0x4000):
        raise ctypes.WinError(ctypes.get_last_error())
    result=memory_snapshot(minimum_free_gib=4)
    if result['priority_class']!=0x4000:
        raise RuntimeError('BelowNormal was not applied')
    return result
