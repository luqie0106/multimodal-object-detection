"""Bounded pageable prefetch of existing exact native inputs."""
from torch.utils.data import Dataset,DataLoader
import fit
class NativeRows(Dataset):
    def __init__(self,rows):self.rows=rows
    def __len__(self):return len(self.rows)
    def __getitem__(self,n):return fit.raw_batch(self.rows[n],bool(n%2))
def init_worker(_):
    import cv2,torch
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
def one(row):
    assert len(row)==1
    return row[0]
def loader(rows):
    return DataLoader(NativeRows(rows),batch_size=1,shuffle=False,num_workers=2,prefetch_factor=1,
                      multiprocessing_context='spawn',persistent_workers=False,pin_memory=False,
                      worker_init_fn=init_worker,collate_fn=one,timeout=40)
