"""Prepare a single whitelisted native R5 spec; never change active stages/priority."""
from h600_gpu import *
import json
argv=[sys.executable,'-Bu',str(D/'h600_gpu.py')];N='dot-omni3d-official-cuboid-20261222'
spec={'id':N,'authorized':True,'authorization':'Sentinel_7b3601b03814819185836f3b22c7600b; Dot lead approves CPU-validated independent zero-training Omni3D F/T short screen <=30min','directory':str(D/'r5'),'cwd':str(R),'gpu':True,'after':[],'requires_artifacts':[],'stages':[{'name':'official_CubeRCNN_single_blind_600','argv':argv,'resume_argv':argv}],'terminal_receipt':str(H/'gpu-complete.json'),'complete_outcomes':['OMNI3D_NATIVE_BLIND_600'],'env':{'CUDA_VISIBLE_DEVICES':'0','HF_HUB_OFFLINE':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','PYTHONNOUSERSITE':'1','PYTHONDONTWRITEBYTECODE':'1'}}
if __name__=='__main__':
 assert len(names())==600 and sha(D/'score.json') and sha(D/'models/cubercnn_DLA34_FPN.pth')=='fb60a7ae8e9b54bfac3bb46082856e5f4a06e05f3bd4f58295900ce05e5171df'
 save(D/'h600-spec.json',spec)
