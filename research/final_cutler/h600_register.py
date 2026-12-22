"""Prepare a single whitelisted native R5 spec; never change active stages/priority."""
from h600_gpu import *
import json
argv=[sys.executable,'-Bu',str(D/'h600_gpu.py')];N='dot-cutler-native-discovery-20261222'
spec={'id':N,'authorized':True,'authorization':'Sentinel_7b3601b03814819185836f3b22c7600b; Dot lead approves CPU-validated independent zero-training CutLER F/T/S short screen <=30min','directory':str(D/'r5'),'cwd':str(R),'gpu':True,'after':[],'requires_artifacts':[],'stages':[{'name':'official_CutLER_MaskClass_paired_blind_600','argv':argv,'resume_argv':argv}],'terminal_receipt':str(H/'gpu-complete.json'),'complete_outcomes':['CUTLER_NATIVE_BLIND_600'],'env':{'CUDA_VISIBLE_DEVICES':'0','HF_HUB_OFFLINE':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','PYTHONNOUSERSITE':'1','PYTHONDONTWRITEBYTECODE':'1'}}
if __name__=='__main__':
 assert len(names())==600 and sha(D/'score.json') and sha(D/'models/cutler_mrcnn_final.pth')=='ce565f88d416e7ec8dc3ab348e72d79ddfd4cb9a3ac2675262b2f648fc5c9aac'
 save(D/'h600-spec.json',spec)
