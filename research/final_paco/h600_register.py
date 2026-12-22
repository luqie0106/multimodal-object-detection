"""Prepare a single whitelisted native R5 spec; never change active stages/priority."""
from h600_gpu import *
import json
argv=[sys.executable,'-Bu',str(D/'h600_gpu.py')];N='dot-paco-official-whole-typed-parts-20261222'
spec={'id':N,'authorized':True,'authorization':'Sentinel_7b3601b03814819185836f3b22c7600b; Dot lead approves CPU-validated independent zero-training PACO F/T/S/O short screen <=30min','directory':str(D/'r5'),'cwd':str(R),'gpu':True,'after':[],'requires_artifacts':[],'stages':[{'name':'official_PACO_single_blind_600','argv':argv,'resume_argv':argv}],'terminal_receipt':str(H/'gpu-complete.json'),'complete_outcomes':['PACO_NATIVE_BLIND_600'],'env':{'CUDA_VISIBLE_DEVICES':'0','HF_HUB_OFFLINE':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','PYTHONNOUSERSITE':'1','PYTHONDONTWRITEBYTECODE':'1'}}
if __name__=='__main__':
 assert len(names())==600 and sha(D/'fit.json')=='6c488e221eb12670b382b6a6ee91e86fd889d864ee7a384e0203dd3c47bc02cb'
 save(D/'h600-spec.json',spec)
