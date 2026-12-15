from pathlib import Path
import hashlib
import json
import os

ROOT=Path.cwd()
OUT=ROOT/'runs/research/r22-r-h2-20261215'
H1=ROOT/'runs/research/r22-r-h1-20261215'
TRAIN=ROOT/'runs/rgbdt/mmd-r28-x-1024-cpu3'
R28=ROOT/'runs/ops/r28-jobs/mmd-r28-x-1024-cpu3/managed/final'
BANKS=(
 ROOT/'runs/research/ecdet_x_migration_20261209/formal-final-20261209a/final_export/final_ema_h600_raw_top300.json',
 ROOT/'runs/val/mmd-r12-rf-native/job-20261128-210723/result/candidates.json.gz',
 R28/'candidates.json.gz')
BANK_SHA=(
 'ce201580dae3ba6c176811f4306c4f6ba2fb4e6d74d5b40ba21dcc9121e19dc0',
 'afc2e94e017b341907d0b561b46605389bbadae357856c92a29abfc5b83af895',
 '130487c7593187563636cb9f7ebc6505fad82c10c9a620e40c8d42c2631e57b3')
HEAD_SHA='1138b6ca833474409d5caeedd767666436280b1978a738bc3fc8174873348e5f'
CK_SHA='592ccd9ca0c2e9bb4d7418f5854584cef18e0416050490514aad0b9271c136ff'
CFG_SHA='da853b70c7d279c54cb8952d509d1e89c793429b1e2dbd4b35bd011de0a48abd'
EMA_SHA='10e3574912bb267dd53327aa7e9599a564b78d7ac31f3ee33b08f41d17f8425c'
ANN=ROOT/'runs/data/mmd-r11-coco/val.json'
ANN_SHA='0c57974a0a4e56f102a8da8deffcb10e99875bccddc73449291139133ade304d'
TOL=1e-5

def sha(path):
    with path.open('rb') as f:
        h=hashlib.sha256()
        for chunk in iter(lambda:f.read(2**21),b''):h.update(chunk)
    return h.hexdigest()

def report(name,rec):
    dst=OUT/name
    tmp=dst.with_suffix('.tmp')
    tmp.write_text(json.dumps(rec,allow_nan=False,separators=(',',':'),default=lambda a:a.tolist())+'\n')
    tmp.replace(dst)

def src():
    return os.environ['H2_SOURCE']
