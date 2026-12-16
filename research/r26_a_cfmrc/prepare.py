"""CF-MRC stage 1. Only A/B annotations; no holdout loader or model instantiation."""
from collections import Counter,defaultdict
from pathlib import Path
import hashlib,json,os,sys,random
import numpy as np

D=Path(__file__).resolve().parent
R=Path.cwd()/'runs/research'
C=R/'c3r-20261214a'
EC=R/'ecdet_x_migration_20261209/source-guarded-04/ecdetseg'
IRX=R/'irx-r12-20261213a/source/research/ecdet_long_20261211'
FA=C/'fa/final.pth'
FASHA='4d6a247891b5fdbb8d9916d27ef0c31b3bbe1e0b75b3602d25ef62cd5f495748'
sys.path[:0]=list(map(str,[EC,IRX,C/'formal',Path.cwd()]))
def read(p):return json.loads(p.read_text())
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()
def write(name,r):
    p=D/name;t=p.with_suffix('.tmp')
    t.write_text(json.dumps(r,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    t.replace(p)
def cfg(ix,training):
    from engine.core import YAMLConfig
    import irx_data
    c=YAMLConfig(str(C/'cfg/ecdet/ecdet_x_tx_1024_mmd_formal.yml'),device='cuda',resume=None,tuning=None)
    ann=(C if ix in ('A','B') else D)/(ix+'.json')
    for k in ('train_dataloader','val_dataloader'):
        ld=c.yaml_cfg[k];ds=ld['dataset']
        ld['num_workers']=0
        ds.update(type='CocoDetectionRGBIR',ann_file=str(ann),ir_folder=str(Path(ds['img_folder']).parent/'infrared'))
        ds['transforms']['ops'].append({'type':'StackIR'})
        if k=='train_dataloader':
            ld.update(drop_last=True,shuffle=True,total_batch_size=2)
            ds['transforms'].update(mosaic_epoch=15,stop_epoch=28)
            ld['collate_fn'].update(mixup_prob=0,mixup_epoch=15)
    return c.train_dataloader if training else c.val_dataloader
def split():
    scenes=Path('runs/val/mmd-r4a-scene-reviewed.json')
    meta=read(C/'split.json')
    assert sha(scenes)==meta['source']
    gs=read(scenes)['scene_groups']
    info={'source':os.environ['SRC'],'parent':str(FA),'class_order':meta['classes']}
    rec=read(C/'fa/run_receipt.json')
    assert rec['status']=='passed' and rec['identity']['train_annotation_sha256']==meta['ann_hash']['A']
    assert sha(FA)==rec['attempts'][-1]['final_checkpoint_sha256']==FASHA
    info.update(parent_sha=FASHA,split_source_sha=sha(C/'split.json'),IRX_sha=sha(IRX/'irx_data.py'))
    def base(key):
        p=C/(key+'.json'); assert sha(p)==meta['ann_hash'][key]
        d=read(p); g={i['id']:gs[Path(i['file_name']).stem] for i in d['images']}
        assert len(g)==700 and len(set(g.values()))=={'A':318,'B':290}[key]
        return d,g
    a,ag=base('A');b,bg=base('B')
    assert set(ag.values()).isdisjoint(bg.values())
    # R20 partition: shuffle sorted scene keys, stable descending GT, first lightest bucket.
    counts=Counter()
    for g in bg.values():counts[g]+=0
    for ann in b['annotations']:counts[bg[ann['image_id']]]+=1
    keys=sorted(counts);np.random.default_rng(20261220).shuffle(keys)
    bins=[set(),set()];total=[0,0]
    for g in sorted(keys,key=counts.get,reverse=True):
        k=int(np.argmin(total));bins[k].add(g);total[k]+=counts[g]
    assert not bins[0]&bins[1] and len(set.union(*bins))==290
    def save(key,d,group,choose):
        im=[x for x in d['images'] if group[x['id']] in choose]
        ids={x['id'] for x in im}
        anns=[x for x in d['annotations'] if x['image_id'] in ids]
        if not (D/(key+'.json')).exists():write(key+'.json',dict(d,images=im,annotations=anns))
        info[key]=dict(images=len(ids),scenes=len(choose),ann_sha=sha(D/(key+'.json')),gt=len(anns),
             counts=np.bincount([x['category_id'] for x in anns],minlength=12).tolist(),
             heights=Counter(str(x['height']) for x in im),steps=30*(len(ids)//2))
        return len(ids)
    n=save('H0',b,bg,bins[0]);assert save('H1',b,bg,bins[1])+n==700
    keys=sorted(set(ag.values()));np.random.default_rng(20261221).shuffle(keys)
    # Authorized change after G0-8. Maximal bit mask = earliest inclusion
    # in the original random order. Inputs: H0 length, ordered A scene sizes.
    sizes=Counter(ag.values());dp={0:0}
    for i,g in enumerate(keys):
        bit=1<<(len(keys)-1-i)
        for k,mask in list(dp.items()):
            u=k+sizes[g]
            dp[u]=max(dp.get(u,-1),mask|bit)
    best=min(dp,key=lambda k:(abs(k-n),-dp[k]))
    chosen={g for i,g in enumerate(keys) if (1<<(len(keys)-1-i))&dp[best]}
    m=save('A350dp',a,ag,chosen)
    prior=read(D/'freeze.json')
    assert info['H0']==prior['H0'] and info['H1']==prior['H1']
    assert chosen.isdisjoint(bg.values()) and m==best
    info.update(diff=abs(m-n),step_total=3*info['H0']['steps']+info['A350dp']['steps'],
        rule='nearest total, tie: lexicographically earliest inclusions in original seed 20261221 permutation')
    write('freeze-dp.json',info);assert abs(m-n)<=6
    return info
def prepare():
    info=split()
    import torch
    from torchvision.utils import save_image
    from engine.core import YAMLConfig
    from irx_data import IMAGENET_MEAN,IMAGENET_STD
    random.seed(20261216);torch.manual_seed(20261216)
    loader=cfg('H0',True);ds=loader.dataset;loader.set_epoch(0)
    assert ds._transforms.mosaic_epoch==15 and ds._transforms.stop_epoch==28
    assert loader.batch_size==2 and len(loader)*30==info['H0']['steps'] and loader.drop_last
    mean,std=(torch.tensor(a)[:,None,None] for a in [IMAGENET_MEAN,IMAGENET_STD])
    sheet=[];pairs=[]
    for i in (0,5,13,19,37,44,52,60,80):
        name=ds.coco.loadImgs(ds.ids[i])[0]['file_name']; assert (Path(ds.ir_folder)/name).is_file()
        pairs.append(name)
        x,y=ds[i]
        assert x.shape==(6,1024,1024) and y['image_id'].numel()==4
        if i in (60,80):sheet.extend([(v*std+mean)[:,::2,::2].clamp(0,1) for v in x.chunk(2)])
    save_image(torch.stack(sheet),D/'pairs.png',nrow=2)
    for e in (15,28):
        loader.set_epoch(e);assert ds[11][1]['image_id'].numel()==1
    valid=cfg('H1',False); x,y=next(iter(valid))
    assert x.shape==(1,6,1024,1024)
    write('data.json',dict(stems=pairs,valid_shape=list(x.shape),mosaic_sha=sha(D/'pairs.png'),strong_stop=28,mosaic_stop=15))
    print(info,flush=True)
if __name__=='__main__':prepare()
