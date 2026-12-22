"""Low-priority, train-split separated frozen FCOS P3 + real/LP C2 dense detector on actual images."""
import os,sys,json,gzip,hashlib,time,resource
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch,cv2
from torch import nn
import torch.nn.functional as F
from torchvision.ops import batched_nms
R=Path.home()/'projects/mmd';P=Path.home()/'.local/share/mmd-q-ssd-20261221/dot-fcos-c2-native-1222';P.mkdir(exist_ok=True)
S0=R/'runs/research/astra-round7-fcos-p2-paired-smoke-20261220a';sys.path[:0]=[str(S0/'source'),str(R/'runs/research/astra-r7-guided-c2-paired-20261220a/source')]
import census, fcos_p2 as FC
assert Path.cwd()==R and os.environ.get('CUDA_VISIBLE_DEVICES')==''
torch.set_num_threads(1);cv2.setNumThreads(0);torch.manual_seed(46)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,j):
    data=json.dumps(j,separators=(',',':'),allow_nan=False).encode();q=p.with_name(p.name+'.part')
    q.write_bytes(gzip.compress(data,mtime=0) if p.suffix=='.gz' else data);q.replace(p)
def load(p):return json.loads(gzip.decompress(p.read_bytes()) if p.suffix=='.gz' else p.read_bytes())
def atom(p,object):
    q=p.with_name(p.name+'.part');torch.save(object,q);q.replace(p)
def roster(images,scene):
    v={}
    for im in sorted(images,key=lambda im:hashlib.sha256(('46|'+im['file_name']).encode()).digest()):
        v.setdefault(str(scene[Path(im['file_name']).stem]),im)
    return list(v.values())
def donor():
    model=FC.build('real',1024,coco_path=S0/'donor/fcos_resnet50_fpn_coco-99b0c9b7.pth',coco_sha='99b0c9b7cfb1527d782db86b91d207f00547c792fb4103fc612b651d0a07b9e7').eval()
    torch.manual_seed(46);proj=torch.randn(32,256,1,1)/16
    return model,proj
@torch.no_grad()
def fields(model,proj,im):
    z=cv2.imread(str(R/'datasets/Train2000/visible'/im['file_name']));assert z.shape[:2]==(im['height'],im['width'])
    x=torch.from_numpy(z[:,:,::-1].copy()).permute(2,0,1).float()/255; frames,_=model.transform([x],None);b=model.backbone
    fields=b.body(frames.tensors);c2=fields.pop('c2');p3=b.fpn(fields)['0']
    c2=F.conv2d(c2,proj);p3=F.interpolate(F.conv2d(p3,proj),size=c2.shape[-2:],mode='nearest')
    H,W=c2.shape[-2:]; nh,nw=frames.image_sizes[0]
    def array(z):
        # Fixed channel projection, then spatially independent linear descriptors at aligned point.
        a=F.avg_pool2d(z,3,1,1); aa=F.avg_pool2d(z,7,1,3);pad=F.pad(a,(2,2,2,2),mode='replicate')
        return torch.cat([p3,z,a,aa,pad[:,:,2:2+H,4:4+W]-pad[:,:,2:2+H,:W],pad[:,:,4:4+H,2:2+W]-pad[:,:,:H,2:2+W]],1)[0].permute(1,2,0)
    return [array(c2), array(F.interpolate(F.avg_pool2d(c2,2,2),size=(H,W),mode='nearest'))],(nh,nw)
def samples(tg,shape,unpad,im):
    H,W=shape;nh,nw=unpad;rng=np.random.default_rng(im['id']+46);xy={};bb=[]
    for b in tg:
        if b.get('iscrowd'):continue
        x,y,w,h=np.array(b['bbox'])*np.array([nw/im['width'],nh/im['height']]*2)
        if min(w,h)<=0:continue
        bb.append((x,y,w,h))
        if (w*h)**.5>64:continue
        cx=x+w/2;cy=y+h/2
        for iy in range(max(0,int(cy/4)-1),min(H,int(cy/4)+2)):
            for ix in range(max(0,int(cx/4)-1),min(W,int(cx/4)+2)):
                dx=cx/4-ix-.5;dy=cy/4-iy-.5
                if abs(dx)>max(.51,min(1.5,w/8)) or abs(dy)>max(.51,min(1.5,h/8)):continue
                cost=dx**2+dy**2
                if (iy,ix) not in xy or cost<xy[iy,ix][0]:xy[iy,ix]=(cost,int(b['category_id'])+1,[dx,dy,np.log(w/16),np.log(h/16)])
    for iy,ix in zip(rng.integers(0,max(1,nh//4),600),rng.integers(0,max(1,nw//4),600)):
        if (iy,ix) not in xy and not any(x<=ix*4+2<=x+w and y<=iy*4+2<=y+h for x,y,w,h in bb):xy[iy,ix]=(9,0,[0]*4)
    idx=torch.as_tensor(list(xy),dtype=torch.long);return idx,torch.tensor([z[1] for z in xy.values()]),torch.tensor([z[2] for z in xy.values()]).float()
class Net(nn.Module):
    def __init__(self):super().__init__();self.net=nn.Sequential(nn.Linear(192,128),nn.ReLU(),nn.Linear(128,64),nn.ReLU());self.logits=nn.Linear(64,13);self.reg=nn.Linear(64,4)
    def forward(self,x):h=self.net(x);return self.logits(h),self.reg(h)
def main():
    A=census.load('A');scene=census.load('S')['scene_groups'];safe=load(P.parent/'d-thermal-r18-20261222/payload/b700-image-only.json'); B=roster(safe['images'],scene);Aims=roster(A['images'],scene)
    assert not ({str(scene[Path(k['file_name']).stem]) for k in Aims}&{str(scene[Path(k['file_name']).stem]) for k in B})
    ann=defaultdict(list)
    for a in A['annotations']:ann[a['image_id']].append(a)
    m,proj=donor();ts=time.time(); ft=P/'A';ft.mkdir(exist_ok=True)
    for j,im in enumerate(Aims):
        p=ft/(str(im['id'])+'.pt')
        if p.exists():continue
        a,shape=fields(m,proj,im);i,y,b=samples(ann[im['id']],a[0].shape[:2],shape,im)
        atom(p,(torch.stack([q[i[:,0],i[:,1]].half() for q in a]),y,b))
        if j%40==0:print('A features',j+1,len(Aims),flush=True)
    files=[ft/(str(im['id'])+'.pt') for im in Aims]; ds=[torch.load(f,weights_only=True) for f in files];x=torch.cat([a[0] for a in ds],1);y=torch.cat([a[1] for a in ds]);b=torch.cat([a[2] for a in ds]);del ds
    ms=[];stats=[];pos=torch.where(y>0)[0];neg=torch.where(y==0)[0]
    for k in (0,1):
        ck=P/f'model-{k}.pt';torch.manual_seed(46);net=Net();oo=torch.optim.AdamW(net.parameters(),lr=.001);g=torch.Generator().manual_seed(46);losslog=[]
        if not ck.exists():
            z=x[k].float();mu=z.mean(0);sd=z.std(0).clamp_min(.05);z=(z-mu)/sd
            for step in range(2100):
                ix=torch.cat([pos[torch.randint(len(pos),(64,),generator=g)],neg[torch.randint(len(neg),(192,),generator=g)]])
                cls,reg=net(z[ix]);loss=F.cross_entropy(cls,y[ix])+F.smooth_l1_loss(reg[:64],b[ix[:64]]);oo.zero_grad();loss.backward();oo.step()
                if (step+1)%700==0:losslog.append(float(loss.detach()))
            atom(ck,{'net':net.state_dict(),'optimizer':oo.state_dict(),'sample_rng':g.get_state(),'torch_rng':torch.get_rng_state(),'step':2100,'lr':.001,'mu':mu,'sd':sd,'loss':losslog});del z
        state=torch.load(ck,weights_only=True);assert state['step']==2100;net.load_state_dict(state['net']);net.eval();ms.append(net);stats.append((state['mu'],state['sd'],state['loss']))
    del x; bd=P/'B';bd.mkdir(exist_ok=True)
    with torch.no_grad():
        for j,im in enumerate(B):
            p=bd/(str(im['id'])+'.json.gz')
            if p.exists():continue
            xx,(nh,nw)=fields(m,proj,im); out={}
            for k,name in enumerate(('T','S')):
                f=xx[k];H,W=f.shape[:2]; cls,reg=ms[k]((f-stats[k][0])/stats[k][1]);z=cls.softmax(-1)[:,:,1:].permute(2,0,1).contiguous()
                z[:,int(np.ceil(nh/4)):,:]=0;z[:,:,int(np.ceil(nw/4)):]=0
                z*=z==F.max_pool2d(z,3,1,1)
                v,idx=z.flatten().topk(1000,sorted=True);cl=idx//(H*W);iy=(idx//W)%H;ix=idx%W;d=reg[iy,ix];cx=(ix+.5+d[:,0])*4;cy=(iy+.5+d[:,1])*4
                wh=torch.exp(d[:,2:].clamp(-4,4))*16;bx=torch.stack([(cx-wh[:,0]/2).clamp(0,nw),(cy-wh[:,1]/2).clamp(0,nh),(cx+wh[:,0]/2).clamp(0,nw),(cy+wh[:,1]/2).clamp(0,nh)],-1)
                ok=(v>=.001)&(bx[:,2]>bx[:,0])&(bx[:,3]>bx[:,1]);bx,v,cl=bx[ok],v[ok],cl[ok];pick=batched_nms(bx,v,cl,.70)[:300]
                bx=bx[pick]/torch.tensor([nw,nh,nw,nh]); xy=torch.cat([(bx[:,:2]+bx[:,2:])/2,bx[:,2:]-bx[:,:2]],1)
                out[name]=[[int(c),*box,float(s)] for c,box,s in zip(cl[pick],xy.tolist(),v[pick])]
            dump(p,out)
            if j%40==0:print('B native',j+1,len(B),flush=True)
    dump(P/'before-labels.json',dict(A=len(Aims),B=len(B),particles_A=int(len(y)),positive_A=int(len(pos)),models={str(k):sha(P/f'model-{k}.pt') for k in (0,1)},b_shards={str(i['id']):sha(bd/(str(i['id'])+'.json.gz')) for i in B},losses={str(k):v[2] for k,v in enumerate(stats)},wall_s=time.time()-ts,cpu_s=time.process_time(),rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,B_labels_read=False))
if __name__=='__main__':main()
