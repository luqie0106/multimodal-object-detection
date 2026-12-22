"""Small A700-only documented semantics review; never used as proposals or to evaluate B."""
from pathlib import Path
from PIL import Image,ImageDraw
import json,hashlib,sys
R=Path.home()/'projects/mmd';P=Path.home()/'.local/share/mmd-q-ssd-20261221/dot-mapillary-native-1222'
sys.path.insert(0,str(R/'runs/research/astra-r7-guided-c2-paired-20261220a/source'))
import census
a=census.load('A');g=census.load('S')['scene_groups'];im={i['id']:i for i in a['images']};items=[];images=[]
for cat in [8,4,3,9]:
 pick={}
 for z in sorted((z for z in a['annotations'] if int(z['category_id'])==cat and not z['iscrowd']),key=lambda z:hashlib.sha256(str(z['id']).encode()).digest()):
  v=im[z['image_id']];s=Path(v['file_name']).stem
  if str(g[s]) in pick:continue
  pick[str(g[s])]=z;x,y,w,h=z['bbox'];ix,iy,iw,ih=map(float,z['bbox']);m=max(iw,ih,40)*1.15
  with Image.open(R/'datasets/Train2000/visible'/v['file_name']) as f:
   f=f.convert('RGB');L=max(0,int(x+w/2-m));T=max(0,int(y+h/2-m));Q=min(f.width,int(x+w/2+m));B=min(f.height,int(y+h/2+m));q=f.crop((L,T,Q,B));dr=ImageDraw.Draw(q);dr.rectangle((int(x-L),int(y-T),int(x+w-L),int(y+h-T)),outline=(255,90,60),width=1);q.thumbnail((150,132));o=Image.new('RGB',(160,156));o.paste(q,(0,0));ImageDraw.Draw(o).text((1,134),f'A {s} cat{cat}',fill='white');images.append(o)
  items.append({'stem':s,'category':cat,'ann':z['id']})
  if len(pick)>=5:break
dst=Image.new('RGB',(800,156*4)); dd=ImageDraw.Draw(dst)
for i,im0 in enumerate(images):dst.paste(im0,((i%5)*160,(i//5)*156))
dst.save(P/'A-taxonomy-private.jpg');(P/'A-taxonomy-sample.json').write_text(json.dumps(items))
