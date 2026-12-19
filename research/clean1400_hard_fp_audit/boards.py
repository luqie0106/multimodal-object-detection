"""Private visual review sheet, exact paired originals. Never commits rendered images."""
import argparse,json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont, ImageOps
CLASSES=('person','boat','animal','seat','sign','bicycle','car','ball','light','garbage can','uav','tricycle')
FONT=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',16)
BOLD=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial Bold.ttf',18)
GT,OTHER,PRED='#26edb7','#ade6ff','#ffce33'
def xy(r,w,h):
 _,x,y,bw,bh,_=r
 return (w*(x-bw/2),h*(y-bh/2),w*(x+bw/2),h*(y+bh/2))
def locate(folder,stem):
 p=[x for x in folder.glob(stem+'.*') if x.is_file() and x.suffix.lower() in ('.jpg','.png','.jpeg','.webp','.tif','.tiff')]
 if len(p)!=1:raise ValueError(f'need one exact image for {folder.name}/{stem}')
 return p[0]
def cropbox(p,w,h):
 x,y,X,Y=xy(p,w,h);cx,cy=(x+X)/2,(y+Y)/2
 pw,ph=max(74,2.8*(X-x)),max(62,2.8*(Y-y))
 if pw/ph<1.25:pw=1.25*ph
 if pw/ph>1.95:ph=pw/1.95
 return max(0,round(cx-pw/2)),max(0,round(cy-ph/2)),min(w,round(cx+pw/2)),min(h,round(cy+ph/2))
def frame(im,p,g,rect,bounds,original_size=None):
 a,b,X,Y=rect
 ow,oh=original_size if original_size is not None else im.size
 cut=im if original_size is not None else im.crop(rect)
 thumb=ImageOps.contain(cut,bounds,Image.Resampling.LANCZOS if X-a>=bounds[0] else Image.Resampling.BICUBIC)
 cw,ch=thumb.size;sx,sy=cw/(X-a),ch/(Y-b)
 d=ImageDraw.Draw(thumb)
 def box(r,color,stroke,corner=False):
  x,y,u,v=xy(r,ow,oh)
  if min(u,X)<=max(x,a) or min(v,Y)<=max(y,b):return
  q=((x-a)*sx,(y-b)*sy,(u-a)*sx,(v-b)*sy)
  if corner:
   x,y,u,v=q;lh=min(11,max(2,(u-x)/3));ht=min(11,max(2,(v-y)/3))
   for x0,x1 in ((x,x+lh),(u,u-lh)):
    for y0,y1 in ((y,y+ht),(v,v-ht)):
     d.line([(x0,y1),(x0,y0),(x1,y0)],fill=color,width=stroke)
  else:d.rectangle(q,outline=color,width=stroke)
  return q
 for r in g:
  color=GT if r[0]==p[0] else OTHER;q=box(r,color,1)
  if q and rect!=(0,0,ow,oh):
   x,y,x1,y1=q
   if min(x1,cw)-max(0,x)>11 and min(y1,ch)-max(0,y)>7:
    d.text((max(0,x),max(0,y-13)),CLASSES[r[0]],font=FONT,fill=color,stroke_width=1,stroke_fill='black')
 box(p,PRED,2,corner=True)
 panel=Image.new('RGB',bounds,'#24262b');panel.paste(thumb,((bounds[0]-cw)//2,(bounds[1]-ch)//2))
 return panel
def render(data,raw,out,start=1,end=100,per=5):
 rows=json.loads(data.read_bytes());out.mkdir(parents=True,exist_ok=True);boards=[]
 md=json.loads((raw/'manifest.json').read_bytes()) if (raw/'manifest.json').exists() else None
 for r in rows:
  if not start<=int(r['id'][1:])<=end:continue
  w,h=r['dimensions'];pr=r['prediction'];gt=r['truth'];s=r['stem'];ims=[]
  focus=cropbox(pr,w,h)
  if md is None:
   for name in ('visible','infrared'):
    with Image.open(locate(raw/name,s)) as image:
     if image.size!=(w,h):raise ValueError(f'{r["id"]}: raw/registered {name} size mismatch')
     ims.append(image.convert('RGB'))
   views=[frame(im,pr,gt,(0,0,w,h),(320,192)) for im in ims]
   views += [frame(im,pr,gt,focus,(400,192)) for im in ims]
  else:
   witness=md[r['id']]
   if witness['stem']!=s or witness['dimensions']!=[w,h] or witness['focus']!=list(focus):
    raise ValueError(f'{r["id"]}: different native sampling frame')
   views=[]
   for which,fmt,rect,lim in [('whole','jpg',(0,0,w,h),(320,192)),('zoom','png',focus,(400,192))]:
    for name in ('visible','infrared'):
     with Image.open(raw/r['id']/f'{name}-{which}.{fmt}') as image:
      views.append(frame(image.convert('RGB'),pr,gt,rect,lim,original_size=(w,h)))
  boards.append((r,views))
 for j in range(0,len(boards),per):
  items=boards[j:j+per]
  panel=Image.new('RGB',(1480,39+220*len(items)),(27,29,34));draw=ImageDraw.Draw(panel)
  draw.text((14,8),'Full RGB    /    Full IR    /    Zoom RGB    /    Zoom IR      |    yellow candidate, green same-class GT, blue other GT',
            font=BOLD,fill='white')
  for k,(r,views) in enumerate(items):
   ry=39+220*k
   draw.text((11,ry),f"{r['id']}   target class: {r['class_name']}",font=BOLD,fill='white')
   x=13
   for v in views:
    panel.paste(v,(x,ry+24));x+=v.width+4
  dest=out/(items[0][0]['id']+'-'+items[-1][0]['id']+'.jpg')
  panel.save(dest,quality=93,optimize=True);print(dest)
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('sample',type=Path);p.add_argument('images',type=Path);p.add_argument('out',type=Path)
 p.add_argument('--start',type=int,default=1);p.add_argument('--end',type=int,default=100);p.add_argument('--per',type=int,default=5)
 a=p.parse_args();render(a.sample,a.images,a.out,a.start,a.end,a.per)
