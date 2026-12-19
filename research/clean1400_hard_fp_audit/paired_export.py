"""Stream true RGB/IR whole context and lossless native-window pixels to a private viewer."""
import hashlib,io,json,re,sys,zipfile
from pathlib import Path
from PIL import Image,ImageOps,ImageMath
root=Path(sys.argv[1]).resolve()
rows=json.load(sys.stdin)
if len(rows)!=82 or len({r['stem'] for r in rows})!=82:raise ValueError('only frozen 82 unique samples')
M={}
with zipfile.ZipFile(sys.stdout.buffer,mode='w',compression=zipfile.ZIP_STORED) as out:
 for r in rows:
  stem=r['stem'];id=r['id'];w,h=r['dimensions'];win=tuple(r['focus'])
  if not re.fullmatch(r'[A-Za-z0-9_]+',stem) or not re.fullmatch(r'V[0-9]{2}',id):raise ValueError('unsafe or invalid identity')
  if not (0<=win[0]<win[2]<=w and 0<=win[1]<win[3]<=h):raise ValueError('window outside original')
  meta={'stem':stem,'dimensions':[w,h],'focus':win,'source':{}}
  for name in ('visible','infrared'):
   p=[x for x in (root/name).glob(stem+'.*') if x.is_file() and x.suffix.lower() in ('.jpg','.png','.jpeg','.webp','.tif','.tiff')]
   if len(p)!=1:raise ValueError('not one exact raw file per modality')
   data=p[0].read_bytes()
   with Image.open(io.BytesIO(data)) as im:
    if im.size!=(w,h):raise ValueError(f'{id} true dimensions differ {name}')
    mode=im.mode
    if im.mode.startswith('I') or im.mode=='F':
     lo,hi=im.getextrema()
     if hi<=lo:hi=lo+1
     rgb=im.convert('F').point(lambda x:(x-lo)*(255./(hi-lo))).convert('L').convert('RGB')
     transform=[float(lo),float(hi)]
    else:
     rgb=im.convert('RGB');transform=None
    small=ImageOps.contain(rgb,(560,360),Image.Resampling.LANCZOS)
    dest=io.BytesIO();small.save(dest,'JPEG',quality=96,subsampling=0)
    out.writestr(f'{id}/{name}-whole.jpg',dest.getvalue())
    dest=io.BytesIO();rgb.crop(win).save(dest,'PNG',compress_level=2)
    out.writestr(f'{id}/{name}-zoom.png',dest.getvalue())
   meta['source'][name]={'sha256':hashlib.sha256(data).hexdigest(),'filename':p[0].name,
                         'rawmode':mode,'raw_bytes':len(data),'visual_range_if_integer':transform}
  M[id]=meta
 out.writestr('manifest.json',json.dumps(M,sort_keys=True,allow_nan=False))
