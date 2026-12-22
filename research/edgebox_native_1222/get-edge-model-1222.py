import os,hashlib,json,urllib.request,urllib.parse
from pathlib import Path
p=Path('/tmp/mmd-edgebox-files-1222');p.mkdir(exist_ok=True)
def js(u):
 return json.load(urllib.request.urlopen(u,timeout=25))
def dl(url):return urllib.request.urlopen(url,timeout=120).read()
def h(b):return hashlib.sha256(b).hexdigest()
whlist=js('https://pypi.org/pypi/opencv-contrib-python-headless/4.11.0.86/json')['urls'];w,=[a for a in whlist if a['filename'].endswith('manylinux_2_17_x86_64.manylinux2014_x86_64.whl') and 'cp37' in a['filename']]
pk=p/w['filename'];pk.write_bytes(dl(w['url'])) if not pk.exists() else None
assert h(pk.read_bytes())==w['digests']['sha256']
# Fixed official tag, resolved to immutable GitHub SHA before download.
commit=js('https://api.github.com/repos/opencv/opencv_extra/commits/4.11.0')['sha'];u=f'https://raw.githubusercontent.com/opencv/opencv_extra/{commit}/testdata/cv/ximgproc/model.yml.gz';z=p/'model.yml.gz';z.write_bytes(dl(u)) if not z.exists() else None
meta=dict(model_url=u,model_revision=commit,model_sha256=h(z.read_bytes()),model_bytes=z.stat().st_size,wheel=pk.name,wheel_sha256=h(pk.read_bytes()),wheel_bytes=pk.stat().st_size,wheel_url=w['url']);(p/'donor.json').write_text(json.dumps(meta,indent=2));print(meta)
