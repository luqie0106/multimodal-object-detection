from common import *
assert Path.cwd()==R
C=census();sc=C.load('S')['scene_groups']
z={}
for arm in 'AB':
 im=C.load(arm)['images'];assert len(im)==700
 z[arm]={r['file_name']:str(sc[Path(r['file_name']).stem]) for r in im}
assert not set(z['A'].values())&set(z['B'].values())
put(D/'input-image-list.json',z)
