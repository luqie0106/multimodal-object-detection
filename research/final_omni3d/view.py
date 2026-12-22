"""Crop off unavailable rendering/train dependencies, leaving pinned forward implementations untouched.
This is a private CPU-only inference view, not a fake pytorch3d installation or a training entry."""
from pathlib import Path
import ast,hashlib,sys
D=Path.home()/'.local/share/mmd-q-ssd-20261221/dot-omni3d-final-1222'
V=D/'vendor';off=V/'omni3d-778bd0210e5e1b584cc52daeba57cae3a3ee8c4e';view=D/'infer-view';cube=view/'cubercnn';sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def module(p,s):
 f=view/p;f.parent.mkdir(parents=True,exist_ok=True);f.write_text(s)
 while f.parent!=view:f=f.parent;(f/'__init__.py').touch(exist_ok=True)
def select(raw,names):
 t=ast.parse(raw);defs={n.name:ast.get_source_segment(raw,n) for n in t.body if isinstance(n,ast.FunctionDef)}
 return '\n\n'.join(defs[k] for k in names)+'\n'
def render():
 assert sha(V/'official.tar.gz')=='8389c512ad63c7de3df3bf127ed5d519e8117447f81bf3f47baa96ed97a76a9b'
 rot=V/'rotation_conversions.py';assert sha(rot)=='a40594ac49e0f2e95b0e9d39003e169a68a8e3f04f53d4fe17c4e51c97144509'
 s=rot.read_text();module('official_rot.py','import torch\nimport torch.nn.functional as F\n'+select(s,['_copysign','rotation_6d_to_matrix','axis_angle_to_quaternion','quaternion_to_matrix','axis_angle_to_matrix','_axis_angle_rotation','euler_angles_to_matrix']))
 module('cubercnn/util.py','import torch, numpy as np, math\nfrom official_rot import axis_angle_to_matrix\n'+select((off/'cubercnn/util/math_util.py').read_text(),['to_float_tensor','compute_virtual_scale_from_focal_spaces','scaled_sigmoid','get_cuboid_verts_faces','R_from_allocentric']))
 for rel in ['config/config.py','modeling/backbone/dla.py','modeling/proposal_generator/rpn.py','modeling/roi_heads/cube_head.py','modeling/roi_heads/fast_rcnn.py','modeling/roi_heads/roi_heads.py','modeling/meta_arch/rcnn3d.py']:
  s=(off/'cubercnn'/rel).read_text().replace('from pytorch3d.transforms.rotation_conversions import _copysign','from official_rot import _copysign').replace('from pytorch3d.transforms import','from official_rot import').replace('from cubercnn import util, vis','from cubercnn import util')
  if rel.endswith('roi_heads/roi_heads.py'):
   old='from pytorch3d.transforms.so3 import (\n    so3_relative_angle\n)';assert old in s;s=s.replace(old,'# angular loss is training only; this inference view must not be trained')
  module('cubercnn/'+rel,s)
 module('cubercnn/modeling/roi_heads/__init__.py','from .roi_heads import build_roi_heads\n')
 sys.path.insert(0,str(view))
