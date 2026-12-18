"""Build only isolated v5 Python source overlays; inherited v4 is verified, never written."""
import hashlib,json,pathlib,subprocess
D=pathlib.Path(__file__).resolve().parent
V4=D.parent/'v4-frozen'
PINS={
 'mmdetection/projects/CO-DETR/codetr/transformer.py':'06bc8232a42da68a52b7d5c28e99a95f99b3a099502503d026462b184e462d01',
 'py/mmcv/ops/multi_scale_deform_attn.py':'223a5406010eb5109bd8a12c06b589baf876db02c4192fdac93c85097e659727',
}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def replace_once(s,old,new,n=1):
    assert s.count(old)==n,(old[:70],s.count(old),n)
    return s.replace(old,new)
def dino(s):
    a=s.index('class CoDinoTransformer(')
    b=s.index('\n@MODELS.register_module()',a) if '\n@MODELS.register_module()' in s[a:] else len(s)
    p=s[a:b]
    old='''        spatial_shapes = torch.as_tensor(
            spatial_shapes, dtype=torch.long, device=feat_flatten.device)
        level_start_index = torch.cat((spatial_shapes.new_zeros(
            (1, )), spatial_shapes.prod(1).cumsum(0)[:-1]))'''
    new='''        # v5: host exact tuple from the live flattened feature maps.
        from fused_msda import layout
        host_spatial_shapes = tuple(spatial_shapes)
        spatial_shapes, level_start_index = layout(host_spatial_shapes, feat_flatten.device)'''
    p=replace_once(p,old,new,2)
    p=replace_once(p,'            spatial_shapes, valid_ratios, device=feat.device)','            host_spatial_shapes, valid_ratios, device=feat.device)')
    p=replace_once(p,'            memory, mask_flatten, spatial_shapes)','            memory, mask_flatten, host_spatial_shapes)')
    return s[:a]+p+s[b:]
def mmcv(s):
    s=replace_once(s,'        assert (spatial_shapes[:, 0] * spatial_shapes[:, 1]).sum() == num_value',
       '        from fused_msda import validate_layout\n        validate_layout(spatial_shapes, level_start_index, num_value, value.device)')
    a=s.index('        if ((IS_CUDA_AVAILABLE and value.is_cuda)')
    b=s.index('\n        output = self.output_proj(output)',a)
    return s[:a]+'''        from ops_bridge import route_a_apply
        output = route_a_apply(value, spatial_shapes, level_start_index,
                               sampling_locations, attention_weights, self.im2col_step)
'''+s[b:]
def symlink_tree(src,dst,parts,txt):
    dst.mkdir(exist_ok=False)
    assert (src/parts[0]).exists()
    for p in src.iterdir():
        q=dst/p.name
        if p.name!=parts[0]:q.symlink_to(p)
        elif len(parts)>1:symlink_tree(p,q,parts[1:],txt)
        else:q.write_text(txt)

def main():
    assert sha(V4/'SHA256SUMS')=='ce1f2f18bb91c33b8004f9180bdd17f242562d9ea9f2ec17d1c4b3f5ebce4bd2'
    subprocess.run(['sha256sum','--quiet','-c','SHA256SUMS'],cwd=V4,check=True)
    assert not (D/'overlay-identity.json').exists()
    out={}
    for (n,h),fn in zip(PINS.items(),(dino,mmcv)):
        p=V4/n
        # Overlay patches are from exact verified files, never working-tree ambience.
        assert sha(p)==h,n
        s=fn(p.read_text())
        a=pathlib.Path(n).parts
        symlink_tree(V4/a[0],D/a[0],a[1:],s)
        out[n]=dict(parent_sha256=h,isolated_sha256=sha(D/n))
    for n in ('cpu-admission.json','rpn-regression.log','focal-cpu.log','focal-cpu.time','test_focal_cpu.py'):
        (D/n).symlink_to(V4/n)
    (D/'overlay-identity.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,indent=2))
if __name__=='__main__':main()
