"""Generate the isolated approved B10 revision from the preserved previous release."""
import argparse
from pathlib import Path
import shutil


def one(s,src,dst):
    if s.count(src)!=1:raise ValueError('not exact base launch source: '+src[:90])
    return s.replace(src,dst)


def main():
    ap=argparse.ArgumentParser()
    for x in ('base_code','out_code'):ap.add_argument(x,type=Path)
    a=ap.parse_args(); d=a.out_code; src=a.base_code
    d.mkdir(parents=True)
    for p in ('asset_sha_preflight.py','dispatch_last_stage.py','e05_competition_eval.py','route_b.py',
              'ops.py','transfer_profiles.py'):
        shutil.copyfile(src/p,d/p)
    here=Path(__file__).resolve().parent
    for p in ('dual_decode.py','resume_state.py'):shutil.copyfile(here.parent/'future_dual_export'/p,d/p)
    for p in ('revision_hooks.py','locked_dual_pool.py','register_revision.py'):
        shutil.copyfile(here/p,d/p)
    f=(src/'formal_transfer.py').read_text()
    f=one(f,"save_tensor_only_model(model,a.out/'final-native.pth')",
        "save_tensor_only_model(model,a.out/'final-native.pth')\n        from revision_hooks import last_resume\n        last_resume(a,x,deadline,model,opt,train_rows)")
    f=one(f,"    result={}\n    for r in rows:", "    from revision_hooks import export_image, seal_raw\n    result={}; raw={}\n    for r in rows:")
    f=one(f,"            output,_=model.query_head.simple_test(features,[meta],rescale=False,return_encoder_output=True)\n            b,l=output[0]",
        "            b,l,raw_rows=export_image(model.query_head,features,meta)")
    f=one(f,"        result[Path(r['file_name']).stem]=normalized_rows(b.cpu().tolist(),l.cpu().tolist(),w,h)",
        "        key=Path(r['file_name']).stem\n        result[key]=normalized_rows(b.cpu().tolist(),l.cpu().tolist(),w,h)\n        raw[key]=raw_rows")
    f=one(f,"    write(a.out/'native-H600.json',dict(rows=result,endpoint=x['endpoint_sha256'],scope='LOCKED_H600_EVAL_ONLY'))",
        "    write(a.out/'native-H600.json',dict(rows=result,endpoint=x['endpoint_sha256'],scope='LOCKED_H600_EVAL_ONLY'))\n    seal_raw(a.out,raw,x['endpoint_sha256'])")
    (d/'formal_transfer.py').write_text(f)

    g=(src/'dispatch_b10.py').read_text()
    g=one(g,"ID='astra-codetr-swinb-last-stage-10e-20261218a'","ID='astra-codetr-swinb-last-stage-10e-dual-20261218a'")
    g=one(g,"AUTH='Sentinel_c1474bf304c081919a74061fc23b554a'","AUTH='Sentinel_904082f1b8948191b8000f3eeac7df89'")
    g=one(g,"CARD='Sentinel_d24cbc658c888191a87fe314d6cf4b8d'","CARD='Sentinel_0bba4e734a948191bcef365437b7c7d1'")
    start=g.index('def only_reference():'); end=g.index('\ndef preflight',start)
    g=g[:start]+"""def only_reference():
    from locked_dual_pool import preregister
    return preregister()
"""+g[end:]
    g=one(g,"before=None;after=None;p=None;rc=None;acct=None;groups=set();samples=[];plan=None;rid=None;fsha=None",
        "before=None;after=None;p=None;rc=None;acct=None;groups=set();samples=[];plan=None;rid=None;fsha=None;raw_sha=None;resume=None")
    g=one(g,"fsha=y['final_sha256'];verify(RUN/'fit'/'final-native.pth',fsha)",
        "fsha=y['final_sha256'];verify(RUN/'fit'/'final-native.pth',fsha)\n"
        "            resume=read(RUN/'fit'/'resume-release.json')\n"
        "            if resume['outcome']=='RESUME_STATE_SEALED': verify(RUN/'fit'/'final-resume.pth',resume['sha256'])")
    g=one(g,"fsha=sha(RUN/'export'/'native-H600.json')",
        "fsha=sha(RUN/'export'/'native-H600.json')\n"
        "            extra=read(RUN/'export'/'raw300-release.json')\n"
        "            if extra['outcome']=='RAW300_SEALED':\n"
        "                raw_sha=extra['sha256'];verify(RUN/'export'/'fusion-raw300.json',raw_sha)")
    g=one(g,"host_plan=plan,exit_code=rc,new_result_disk_bytes=size,error=bad,safe=safe,",
        "host_plan=plan,exit_code=rc,new_result_disk_bytes=size,error=bad,safe=safe,raw300_sha256=raw_sha,resume=resume,")
    g=one(g,"['mode']!='export' or read(RUN/'comparison-lock.json')['mode']!='STANDALONE_NATIVE_ONLY'",
        "['mode']!='export' or read(RUN/'comparison-lock.json')['mode']!='NATIVE100_AND_FIXED_C3_X4_PENDING_REF_REPLAY'")
    g=one(g,"        raise\n\n\nif __name__=='__main__':",
        "        raise\n"
        "    if exp['raw300_sha256']:\n"
        "        from locked_dual_pool import enqueue_cpu_sidecar\n"
        "        enqueue_cpu_sidecar()\n\n\nif __name__=='__main__':")
    (d/'dispatch_b10.py').write_text(g)

if __name__=='__main__':main()
