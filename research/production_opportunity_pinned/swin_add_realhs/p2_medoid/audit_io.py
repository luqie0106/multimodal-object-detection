"""Publish only complete gzip JSON records; never a visible partial forensic audit."""
import gzip
import io
import json
import os
import uuid


def write_audit(path, value):
    tmp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        with tmp.open('xb') as raw:
            with gzip.GzipFile(fileobj=raw, mode='wb', filename='', mtime=0) as z:
                with io.TextIOWrapper(z, encoding='utf-8') as f:
                    json.dump(value, f, separators=(',', ':'), allow_nan=False)
            raw.flush()
            os.fsync(raw.fileno())
        assert not path.exists()
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def verify_restored_audit(path, stems, *, want_images, want_rows):
    """Read after sealing, before any sampler sees the recovered candidates."""
    with gzip.open(path,'rt',encoding='utf-8') as f:
        a=json.load(f)
    if type(a) is not dict or len(a)!=want_images or not set(a)<=set(stems):
        raise ValueError('incorrect recovered audit image coverage')
    want={'seat','medoid_member','trajectory','old_representatives','witnesses','agreement'}
    def ident(pair,lo,hi):
        if (type(pair) is not list or len(pair)!=2 or any(type(x) is not int for x in pair)
            or not lo<=pair[0]<hi or pair[1]<0):
            raise ValueError('invalid exact medoid lineage identity')
        return tuple(pair)
    rows=0
    for image in a.values():
        if not isinstance(image,list) or not image:
            raise ValueError('empty/wrong recovered audit rows')
        seen=-1
        for x in image:
            if type(x) is not dict or set(x)!=want or type(x['seat']) is not int or not seen<x['seat']<100:
                raise ValueError('bad recovered audit seat or order')
            seen=x['seat']
            w=ident(x['medoid_member'],0,26)
            refs=x['old_representatives']; witness=x['witnesses']
            if not isinstance(refs,list) or len(refs)<2 or not isinstance(witness,list) or not 1<=len(witness)<=2:
                raise ValueError('missing prior representatives/witnesses')
            known={}
            for y in refs:
                if type(y) is not list or len(y)!=3 or type(y[2]) is not str or not y[2]:
                    raise ValueError('invalid representation')
                t=ident(y[:2],0,26)
                if t in known:raise ValueError('duplicate representative')
                known[t]=y[2]
            ws=[ident(y,26,28)[0] for y in witness]
            if w not in known or known[w]!=x['trajectory'] or ws!=sorted(set(ws)):
                raise ValueError('missing witness or winner identity')
            q=x['agreement']
            if type(q) is not list or len(q)!=2 or any(type(n) is not int for n in q) or not 0<=q[0]<q[1]<=10*len(ws):
                raise ValueError('invalid witness agreement')
            rows+=1
    if rows!=want_rows:
        raise ValueError('incorrect recovered audit row coverage')
    return rows
