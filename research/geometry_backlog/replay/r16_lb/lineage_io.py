"""Strict, atomic R16 provenance writer. No workflow inputs or algorithms here."""
from contextlib import contextmanager
from hashlib import sha256
import gzip
import json
import os
import uuid


def row(stem, origins, source_slots):
    if not isinstance(stem,str) or not stem or len(origins)!=100:
        raise ValueError('lineage must describe exactly 100 ordered output seats')
    rows=[]
    for source, ordinal in origins:
        # Enforce explicit identity types; do not silently coerce NumPy/float IDs.
        if type(source) is not int or type(ordinal) is not int or source not in (0,*source_slots):
            raise TypeError('non-native-integer/unknown lineage identity')
        if not 0<=ordinal<(100 if source==0 else 300):
            raise ValueError('invalid original lineage ordinal')
        rows.append((source,ordinal))
    if len(set(rows))!=len(rows):
        raise ValueError('the same source row supplies multiple output seats')
    return (json.dumps([stem,rows],separators=(',',':'),allow_nan=False)+'\n').encode('utf8')


def verify_lineage(path, stems, source_slots):
    h=sha256()
    with gzip.open(path,'rb') as data:
        for expected in stems:
            text=data.readline()
            if not text.endswith(b'\n'):
                raise ValueError('lineage missing a complete row')
            stem,origins=json.loads(text)
            if stem!=expected or row(stem,origins,source_slots)!=text:
                raise ValueError('wrong lineage order, schema or contents')
            h.update(text)
        if data.read(1):
            raise ValueError('unexpected extra lineage data')
    return h.hexdigest()


@contextmanager
def write_lineage(path, stems, source_slots):
    h=sha256(); written=0
    entries=tuple(stems)
    if len(set(entries))!=len(entries) or path.exists():
        raise ValueError('lineage output is occupied or expected IDs not unique')
    tmp=path.with_name('.'+path.name+'.'+uuid.uuid4().hex+'.part')
    try:
        with tmp.open('xb') as fd:
            with gzip.GzipFile(fileobj=fd,mode='wb',filename='',mtime=0,compresslevel=3) as packed:
                def emit(stem,origins):
                    nonlocal written
                    if written>=len(entries) or stem!=entries[written]:
                        raise ValueError('lineage rows not in fixed order')
                    data=row(stem,origins,source_slots)
                    packed.write(data);h.update(data);written+=1
                yield emit
            fd.flush();os.fsync(fd.fileno())
        if written!=len(entries) or verify_lineage(tmp,entries,source_slots)!=h.hexdigest():
            raise ValueError('missing or modified serialized provenance')
        if path.exists():
            raise FileExistsError(path)
        os.replace(tmp,path)
        fd=os.open(path.parent,os.O_RDONLY|os.O_DIRECTORY)
        try:os.fsync(fd)
        finally:os.close(fd)
    finally:
        tmp.unlink(missing_ok=True)
