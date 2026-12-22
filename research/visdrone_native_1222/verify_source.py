from pathlib import Path
import json,hashlib
D=Path.home()/'.local/share/mmd-q-ssd-20261221/dot-visdrone-native-1222'
j=json.loads((D/'official-source.json').read_bytes())
for f,oid in j['blobs'].items():
 b=(D/'official'/f).read_bytes();assert hashlib.sha1(b'blob '+str(len(b)).encode()+b'\x00'+b).hexdigest()==oid,f
print('source git blobs OK',len(j['blobs']),j['official_git_sha'])
