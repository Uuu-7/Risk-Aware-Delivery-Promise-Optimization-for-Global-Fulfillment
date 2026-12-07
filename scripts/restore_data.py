"""Restore byte-identical official CSVs from lossless gzip parts (stdlib only)."""
import argparse,gzip,hashlib,io,json,os,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
class Parts(io.RawIOBase):
 def __init__(self,paths):self.paths=iter(paths);self.current=None
 def readable(self):return True
 def readinto(self,buffer):
  while True:
   if self.current is None:
    try:self.current=next(self.paths).open('rb')
    except StopIteration:return 0
   n=self.current.readinto(buffer)
   if n:return n
   self.current.close();self.current=None
 def close(self):
  if self.current:self.current.close()
  super().close()
def restore(verify_only=False):
 manifest=json.loads((ROOT/'data/raw/manifest.json').read_text(encoding='utf-8'))
 for spec in manifest['files']:
  name=spec['name']
  if Path(name).name!=name:raise ValueError('Unsafe CSV name')
  target=ROOT/'data'/name;paths=[]
  for part in spec['parts']:
   if Path(part['name']).name!=part['name']:raise ValueError('Unsafe part name')
   path=ROOT/'data/raw'/part['name']
   if sha(path)!=part['sha256']:raise ValueError('Compressed part fingerprint differs: '+part['name'])
   paths.append(path)
  if not verify_only and target.exists():
   if sha(target)!=spec['sha256']:raise ValueError('Existing CSV differs; refusing overwrite: '+name)
   print(name+': existing CSV matches');continue
  staging=None;output=None
  if not verify_only:
   fd,staging=tempfile.mkstemp(prefix='.restore_',suffix='.csv',dir=target.parent);output=os.fdopen(fd,'wb')
  digest=hashlib.sha256();size=0
  try:
   with Parts(paths) as raw,io.BufferedReader(raw) as joined,gzip.GzipFile(fileobj=joined,mode='rb') as stream:
    for data in iter(lambda:stream.read(8*1024*1024),b''):
     digest.update(data);size+=len(data)
     if output:output.write(data)
   if digest.hexdigest()!=spec['sha256'] or size!=spec['bytes']:raise ValueError('Restored CSV differs: '+name)
   if output:output.close();output=None;os.replace(staging,target);staging=None
   print(name+': lossless round-trip verified, '+str(size)+' bytes',flush=True)
  finally:
   if output:output.close()
   if staging:Path(staging).unlink(missing_ok=True)
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--verify-only',action='store_true');restore(p.parse_args().verify_only)
