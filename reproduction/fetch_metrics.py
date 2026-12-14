from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import requests,time,hashlib
repos={'dino':('facebook/dinov2-small','ed25f3a31f01632728cabb09d1542f84ab7b0056',['config.json','preprocessor_config.json','model.safetensors']),
'pick':('yuvalkirstain/PickScore_v1','a4e4367c6dfa7288a00c550414478f865b875800',['config.json','model.safetensors']),
'processor':('laion/CLIP-ViT-H-14-laion2B-s32B-b79K','1c2b8495b28150b8a4922ee1c8edee224c284c0c',['preprocessor_config.json','vocab.json','merges.txt','tokenizer_config.json','special_tokens_map.json','tokenizer.json'])}
def get(job):
 name,f=job
 repo,rev,_=repos[name]
 dest=Path('models')/name/f
 dest.parent.mkdir(exist_ok=True,parents=True)
 if dest.exists():return
 tmp=dest.with_suffix('.part')
 for i in range(4):
  try:
   with requests.get('https://huggingface.co/'+repo+'/resolve/'+rev+'/'+f+'?download=true',stream=True,timeout=90) as r:
    r.raise_for_status()
    with tmp.open('wb') as w:
     for b in r.iter_content(1024**2):w.write(b)
    assert int(r.headers.get('Content-Length',tmp.stat().st_size))==tmp.stat().st_size
   tmp.replace(dest)
   print(dest,dest.stat().st_size,flush=True)
   return
  except Exception as e:
   print(name,f,str(e)[:100],flush=True)
   if i==3:raise
   time.sleep(3)
with ThreadPoolExecutor(5) as pool:list(pool.map(get,[(n,f) for n,(_,_,fs) in repos.items() for f in fs]))
for n in ('dino','pick'):
 with open('models/'+n+'/model.safetensors','rb') as fp:print(n,hashlib.file_digest(fp,'sha256').hexdigest())
expected={'dino':'ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1','pick':'ef31ef6fc5ff4d9bb90dd232df4e145887ba62c5a03aa2841415f8c25f18d52e'}
for n,digest in expected.items():
 with open('models/'+n+'/model.safetensors','rb') as fp:
  if hashlib.file_digest(fp,'sha256').hexdigest()!=digest:raise ValueError('SHA256 mismatch: '+n)
