"""Download the exact model snapshots used by the experiments. No remote code."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import os,sys,hashlib,urllib.request,time
DATA=Path(os.environ.get("INPUT_DIR",Path(__file__).resolve().parent/"data"))
SD='stable-diffusion-v1-5/stable-diffusion-v1-5/resolve/451f4fe16113bff5a5d2269ed5ad43b0592e9a14/'
CLIP='openai/clip-vit-base-patch32/resolve/3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268/'
sd_files=['unet/diffusion_pytorch_model.fp16.safetensors','text_encoder/model.fp16.safetensors',
 'vae/diffusion_pytorch_model.fp16.safetensors','scheduler/scheduler_config.json',
 'tokenizer/vocab.json','tokenizer/merges.txt','tokenizer/tokenizer_config.json','tokenizer/special_tokens_map.json',
 'text_encoder/config.json','unet/config.json','vae/config.json']
clip_files=['pytorch_model.bin','config.json','vocab.json','merges.txt','preprocessor_config.json',
            'special_tokens_map.json','tokenizer_config.json']
def fileset():
    return [('sd/'+f,SD+f) for f in sd_files]+[('clip/'+f,CLIP+f) for f in clip_files]
def fetch(job):
    dest,url=job
    target=DATA/dest
    target.parent.mkdir(exist_ok=True,parents=True)
    tmp=target.with_suffix(target.suffix+'.part')
    if not target.exists():
        for attempt in range(4):
            try:
                with urllib.request.urlopen('https://huggingface.co/'+url+'?download=true',timeout=90) as q,tmp.open('wb') as out:
                    total=int(q.headers.get('Content-Length',0))
                    while True:
                        buf=q.read(2**20)
                        if not buf:break
                        out.write(buf)
                if total and total!=tmp.stat().st_size:raise ValueError('Incomplete download')
                tmp.replace(target)
                break
            except Exception as err:
                print(dest,str(err)[:100],flush=True)
                if attempt==3:raise
                time.sleep(3)
    with target.open('rb') as fp:checksum=hashlib.file_digest(fp,'sha256').hexdigest()
    if dest in expected and checksum!=expected[dest]:raise ValueError(f"Checksum mismatch {dest}")
    print(checksum,dest,flush=True)
if __name__=='__main__':
    manifest=Path(__file__).with_name('sha256.txt')
    expected={l.split()[1]:l.split()[0] for l in manifest.read_text(encoding='utf-8-sig').splitlines() if l.strip()} if manifest.is_file() else {}
    with ThreadPoolExecutor(4) as pool:list(pool.map(fetch,fileset()))
