"""Re-score all paired PNGs locally. Run after CGASD/score.py."""
import csv,sys,json,torch
from pathlib import Path
from PIL import Image
from transformers import AutoImageProcessor,AutoModel,CLIPImageProcessor,CLIPTokenizerFast,CLIPModel
from torch.nn.functional import normalize
import numpy as np
from scipy.stats import t
torch.set_num_threads(4)
root=Path('CGASD/expanded')
out=root/'stats'
def read(name):
    with (out/(name+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def save(name,rows):
    with (out/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
rows=read('runs' if (out/'runs.csv').exists() else 'expanded_runs')
names=[r['method'] for r in read('summary' if (out/'summary.csv').exists() else 'expanded_summary')]
assert names[0]=='ddim30' and len(names)==9 and len(rows)==900
@torch.inference_mode()
def infer(mode):
    if mode=='dino':
        model=AutoModel.from_pretrained('models/dino',local_files_only=True).eval().cuda()
        proc=AutoImageProcessor.from_pretrained('models/dino',local_files_only=True,use_fast=False)
    else:
        model=CLIPModel.from_pretrained('models/pick',local_files_only=True).eval().cuda()
        proc=CLIPImageProcessor.from_pretrained('models/processor',local_files_only=True)
        tokenizer=CLIPTokenizerFast.from_pretrained('models/processor',local_files_only=True)
        print('scale',model.logit_scale.exp().item())
    results=[]
    for i in range(100):
        group=rows[9*i:9*i+9]
        assert [r['method'] for r in group]==names and len(set(r['prompt'] for r in group))==1
        imgs=[]
        for r in group:
            stem=root/('%02d_%s'%(i,r['method']))
            info=json.loads(stem.with_suffix('.json').read_text())
            assert int(r['seed'])==173100+i==info['seed'] and info['prompt']==r['prompt'] and info['method']==r['method']
            assert float(r['peak_MiB'])==info['peak_MiB']
            with Image.open(stem.with_suffix('.png')) as im:imgs.append(im.convert('RGB'))
        x=proc(images=imgs,return_tensors='pt').pixel_values.cuda()
        if mode=='dino':
            feats=normalize(model(pixel_values=x).last_hidden_state[:,0],dim=-1)
            scores=(feats@feats[0]).clamp(-1,1)
            assert abs(scores[0].item()-1)<1e-5
            scores[0]=1
        else:
            txt=tokenizer([group[0]['prompt']],padding=True,truncation=True,max_length=77,return_tensors='pt').to('cuda')
            scores=model(pixel_values=x,**txt).logits_per_image[:,0]
        assert torch.isfinite(scores).all()
        for r,s in zip(group,scores.tolist()):
            results.append(dict(seed=r['seed'],method=r['method'],**{mode:s}))
        if (i+1)%10==0:print(mode,i+1,flush=True)
    save(mode,results)
def summary():
    for mode in ['dino','pick']:
        vals=read(mode)
        assert len(vals)==900
        for r,v in zip(rows,vals):
            assert (r['seed'],r['method'])==(v['seed'],v['method'])
            r[mode]=float(v[mode])
    save('expanded_runs',[{k:v for k,v in r.items() if k not in ('accepted','trials')} for r in rows])
    def arr(m,k):return np.array([float(r[k]) for r in rows if r['method']==m])
    sm=[];pairs=[]
    for m,r in zip(names,read('summary' if (out/'summary.csv').exists() else 'expanded_summary')):
        a={k:v for k,v in r.items() if k not in ('rate','accepted','trials')}
        for k in ['pick','dino']:a[k]=arr(m,k).mean()
        assert float(a['max_MiB'])==arr(m,'peak_MiB').max()
        sm.append(a)
        print(m,*[round(float(a[k]),6) for k in ('pick','dino','brisque','max_MiB')])
        for n in names:
            for k in ['pick','dino','brisque','peak_MiB']:
                x=arr(m,k)-arr(n,k)
                e=t.ppf(.975,99)*x.std(ddof=1)/10
                pairs.append(dict(a=m,b=n,metric=k,delta=x.mean(),lo=x.mean()-e,hi=x.mean()+e,positive=int(sum(x>0)),negative=int(sum(x<0))))
    save('expanded_summary',sm);save('metric_pairs',pairs)
    labels=['DDIM 30','DDIM 18','DPM-Solver++ 2M','UniPC 18','Heun 19','CG-ASD','固定网格',r'$\gamma=0.75$',r'$\gamma=1.25$']
    with open('quality.tex','w',encoding='utf8') as f:
        for j,(name,a) in enumerate(zip(labels,sm)):
            if j==6:print(r'\midrule',file=f)
            print(name+' & %.3f & %.2f & %.4f & %.1f'%(a['pick'],float(a['brisque']),a['dino'],float(a['max_MiB']))+r'\\',file=f)
if __name__=='__main__':
    for cmd in sys.argv[1:] or ['dino','pick','summary']:
        if cmd=='summary':summary()
        else:infer(cmd)
