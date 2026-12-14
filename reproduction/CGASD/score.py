from pathlib import Path
import sys
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent))
"""Paired evaluation and uncertainty, computed only after timing."""
from text2image import *
from cases import cases as tasks
seed0=173100
OUT=root/'expanded'
OUT.mkdir(exist_ok=True)
folder=OUT
import lpips,piq
from scipy.stats import t
from PIL import ImageDraw
names=sys.argv[2:]
def save(file,rows):
    with (OUT/file).open('w',encoding='utf-8-sig',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=rows[0].keys())
        w.writeheader();w.writerows(rows)
def ci(d):
    m=d.mean();err=t.ppf(.975,len(d)-1)*d.std(ddof=1)/np.sqrt(len(d))
    return [float(m),float(m-err),float(m+err)]
@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    if (DATA/'hub').exists():torch.hub.set_dir(str(DATA/'hub'))
    percept=lpips.LPIPS(net='squeeze',verbose=False).cuda().eval()
    m=DATA/'clip'
    tok=CLIPTokenizer.from_pretrained(m,local_files_only=True)
    proc=CLIPImageProcessor.from_pretrained(m,local_files_only=True)
    model=CLIPModel.from_pretrained(m,local_files_only=True,weights_only=True).eval().cuda()
    rows=[]
    for i,prompt in enumerate(tasks[:int(sys.argv[1])]):
        paths=[folder/f'{i:02}_{name}.png' for name in names]
        imgs=[Image.open(f).convert('RGB') for f in paths]
        pix=torch.tensor(np.stack([np.asarray(img) for img in imgs]),device='cuda').permute(0,3,1,2).float()/127.5-1
        raw=(pix+1)/2
        ref=raw[:1].expand_as(raw)
        br=piq.brisque(raw,reduction='none').tolist()
        ss=piq.ssim(raw,ref,reduction='none').tolist()
        mse=(raw-ref).square().mean((1,2,3)).tolist()
        dist=percept(pix[:1].expand_as(pix),pix).flatten().tolist()
        v=proc(images=imgs,return_tensors='pt').pixel_values.cuda()
        ids=tok([prompt],return_tensors='pt').input_ids.cuda()
        y=model(input_ids=ids,pixel_values=v)
        sim=(y.image_embeds*y.text_embeds).sum(-1).tolist()
        for j,path in enumerate(paths):
            rec=json.loads(path.with_suffix('.json').read_text())
            rec.pop('events')
            assert rec['prompt']==prompt and rec['method']==names[j] and rec['seed']==seed0+i
            rows.append(dict(**rec,clip=sim[j],lpips=dist[j],ssim=ss[j],brisque=br[j],psnr=-10*np.log10(mse[j]) if mse[j]>0 else None))
    global OUT
    OUT=folder/'stats'
    OUT.mkdir(exist_ok=True)
    save('runs.csv',rows)
    means=[];mat={}
    for name in names:
        rs=[r for r in rows if r['method']==name]
        d={k:np.array([r[k] for r in rs]) for k in rs[0] if k not in ('prompt','method','seed') and rs[0][k] is not None}
        mat[name]=d
        means.append(dict(method=name,psnr=float(d['psnr'].mean()) if 'psnr' in d else None,**{k:float(v.mean()) for k,v in d.items() if k!='psnr'},max_MiB=float(d['peak_MiB'].max()),
            speed=float(mat['ddim30']['seconds'].mean()/d['seconds'].mean())))
    save('summary.csv',means)
    pairs=[]
    for a1 in names:
        for b1 in names:
            for field in ['clip','lpips','seconds','ssim','brisque']:
                mean,lo,hi=ci(mat[a1][field]-mat[b1][field])
                pairs.append(dict(a=a1,b=b1,metric=field,delta=mean,lo=lo,hi=hi))
    save('pairs.csv',pairs)
    for row in means:print(row['method'],*[round(row[k],4) for k in ('seconds','speed','clip','lpips')])
if __name__=='__main__':main()
