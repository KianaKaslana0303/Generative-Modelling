from pathlib import Path
import sys
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent))
import speculate as base
from speculate import *
from guided import guided
import os
from cases import cases as tasks
seed0=173100
OUT=root/'expanded'
OUT.mkdir(exist_ok=True)
folder=OUT
folder.mkdir(exist_ok=True)
from diffusers import UniPCMultistepScheduler
import heun
def solve(x,context,net,mode):
    if mode=='heun19':return heun.solve(x,context,net,mode)
    if mode=='uni18':
        sched=UniPCMultistepScheduler.from_config(cfg,solver_order=2,prediction_type='epsilon',timestep_spacing='linspace',predict_x0=True,solver_type='bh2')
        sched.set_timesteps(18,device=x.device)
        for t in sched.timesteps:
            u,c=net(torch.cat([x,x]).half(),t,encoder_hidden_states=context).sample.float().chunk(2)
            x=sched.step(u+7.5*(c-u),t,x).prev_sample
        return x,18,18,[]

    if mode.startswith(('ddim','dpm')):return base.solve(x,context,net,mode)
    if mode not in ('E','fast','safe') and not mode.startswith('fixed'):raise ValueError(mode)
    return guided(x,context,net,mode)
@torch.inference_mode()
def experiment():
    torch.set_num_threads(4)
    opts=dict(variant='fp16',torch_dtype=torch.float16,local_files_only=True,use_safetensors=True,low_cpu_mem_usage=False)
    tok=CLIPTokenizer.from_pretrained(sd/'tokenizer',local_files_only=True)
    enc=CLIPTextModel.from_pretrained(sd/'text_encoder',variant='fp16',torch_dtype=torch.float16,local_files_only=True).eval().cuda()
    def embed(prompt):
        ids=tok(['',prompt],padding='max_length',max_length=77,truncation=True,return_tensors='pt').input_ids.cuda()
        return enc(ids)[0]
    net=UNet2DConditionModel.from_pretrained(sd/'unet',**opts).cuda().eval()
    vae=AutoencoderKL.from_pretrained(sd/'vae',**opts).cuda().eval()
    def init(seed):return torch.randn((1,4,64,64),generator=torch.Generator('cuda').manual_seed(seed),device='cuda')
    def decode(v):return vae.decode((v/vae.config.scaling_factor).half()).sample.float()
    q=embed(pilot_prompt)
    x=init(30420)
    for m in ['ddim18','ddim18']:
        z,_,_,ev=solve(x,q,net,m)
        decode(z)
        print(m,[(v['pos'],round(v['err'],4)) for v in ev],flush=True)
    if '--pilot' in sys.argv:return
    methods=sys.argv[2:]
    for k,prompt in enumerate(tasks[:int(sys.argv[1])]):
        budget=json.loads((root/'budgets.json').read_text())[k]
        for mode in methods[k%len(methods):]+methods[:k%len(methods)]:
            stem=folder/f'{k:02}_{mode}'
            if stem.with_suffix('.json').exists() and stem.with_suffix('.png').exists():continue
            solver='fixed'+str(budget) if mode=='matched' else mode
            seed=seed0+k
            x=init(seed)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t=time.perf_counter()
            context=embed(prompt)
            torch.cuda.synchronize()
            t1=time.perf_counter()
            z,c,w,e=solve(x,context,net,solver)
            if mode=='matched':assert c==budget
            torch.cuda.synchronize()
            t2=time.perf_counter()
            img=decode(z)
            torch.cuda.synchronize()
            dt=time.perf_counter()-t
            peak=torch.cuda.max_memory_allocated()/2**20
            assert torch.isfinite(img).all()
            pixels=((img+1)*127.5).clamp(0,255).round().byte().permute(0,2,3,1).cpu().numpy()[0]
            Image.fromarray(pixels).save(stem.with_suffix('.png'))
            stem.with_suffix('.json').write_text(json.dumps(dict(method=mode,seed=seed,prompt=prompt,
               seconds=dt,denoise_s=t2-t1,peak_MiB=peak,calls=c,work=w,events=e),indent=2))
            print(k,mode,round(dt,3),c,w,0,len(e),flush=True)
if __name__=='__main__':experiment()
