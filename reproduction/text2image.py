"""SD 1.5 schedule and deterministic single- and multi-step solvers."""
import os,sys,json,time,csv
from pathlib import Path
import torch
import numpy as np
DATA=Path(os.environ.get("INPUT_DIR",Path(__file__).resolve().parent/"data"))
def grid(kind,n):
    assert kind=="uniform"
    return np.rint(np.linspace(999,0,n+1)).astype(int)[:-1].tolist()
from diffusers import AutoencoderKL, UNet2DConditionModel
from transformers import CLIPTextModel,CLIPTokenizer,CLIPModel,CLIPImageProcessor
from PIL import Image
pilot_prompt="a stone bridge over a stream in a lush garden, landscape photography"
sd=DATA/'sd'
cfg=json.loads((sd/'scheduler/scheduler_config.json').read_text())
a=np.sqrt(np.cumprod(1-np.linspace(np.sqrt(cfg['beta_start']),np.sqrt(cfg['beta_end']),1000)**2))
s=np.sqrt(1-a*a)
l=np.log(a/s)

def run(x,context,net,nodes,past=True,pilot=False):
    prev=None
    errs=[]
    for k,i in enumerate(nodes):
        u,c=net(torch.cat([x,x]).half(),i,encoder_hidden_states=context).sample.float().chunk(2)
        d=(x-s[i]*(u+7.5*(c-u)))/a[i]  # no clipping in latent space
        if k+1==len(nodes):return d,errs
        j=nodes[k+1]
        e=d
        if prev is not None and past:
            e=d+0.5*(l[j]-l[i])/(l[i]-l[nodes[k-1]])*(d-prev)
        w=-a[j]*np.expm1(l[i]-l[j])
        if pilot:errs.append((w*(e-d)).square().mean().sqrt())
        x=(s[j]/s[i])*x+w*e
        prev=d
