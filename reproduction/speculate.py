"""Approximate self-speculative DDIM. No training, no stochastic exactness claim."""
from text2image import *
import os
T=grid('uniform',30)
R=s/a
def advance(x,i,j,eps):
    if j<0:return (x-s[i]*eps)/a[i]
    return (a[j]/a[i])*x+(s[j]-a[j]*R[i])*eps

def solve(x,context,net,mode):
    events=[]
    if mode.startswith(('ddim','dpm')):
        n=int(mode[-2:])
        return run(x,context,net,grid('uniform',n),mode.startswith('dpm'))[0],n,n,events
    raise ValueError(mode)
