from speculate import *
def rms(x):return x.square().mean().sqrt()
def guided(x,context,net,mode):
    if mode.startswith("fixed"):
        intervals=int(mode[5:])-10
        assert 5<=intervals<=20
        nodes=np.rint(np.linspace(8,28,intervals+1)).astype(int)
        schedule=dict(zip(nodes[:-1],map(int,np.diff(nodes))))
    calls=pos=0
    events=[]
    prev_clean=None
    while pos<30:
        i=T[pos]
        u,c=net(torch.cat([x,x]).half(),i,encoder_hidden_states=context).sample.float().chunk(2)
        f=u+7.5*(c-u)
        calls+=1
        stride=1
        g=f
        clean=x/a[i]-R[i]*f
        if 8<=pos<=28:
            gap=pos-old
            slope=(f-prev)/gap
            ne,ce=torch.stack([rms(f-draft)/(rms(f)+1e-7),rms(clean-prev_clean)/(rms(prev_clean)+1e-7)]).tolist()
            if gap>1:
                x=x+(a[i]*(R[i]-R[T[old+1]])*.16)*(f-draft)
            risk=0.
            if pos<28:
                if mode.startswith("fixed"):
                    stride=schedule[pos]
                else:
                    stride,risk=control(mode,pos,ne,ce,gap)
                    stride=min(stride,28-pos)
                g=f+.18*(stride-1)*slope
                draft=f+.36*stride*slope if stride>1 else f
            events.append(dict(pos=pos,noise=ne,clean=ce,gap=gap,stride=stride,risk=float(risk)))
        else:
            draft=f
        x=advance(x,i,T[pos+stride] if pos+stride<30 else -1,g)
        prev=f
        prev_clean=clean
        old=pos
        pos+=stride
    return x,calls,calls,events

def control(mode,pos,ne,ce,gap):
    weight=a[T[pos]]**2
    risk=((1-weight)*ne/.082+weight*ce/.10)/np.sqrt(gap)
    risk*=dict(fast=.75,safe=1.25).get(mode,1.)
    h=4 if risk<.65 else 3 if risk<1.13 else 2 if risk<2.2 else 1
    if pos<12:h=min(h,2)
    if pos<15:h=min(h,3)
    return h,risk
