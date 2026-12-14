from speculate import *
def solve(x,context,net,mode):
    n=int(mode[-2:])
    levels=(n+1)//2
    target=np.linspace(R[-1]**(1/7),R[0]**(1/7),levels)**7
    nodes=np.abs(R[None,:]-target[:,None]).argmin(1).tolist()
    assert len(set(nodes))==levels and 2*levels-1==n
    y=x/a[nodes[0]]
    def eps(y,i):
        batch=y*a[i]
        u,c=net(torch.cat([batch,batch]).half(),i,encoder_hidden_states=context).sample.float().chunk(2)
        return u+7.5*(c-u)
    for k,i in enumerate(nodes):
        f=eps(y,i)
        if k+1==len(nodes):return y-R[i]*f,n,n,[]
        j=nodes[k+1]
        dr=R[j]-R[i]
        trial=y+dr*f
        y=y+.5*dr*(f+eps(trial,j))
