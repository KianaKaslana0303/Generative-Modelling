from pathlib import Path
import csv,json
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import t
from PIL import Image
base=Path('CGASD/expanded')
stats=base/'stats'
methods='ddim30 ddim18 dpm18 uni18 heun19 E matched fast safe'.split()
labels=['DDIM 30','DDIM 18','DPM-Solver++ 2M','UniPC 18','Heun 19','CG-ASD','等预算固定网格',r'$\gamma=0.75$',r'$\gamma=1.25$']
names=dict(zip(methods,labels))
def write(name,s):Path(name+'.tex').write_text(s,encoding='utf8')
rows=list(csv.DictReader((stats/'expanded_runs.csv').open(encoding='utf-8-sig')))
assert len(rows)==900
data={}
for m in methods:
    subset=sorted([r for r in rows if r['method']==m],key=lambda r:int(r['seed']))
    assert [int(r['seed']) for r in subset]==list(range(173100,173200))
    for i,r in enumerate(subset):
        stem=base/f'{i:02}_{m}'
        with Image.open(stem.with_suffix('.png')) as im:
            assert im.size==(512,512)
            im.verify()
        rec=json.loads(stem.with_suffix('.json').read_text())
        assert rec['seed']==173100+i and rec['prompt']==r['prompt'] and rec['calls']==int(r['calls'])
        if m in ('E','matched','fast','safe'):
            ev=rec['events']
            assert ev[0]['pos']==8 and ev[-1]['pos']==28 and len(ev)+9==rec['calls']
            assert all(a['pos']+a['stride']==b['pos'] for a,b in zip(ev,ev[1:]))
    data[m]={k:np.array([float(r[k]) for r in subset]) for k in 'seconds calls lpips ssim clip denoise_s brisque psnr'.split() if subset[0][k]}
    assert all(np.isfinite(v).all() for v in data[m].values())
assert np.array_equal(data['matched']['calls'],data['E']['calls'])
def avg(m,k='lpips'):return data[m][k].mean()
def time(m):return avg(m,'seconds')
def num(m):return avg(m,'calls')
def lp(m):return data[m]['lpips']
def ci(x):
    half=t.ppf(.975,99)*x.std(ddof=1)/10
    return f'{x.mean():.4f} [{x.mean()-half:.4f}, {x.mean()+half:.4f}]'
E=lp('E')
d=E-lp('matched')
print('wins',sum(d<0),'ties',sum(d==0),'delta',ci(d),'max',E.argmax(),'p90',np.quantile(E,.9))
for m in methods:
    print(m,round(num(m),2),round(time(m),4),round(avg(m),5),ci(E-lp(m)),ci(data['E']['clip']-data[m]['clip']))
write('mainrows','\n'.join(f"{names[m]} & {num(m):.2f} & {time(m):.3f} & {time('ddim30')/time(m):.2f} & {avg(m):.4f} & {avg(m,'ssim'):.4f} & "+(f"{avg(m,'psnr'):.2f}" if m!='ddim30' else r'$\infty$')+f" & {avg(m,'clip'):.4f}"+r'\\' for m in methods[:6]))
write('abrows','\n'.join(f"{names[m]} & {num(m):.2f} & {time(m):.3f} & {avg(m):.4f} & {np.median(lp(m)):.4f} & {np.quantile(lp(m),.9):.4f}"+r'\\' for m in ['matched','fast','E','safe']))
write('gallery','\n'.join(' & '.join(r'\photo{.191}{'+f'{i:02}_{m}'+'}' for m in ['ddim30','ddim18','dpm18','heun19','E'])+r'\\' for i in [0,1,E.argmax()]))
write('numbers',r'\newcommand{\nfe}{%.2f}\newcommand{\speed}{%.2f}\newcommand{\dist}{%.4f}'%(num('E'),time('ddim30')/time('E'),E.mean())+'\n'+r'\input{findings.tex}')
mpl.rcParams.update({'font.family':'Microsoft YaHei','font.size':9,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.unicode_minus':False})
red='#a32a42';blue='#275876'
f,(a,b)=plt.subplots(1,2,figsize=(8.2,2.95),layout='constrained',gridspec_kw={'width_ratios':[1.3,1]})
for ax in [a,b]:
    ax.grid(alpha=.18)
    ax.set_axisbelow(True)
group=['fast','E','safe']
a.plot([time(m) for m in group],[avg(m) for m in group],c=red,lw=1)
for k,m in enumerate(methods[1:]):
    col=red if m in group else blue
    a.scatter(time(m),avg(m),c=col,s=24)
    a.annotate(str(k+1),(time(m),avg(m)),xytext=((-8,-10) if m=="E" else (3,4)),textcoords='offset points',color=col,fontsize=8)
a.margins(.12,.14)
a.set(xlabel='端到端时间（秒/图）',ylabel='平均 LPIPS')
hi=max(max(E),max(lp('matched')))*1.05
b.plot([0,hi],[0,hi],ls='--',lw=1,c='gray')
b.scatter(lp('matched'),E,s=12,alpha=.65,c=np.where(d<0,red,blue),edgecolors='none')
b.set(xlim=(0,hi),ylim=(0,hi),xlabel='固定网格 LPIPS',ylabel='CG-ASD LPIPS')
f.savefig('trade.pdf',bbox_inches='tight')
Z=np.empty((10,10))
for k,e in enumerate(E):Z[k%10,(k%10+k//10)%10]=e
print('subject means',Z.mean(1),'style means',Z.mean(0))
fig,ax=plt.subplots(figsize=(7.7,3.52),layout='constrained')
ax.imshow(Z,cmap=mpl.colors.LinearSegmentedColormap.from_list('wine',['#fffaf7','#efc0b7','#9c1f39']),aspect='auto')
ax.set_xticks(range(10),'自然光 水彩 黄昏 矢量画 油画 黑白照 素描 剪纸 微缩 旅行海报'.split())
ax.set_yticks(range(10),'独木舟 雪豹 市场 机器人 列车 城堡 舞者 煎饼 图书馆 自行车'.split())
ax.tick_params(length=0)
for s in ax.spines.values():s.set_visible(False)
for (i,j),v in np.ndenumerate(Z):
    ax.text(j,i,f'{v:.3f}',ha='center',va='center',fontsize=8,color='white' if v>.68*Z.max() else '#302326')
fig.savefig('heat.pdf',bbox_inches='tight')
