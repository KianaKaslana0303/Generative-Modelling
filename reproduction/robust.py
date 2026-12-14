"""Sensitivity of paired LPIPS to removing one subject or style."""
import csv,statistics
from pathlib import Path
from CGASD.cases import cases,subjects,styles
out=Path('CGASD/expanded/stats')
with (out/'expanded_runs.csv').open(encoding='utf-8-sig') as f:
    data={(int(r['seed']),r['method']):r for r in csv.DictReader(f)}
assert len(data)==900
d=[]
for i,prompt in enumerate(cases):
    a,b=(data[173100+i,m] for m in ['E','matched'])
    assert a['prompt']==b['prompt']==prompt and a['calls']==b['calls']
    d.append(float(a['lpips'])-float(b['lpips']))
print('mean, wins',statistics.mean(d),sum(x<0 for x in d))
with (out/'sensitivity.csv').open('w',encoding='utf-8-sig',newline='') as f:
    writer=csv.writer(f)
    writer.writerow(['group','excluded','kept','mean_paired_lpips_difference'])
    for kind,levels,idx in [('subject',subjects,lambda i:i%10),('style',styles,lambda i:(i%10+i//10)%10)]:
        means=[]
        for j,name in enumerate(levels):
            vals=[v for i,v in enumerate(d) if idx(i)!=j]
            assert len(vals)==90
            means.append(statistics.mean(vals))
            writer.writerow([kind,name,len(vals),means[-1]])
        print(kind,min(means),max(means))
