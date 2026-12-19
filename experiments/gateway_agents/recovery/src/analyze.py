"""Rebuild tables from compressed sequence logs. Python and NumPy only."""
from study import (BASE,SEEDS,SCENES,ALL,PRIMARY,N,BATCHES,W,GAP,savecsv,unpack,
                   protocol,generate,seed_for)
from world import score
import math,csv,json,argparse
from pathlib import Path
import numpy as np


def critical(df,alpha):
    """Two-sided t threshold. t=sqrt(df)tan(theta) reduces the CDF to cos^(df-1)."""
    def integral(n,x):
        if n==0:return x
        if n==1:return math.sin(x)
        return (math.sin(x)*math.cos(x)**(n-1)+(n-1)*integral(n-2,x))/n
    low,high=0.,math.pi/2
    target=(1-alpha)*integral(df-1,high)
    for _ in range(70):
        x=(low+high)/2
        if integral(df-1,x)<target:low=x
        else:high=x
    return math.tan(x)*math.sqrt(df)


def ci(delta,alpha):
    m=delta.mean()
    sd=delta.std(ddof=1)
    q=critical(len(delta)-1,alpha)
    half=q*sd/math.sqrt(len(delta))
    return m,sd,m-half,m+half


def rows(path):
    with path.open(encoding='utf-8',newline='') as f:
        return list(csv.DictReader(f))


def stats(out,s,seed):
    with np.load(out/'raw'/f'{s}_{seed}.npz',allow_pickle=False) as f:
        y=unpack(f['ok']);a=unpack(f['via'])
        meta=f['meta'];updates=f['reports'];payload=f['payload']
    gap=0 if s=='single' else GAP
    summary={}
    assert y.shape==a.shape==(len(ALL),BATCHES[s]*N,W)
    for j,key in enumerate(ALL):
        d=score(y[j].T,a[j].T,gap,updates[j],updates[j],payload[j])
        if gap:
            d['on_victim_pct']=100*(a[j,:,gap-1]==meta[:,1])
        summary[key]=d
    return summary


def examples(out):
    """Use the first paired cases with a >=3-slot gap in each direction, plus first timeout."""
    chosen={}
    for seed in SEEDS:
        with np.load(out/'raw'/f'double_{seed}.npz',allow_pickle=False) as f:
            a=unpack(f['via']);y=unpack(f['ok']);meta=f['meta']
        d=stats(out,'double',seed)
        ours=d['ours']['stable']
        gap=ours-d['drama']['stable']
        tests={'earlier':gap<=-3,'later':gap>=3,'capped':ours==W-GAP}
        for label,mask in tests.items():
            if label in chosen or not mask.any():continue
            i=int(mask.argmax());b,k=divmod(i,N)
            tr=generate(seed_for(seed,b),N,'double')
            start=tr.start[k]
            event=int(start+GAP)
            assert meta[i,0]==start
            record=[]
            for t in range(GAP-3,W):
                u=int(start+t)
                base=dict(example=label,seed=seed,trial=i,batch=b,offset_in_batch=k,
                    event=event,victim='CD'[tr.victim[k]],duration=int(tr.length[k]),
                    send=u,relative=u-event,service_time=u+1,
                    C_ready_at_service=int(tr.service[u+1,k,0]),
                    D_ready_at_service=int(tr.service[u+1,k,1]))
                for key in ['ours','drama','zoo','table_rule','dqn']:
                    j=list(ALL).index(key)
                    base[key+'_via']='CD'[int(a[j,i,t])]
                    base[key+'_arrival']=u+2 if y[j,i,t] else ''
                    base[key+'_stable']=int(d[key]['stable'][i])
                record.append(base)
            chosen[label]=record
        if len(chosen)==3:break
    savecsv(out/'cases.csv',[r for case in chosen.values() for r in case])


def analyze(out):
    assert json.loads((out/'protocol.json').read_text())==protocol()
    assert abs(critical(9,.05)-2.26215716285)<1e-8
    agg=[];seeds=[];contrast=[];distribution=[];curve=[];strata=[]
    for s in SCENES:
        data=[stats(out,s,seed) for seed in SEEDS]
        bymethod={}
        for k in ALL:
            metrics=list(data[0][k])
            mat={m:np.stack([r[k][m] for r in data]) for m in metrics}
            bymethod[k]=mat
            x=mat['stable']
            row=dict(scene=s,method=k,N=x.size,
                     p95=int(np.quantile(x,.95,method='inverted_cdf')),
                     censored=int(np.count_nonzero(mat['recover_pct']==0)))
            for m,z in mat.items():
                means=z.mean(1)
                row[m]=float(means.mean())
                row[m+'_sd']=float(means.std(ddof=1))
            agg.append(row)
            for i,seed in enumerate(SEEDS):
                rec=dict(scene=s,method=k,seed=seed,n=x.shape[1],
                         p95=int(np.quantile(x[i],.95,method='inverted_cdf')))
                for m,z in mat.items():
                    rec[m]=float(z[i].mean())
                seeds.append(rec)
            cap=64 if s=='single' else 40
            for t in range(0,cap+1):
                # Capped trajectories never enter the recovered portion of the CDF.
                recovered=(x<=t)&(x<cap)
                distribution.append(dict(scene=s,method=k,t=t,
                    recover_pct=100*float(recovered.mean()),N=x.size,
                    n=int((x==t).sum()),capped=int(t==cap)))
            if s=='double':
                group=mat['on_victim_pct']>0
                for label,mm in [('hit',group),('other',~group)]:
                    strata.append(dict(method=k,prior_route=label,n=int(mm.sum()),
                        stable=float(x[mm].mean()),by6_pct=float(mat['by6_pct'][mm].mean())))
        for key in ALL:
            if key=='ours':continue
            for m,z in bymethod['ours'].items():
                q=bymethod[key][m]
                delta=z.astype(float)-q.astype(float)
                dif=delta.mean(1)
                primary=(s=='double' and key in PRIMARY and m=='stable')
                alpha=.05/len(PRIMARY) if primary else .05
                mean,sd,low,high=ci(dif,alpha)
                contrast.append(dict(scene=s,ref=key,metric=m,
                    primary=int(primary),confidence=1-alpha,
                    difference=mean,sd=sd,ci_low=low,ci_high=high,
                    reference=float(q.mean()),ours=float(z.mean()),
                    percent_reduction=-100*mean/q.mean() if q.mean() else '',
                    seed_lower=int((dif<0).sum()),seed_equal=int((dif==0).sum()),
                    pair_lower=int((delta<0).sum()),pair_equal=int((delta==0).sum()),
                    pair_higher=int((delta>0).sum())))
    for seed in SEEDS:
        curve+=rows(out/'curves'/f'{seed}.csv')
    for name,content in [('summary',agg),('by_seed',seeds),('paired',contrast),
                         ('distribution',distribution),('training',curve),('exposure',strata)]:
        savecsv(out/f'{name}.csv',content)
    examples(out)
    for p in contrast:
        if p['scene']=='double' and p['metric']=='stable':
            print('%11s T3=%.4f   difference=%+.4f [%+.4f,%+.4f]  lower=%d/10'%(
                p['ref'],p['reference'],p['difference'],p['ci_low'],p['ci_high'],p['seed_lower']))
    print('Ours T3 =',next(r['stable'] for r in agg if r['method']=='ours' and r['scene']=='double'))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=BASE/'results')
    analyze(parser.parse_args().out)
