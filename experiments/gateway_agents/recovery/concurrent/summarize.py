"""Derive all primary/secondary estimates directly from compressed packet logs."""
from pathlib import Path
import argparse,json,itertools
import numpy as np
from run_study import (BASE,SEEDS,DECISION,N,ORDER,BATCHES,W,GAP,CAP,names,
                    dimensions,read,save,test_seed,protocol,generate,metrics)

# Two-sided Student t quantiles for pre-registered 10-seed analysis, df=9.
def interval(delta,primary=False):
    assert len(delta)==10
    t=2.685010846816449 if primary else 2.2621571627982
    avg=np.mean(delta)
    half=t*np.std(delta,ddof=1)/np.sqrt(10)
    return avg,avg-half,avg+half


def summarize(root,scenes=ORDER):
    assert protocol(root)==json.loads((root/'protocol.json').read_text())
    seed_rows=[];averages=[];paired=[];dist=[];source_compare=[];cases=[]
    for scene in scenes:
        n,s,r,k=dimensions(scene)
        common=dict(scene=scene,gateways=n,active=s,relays=r,failed=k)
        approaches=names(scene)
        times={m:[] for m in approaches}
        records={m:[] for m in approaches}
        for i in SEEDS:
            with np.load(root/'raw'/f'{scene}_{i}.npz',allow_pickle=False) as f:
                raw=f['packed'];meta=f['meta'];sent=f['reports']
            trials=N*BATCHES[scene]
            assert raw.shape==(len(approaches),trials,s,W)
            for j,m in enumerate(approaches):
                a,d=raw[j]&63,raw[j]>>6
                v,t=metrics(a,d)
                v['reports']=sent[j]
                v['reports_per_slot']=sent[j]/W
                v['old_path_hit_pct']=100*(a[:,:,GAP-1,None]==meta[:,None,2:]).any(2).mean(1)
                # Contending attempts in the first eight slots after the failure.
                first8=np.sort(a[:,:,GAP:GAP+8],axis=1)
                v['excess8_pct']=100*(first8[:,1:,:]==first8[:,:-1,:]).sum(1).mean(1)/s
                rec={key:float(np.mean(x)) for key,x in v.items()}
                seed_rows.append(dict(**common,seed=i,method=m,trials=trials,**rec))
                records[m].append(rec)
                times[m].append(t)
            if scene=='main' and i==SEEDS[0]:
                chosen=times['ours'][-1]-times['drama'][-1]
                for label,match in [('earlier',chosen<=-3),('later',chosen>=3),('equal',chosen==0)]:
                    b,y=np.argwhere(match)[0]
                    for m in ('ours','drama','drama_plus','dqn'):
                        z=approaches.index(m)
                        for u in range(GAP-1,GAP+12):
                            x=raw[z,b,:,u]&63
                            d=int(raw[z,b,y,u]>>6)
                            cases.append(dict(case=label,seed=i,trial=b,source=y,method=m,
                                stable=times[m][-1][b,y],slot=u,relay=int(x[y]),
                                sources_same_relay=int((x==x[y]).sum()),delay=d,
                                arrival=u+d if d else '',failed='|'.join(map(str,meta[b,2:])),
                                length=meta[b,1]))
        time={m:np.concatenate(t) for m,t in times.items()}
        scores={m:{k:np.array([d[k] for d in seq]) for k in seq[0]} for m,seq in records.items()}
        for m in approaches:
            vals=scores[m]
            result={k:float(x.mean()) for k,x in vals.items()}
            sd={k+'_sd':float(x.std(ddof=1)) for k,x in vals.items()}
            arr=time[m]
            p95=int(np.quantile(arr,.95,method='inverted_cdf'))
            averages.append(dict(**common,method=m,per_seed=trials,seed_count=len(SEEDS),
                source_trials=arr.size,p95=p95,capped=int((arr==CAP).sum()),**result,**sd))
            for t in range(4,CAP):
                dist.append(dict(scene=scene,method=m,t=t,source_pct=100*(arr<=t).mean(),
                                 all_pct=100*(arr.max(1)<=t).mean()))
            if m=='ours':continue
            delta=time['ours']-arr
            source_compare.append(dict(scene=scene,ref=m,source_trials=arr.size,
                earlier=(delta<0).sum(),equal=(delta==0).sum(),later=(delta>0).sum(),
                earlier_pct=100*(delta<0).mean(),equal_pct=100*(delta==0).mean(),
                later_pct=100*(delta>0).mean(),wins_trial_pct=100*(delta.mean(1)<0).mean()))
            for key,x in vals.items():
                main=scene=='main' and m in DECISION and key=='stable'
                q=scores['ours'][key]-x
                diff,low,high=interval(q,main)
                paired.append(dict(scene=scene,ref=m,metric=key,ours=scores['ours'][key].mean(),
                    reference=x.mean(),difference=diff,ci_low=low,ci_high=high,
                    confidence=.975 if main else .95,primary=int(main),
                    reduction_pct=-100*diff/x.mean() if x.mean()>0 else '',
                    seeds_lower=int((q<0).sum())))
        print(scene,' '.join(f'{m} {time[m].mean():.4f}' for m in
                             ('ours','dqn','drama','zoo','drama_plus','load_plus')),flush=True)
    for label,table in [('summary',averages),('by_seed',seed_rows),('paired',paired),
                        ('distribution',dist),('paired_sources',source_compare),('cases',cases)]:
        save(root/(label+'.csv'),table)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',type=Path,default=BASE/'results')
    args=ap.parse_args();summarize(args.out)
