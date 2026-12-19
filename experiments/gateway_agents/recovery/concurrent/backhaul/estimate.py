"""Summarize fixed-capacity and proportional expansion on matched channel draws."""
from study_fixed import (HERE,PARENT,SEEDS,MAIN,SECOND,SIZES,GROUPS,W,LONG,N,GAP,read,save,file,
    dimensions,test_seed,scenario,physical_routes,unpack,protocol,Path,np,json,argparse)
from summarize import interval

MEASURES=('stable','loss_pct','drop_pct','deny_pct','last','capped_pct','first','conditional_delay',
          'wait_pct','late_pct','excess_pct','by8_pct','attempts','grants','waiting')
def values(d,a,h):
    """Delivered streams and requests. h[u] maps to service in slot u+1."""
    w=d.shape[-1]
    cap=w-GAP
    sl=slice(GAP,w-2)
    wait=d[...,sl]
    elapsed=wait+np.arange(cap-2)
    ok=(wait>0)&(elapsed<cap)
    when=np.where(ok,elapsed,cap)
    third=np.maximum.reduce([when[...,j:j+cap-4] for j in range(3)]).min(2)
    status=h[:,sl].mean((0,1))
    if status[0]<=0:raise ValueError('no requests')
    s=a.shape[1]
    selected=np.sort(a[...,sl],axis=1)
    extra=(selected[:,1:,:]==selected[:,:-1,:]).sum(1).mean()/s
    return dict(stable=float(third.mean(1).mean()),
        loss_pct=100*(~ok).mean(),drop_pct=100*(wait==0).mean(),
        deny_pct=100*(1-status[1]/status[0]),last=third.max(1).mean(),
        capped_pct=100*(third==cap).mean(),first=when.min(2).mean(),
        conditional_delay=wait[ok].mean(),wait_pct=100*((wait==3)&ok).mean(),
        late_pct=100*((wait!=0)&~ok).mean(),excess_pct=100*extra,
        by8_pct=100*(third.max(1)<=8).mean(),attempts=status[0],
        grants=status[1],waiting=status[2]),third


def describe(root,groups=None):
    assert protocol()==json.loads((root/'protocol.json').read_text())
    if groups is None:groups=tuple(GROUPS)
    seed_rows=[];averages=[];pairs=[];contrasts=[];matched=[];series=[];sweep=[]
    results={};halves={}
    for case in groups:
        limit,batches,methods,w,shock,sizes=GROUPS[case]
        for g in sizes:
            _,s,r,f=dimensions(SIZES[g])
            common=dict(case=case,gateways=g,sources=s,relays=r,failed=f if shock else 0,
                        window=w-GAP,trials_per_seed=batches*N)
            durations={k:[] for k in methods}
            for i in SEEDS:
                with np.load(file(root,case,g,i),allow_pickle=False) as z:
                    encoded=z['packets'];busy=z['activity']
                assert encoded.shape==(len(methods),batches*N,s,w//2)
                links=np.concatenate([scenario(test_seed(i,b),N,SIZES[g])[0].links for b in range(batches)])
                for z,k in enumerate(methods):
                    a,d=unpack(encoded[z])
                    physical=np.take_along_axis(links,a,axis=2)
                    metrics,t=values(d,physical,busy[z])
                    durations[k].append(t)
                    seed_rows.append(dict(**common,seed=i,method=k,**metrics))
                    for key,x in metrics.items():
                        results.setdefault((case,g,k,key),[]).append(x)
                    if case=='shared32' and k in SECOND:
                        sl=slice(0,2*N)
                        half,_=values(d[sl],physical[sl],busy[z,sl])
                        for key,x in half.items():halves.setdefault((g,k,key),[]).append(x)
            for k in methods:
                t=np.concatenate(durations[k])
                detail={}
                for key in MEASURES:
                    vec=np.array(results[case,g,k,key])
                    results[case,g,k,key]=vec
                    m,l,u=interval(vec)
                    detail.update({key:m,key+'_sd':vec.std(ddof=1),key+'_low':l,key+'_high':u})
                    if k!='ours':
                        dv,nl,nu=interval(results[case,g,'ours',key]-vec)
                        pairs.append(dict(case=case,gateways=g,ref=k,metric=key,difference=dv,
                            low=nl,high=nu,reduction_pct=-100*dv/m if m else '',
                            seeds_lower=int(np.count_nonzero(results[case,g,'ours',key]<vec))))
                p95=int(np.quantile(t,.95,method='inverted_cdf'))
                averages.append(dict(**common,method=k,seed_count=len(SEEDS),p95=p95,
                    source_records=t.size,censored=(t==w-GAP).sum(),**detail))
                for q in range(4,w-GAP):
                    series.append(dict(case=case,gateways=g,method=k,slots=q,
                        recovered_pct=100*(t<=q).mean(),all_pct=100*(t.max(1)<=q).mean()))
            print(case,g,' '.join(f"{m}={results[case,g,m,'stable'].mean():.4f}/"
                          f"{results[case,g,m,'loss_pct'].mean():.2f}%" for m in methods),flush=True)
        for lo,hi in [(36,64),(11,100),(36,100),(11,25),(25,36),(64,88),(88,100)]:
            if lo not in sizes or hi not in sizes:continue
            for key in ('stable','loss_pct','deny_pct','capped_pct','last','drop_pct'):
                own=results[case,hi,'ours',key]-results[case,lo,'ours',key]
                for k in methods:
                    v=results[case,hi,k,key]-results[case,lo,k,key]
                    d,l,u=interval(v)
                    m,x,y=interval(own-v)
                    contrasts.append(dict(case=case,small=lo,large=hi,method=k,metric=key,
                        delta=d,low=l,high=u,positive_seeds=(v>0).sum(),
                        ours_increment_minus_method=m,diff_low=x,diff_high=y))
    for case in ('dedicated','shared16','shared64','pooled32','no_second'):
        if case not in groups or 'shared32' not in groups:continue
        for g in GROUPS[case][-1]:
            for k in GROUPS[case][2]:
                for key in ('stable','loss_pct','deny_pct','capped_pct','last','drop_pct'):
                    ref=results[case,g,k,key]
                    raw=results['shared32',g,k,key] if case=='dedicated' else np.array(halves[g,k,key])
                    d,l,u=interval(raw-ref)
                    matched.append(dict(gateways=g,method=k,metric=key,alternative=case,
                        trials_per_seed=N*GROUPS[case][1],shared32=raw.mean(),other=ref.mean(),
                        difference=d,low=l,high=u))
    if {'shared32','dedicated','shared16','shared64','pooled32'}.issubset(groups):
        for g in SIZES:
            for k in SECOND:
                for key in ('stable','loss_pct','deny_pct','capped_pct'):
                    sweep.append(dict(gateways=g,method=k,metric=key,trials_per_seed=2*N,
                        **{case:(np.mean(halves[g,k,key]) if case=='shared32' else
                         results[case,g,k,key].mean()) for case in ('shared16','shared32','shared64','pooled32')}))
    for name,rows in [('summary',averages),('by_seed',seed_rows),('paired',pairs),
                      ('growth',contrasts),('comparisons',matched),('distribution',series),
                      ('capacity_sweep',sweep)]:
        if rows:save(root/(name+'.csv'),rows)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',type=Path,default=HERE/'results')
    describe(ap.parse_args().out)
