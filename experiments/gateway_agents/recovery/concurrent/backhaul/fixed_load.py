"""Traffic-matched control. Only the 14 active sources change the live roster.

On full-load trials score the same 14 IDs, keeping their original observations
and the actual actions of the other active sources. Reconstruct every served
and dropped packet in the new trials separately by sorting physical arrivals.
"""
from study_fixed import (HERE,PARENT,N,SEEDS,GROUPS,SIZES,ALL,LEARN,W,GAP,Path,
       scenario,simulate_shared,pack,read,save,sha,file,test_seed,protocol,
       np,json,argparse,ProcessPoolExecutor,load)
from dataclasses import replace
from validate_fixed import replay_access,scores
from summarize import interval

ACTIVE=14
CASES=('shared32','dedicated')
METHODS=('ours','drama','load_plus')
NETWORKS=(36,64,88,100)
KEYS=('stable','loss_pct')

def subset(t,seed):
    assert t.s>=ACTIVE and t.control.shape[2]==1
    # Uniform phase without the bias of original_first % 14.
    frac=np.random.default_rng(np.random.SeedSequence([seed,471])).random(t.n)
    start=np.floor((t.first+frac)*ACTIVE/t.s).astype(int)
    assert ((0<=start)&(start<ACTIVE)).all()
    if t.s==ACTIVE:np.testing.assert_array_equal(start,t.first)
    return replace(t,links=t.links[:,:ACTIVE],prr=t.prr[:,:ACTIVE],
        home=t.home[:,:ACTIVE],access=t.access[:,:,:ACTIVE],
        priority=t.priority[:,:,:ACTIVE],first=start)


def contract(root):
    assert protocol()==json.loads((root/'protocol.json').read_text())
    return dict(stage='post-hoc traffic-matched control on the 14 common source IDs',
             parent=sha(root/'protocol.json'),limits=list(CASES),methods=list(METHODS),
             sizes=list(NETWORKS),seeds=list(SEEDS),subset=ACTIVE,per_seed=4*N,
             files={p:sha(HERE/p) for p in ('fixed_load.py','定负荷对照.md')})


def test(args):
    root,case,g,i,action=args
    limit,blocks,original,_,_,_=GROUPS[case]
    ids=[original.index(k) for k in METHODS]
    with np.load(file(root,case,g,i),allow_pickle=False) as z:
        ref=z['packets'][ids]
        activity=z['activity'][ids]
    models={k:load(PARENT/'results'/'models'/f'{k}_{i}.npz') for k in METHODS if k in LEARN}
    output=root/'fixed_load'/'raw'/f'{case}_g{g}_{i}.npz'
    packets=[];usage=[]
    for b in range(blocks):
        seed=test_seed(i,b)
        whole,channel=scenario(seed,N,SIZES[g])
        t=subset(whole,seed)
        seq=[simulate_shared(t,channel,ALL[k],models.get(k),limit) for k in METHODS]
        x=np.stack([pack(a,d) for a,d,h in seq])
        h=np.stack([v[-1] for v in seq])
        replay_access(t,channel,limit,x,h)
        packets.append(x);usage.append(h)
    x=np.concatenate(packets,1);h=np.concatenate(usage,1)
    if g==36:
        np.testing.assert_array_equal(x,ref)
        np.testing.assert_array_equal(h,activity)
    if action=='run':np.savez_compressed(output,packets=x,activity=h)
    else:
        with np.load(output,allow_pickle=False) as z:
            np.testing.assert_array_equal(z['packets'],x)
            np.testing.assert_array_equal(z['activity'],h)
    # Use only source-level outcomes for the common cohort. The original
    # per-slot request counts are network-level and are never subsetted.
    little=scores(x,h)[1]
    cohort=scores(ref[:,:,:ACTIVE],activity)[1]
    full=scores(ref,activity)[1]
    rows=[]
    for j,k in enumerate(METHODS):
        for metric in KEYS:
            a,b,c=[float(v[metric][j]) for v in (little,cohort,full)]
            rows.append(dict(case=case,gateways=g,active=whole.s,seed=i,
                      method=k,metric=metric,only14=a,same14_under_full=b,
                      full=c,added_traffic=b-a,cohort_minus_full=b-c))
    return rows


def estimates(rows,root):
    results=[]
    check={(u['case'],int(u['gateways']),int(u['seed']),u['method']):u
           for u in read(root/'by_seed.csv')}
    for u in rows:
        a=check[u['case'],u['gateways'],u['seed'],u['method']]
        assert abs(float(a[u['metric']])-u['full'])<1e-9
    for case in CASES:
        for k in METHODS:
            for metric in KEYS:
                def get(g,col):
                    data=[u for u in rows if u['case']==case and u['method']==k
                          and u['metric']==metric and u['gateways']==g]
                    assert [u['seed'] for u in data]==list(SEEDS)
                    return np.array([u[col] for u in data])
                base=get(36,'only14')
                for g in NETWORKS:
                    v={n:get(g,n) for n in ('only14','same14_under_full','full',
                                             'added_traffic','cohort_minus_full')}
                    v['fixed_minus_36']=v['only14']-base
                    v['full_minus_36']=v['full']-base
                    np.testing.assert_allclose(v['fixed_minus_36']+v['added_traffic']-
                             v['cohort_minus_full'],v['full_minus_36'],atol=1e-10)
                    r=dict(case=case,method=k,metric=metric,gateways=g)
                    for name,arr in v.items():
                        d,l,h=interval(arr)
                        r.update({name:d,name+'_low':l,name+'_high':h})
                    results.append(r)
    return results


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('action',choices=['run','replay'])
    ap.add_argument('--out',type=Path,default=HERE/'results')
    ap.add_argument('--jobs',type=int,default=3)
    a=ap.parse_args()
    root=a.out.absolute()
    out=root/'fixed_load'
    lock=out/'protocol.json'
    desc=contract(root)
    if a.action=='run':
        (out/'raw').mkdir(parents=True,exist_ok=True)
        with lock.open('x') as f:json.dump(desc,f,indent=2,ensure_ascii=False)
    else:assert desc==json.loads(lock.read_text())
    jobs=[(root,c,g,i,a.action) for c in CASES for g in NETWORKS for i in SEEDS]
    with ProcessPoolExecutor(a.jobs) as pool:
        rows=[r for v in pool.map(test,jobs) for r in v]
    summary=estimates(rows,root)
    assert contract(root)==desc
    for name,data in [('by_seed',rows),('summary',summary)]:
        target=out/(name+'.csv')
        if a.action=='run':save(target,data)
        else:
            old=read(target)
            assert len(old)==len(data)
            for u,v in zip(old,data):
                for label,y in v.items():
                    if isinstance(y,str):assert u[label]==y
                    else:np.testing.assert_allclose(float(u[label]),y,atol=1e-10)
    print('Fixed traffic',a.action,len(jobs),'jobs,',len(rows),'seed estimates.')
    for v in summary:
        if v['method']=='ours':
            print(v['case'],v['metric'],v['gateways'],
                  *[round(v[n],5) for n in ['only14','same14_under_full','full','added_traffic',
                      'added_traffic_low','added_traffic_high','fixed_minus_36','fixed_minus_36_low','fixed_minus_36_high']])

if __name__=='__main__':main()
