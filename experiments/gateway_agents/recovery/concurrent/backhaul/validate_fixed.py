"""Check outputs by sorting packet arrivals and requests, independent of serve()/grant()."""
from study_fixed import (HERE,SEEDS,SIZES,GROUPS,W,GAP,N,K,PRE,all_jobs,Path,ProcessPoolExecutor,
                         scenario,read,save,protocol,np,json,argparse,file,test_seed,dimensions)
from summarize import interval
CAUSES=('access','overflow','expired_link','expired_background','expired_shared','deadline','immediate','waited')


def split(raw):
    # Decode via a lookup table, independently from the packer.
    lookup=np.column_stack((np.arange(256)%16,np.arange(256)//16))
    decoded=lookup[raw].reshape(*raw.shape[:-1],raw.shape[-1]*2)
    assert decoded.max()<15
    return np.tile(np.arange(K),3)[decoded], np.repeat(np.array([0,2,3],np.int8),K)[decoded]


def replay_access(t,channel,limit,packed,activity):
    m,n,s,w2=packed.shape
    w=2*w2
    r=t.r
    M=m*n
    ix=np.arange(M)[:,None]
    source=np.arange(s)
    trials=np.tile(np.arange(n),m)
    sel,delay=split(packed.reshape(M,s,w2))
    a=t.links[trials[:,None,None],source[None,:,None],sel]
    q=np.full((M,r),-1,int)
    actual=np.zeros((M,s,w),np.int8)
    why=np.full_like(actual,-1)
    diag=np.zeros((M,w+1,3),np.int32)
    for u in range(w+1):
        # Identify the first two successful new packets per physical relay.
        request=q>=0
        if u<w:
            target=a[:,:,u]
            reached=t.access[u,trials[:,None],source,sel[:,:,u]]
            code=np.where(reached,target,r)
            order=np.argsort(256*code+t.priority[u,trials],axis=1)
            row=code[ix,order]
            first=np.ones_like(row,bool)
            first[:,1:]=row[:,1:]!=row[:,:-1]
            first &=(row<r)
            second=np.zeros_like(row,bool)
            second[:,1:]=first[:,:-1]&~first[:,1:]&(row[:,1:]<r)
            i,j=np.nonzero(first)
            request[i,row[i,j]]=True
        tick=PRE+u+1
        up=~t.down[tick,trials]
        idle=t.idle[tick,trials]
        request &=idle&up
        diag[:,u,0]=request.sum(1)
        # Winner is first in stable (resource, exogenous rank) order.
        if limit>0:
            lane=channel.lane[u,trials]%limit
            group=np.where(request,lane,limit).astype(int)
            ranked=np.argsort(group*256+channel.rank[u,trials],axis=1)
            g=group[ix,ranked]
            ok=g<limit
            ok[:,1:]&=g[:,:-1]!=g[:,1:]
            selected=np.zeros_like(request)
            selected[ix,ranked]=ok
        elif limit<0:
            ranked=np.argsort(np.where(request,channel.rank[u,trials],127),axis=1)[:,:-limit]
            selected=np.zeros_like(request)
            selected[ix,ranked]=request[ix,ranked]
        else:selected=request.copy()
        assert not (selected&~request).any()
        diag[:,u,1]=selected.sum(1)
        # The age-one occupants either leave successfully or expire.
        available=selected&(q<0)
        i,j=np.nonzero(q>=0)
        src=q[i,j]
        actual[i,src,u-1]=selected[i,j]*3
        why[i,src,u-1]=np.select((selected[i,j],~up[i,j],~idle[i,j]),(7,2,3),default=4)
        if u==w:break
        # New arrivals cannot overtake an occupant.
        why[:,:,u]=np.where(reached,1,0)
        free=available[ix,target[ix,order]]
        i,j=np.nonzero(free&first)
        actual[i,order[i,j],u]=2
        why[i,order[i,j],u]=6
        i,j=np.nonzero(np.where(free,second,first))
        q.fill(-1)
        q[i,row[i,j]]=order[i,j]
        diag[:,u,2]=(q>=0).sum(1)
    assert (why>=0).all()
    np.testing.assert_array_equal(actual,delay)
    np.testing.assert_array_equal(activity,diag.reshape(m,n,w+1,3))
    why[:,:,-3]=np.where(delay[:,:,-3]==3,5,why[:,:,-3])
    codes=why.reshape(m,n,s,w)[:,:,:,GAP:-2]
    counts=np.array([np.bincount(c.ravel(),minlength=len(CAUSES)) for c in codes])
    assert (counts.sum(1)==n*s*(w-GAP-2)).all()
    return counts


def scores(raw,activity):
    _,d=split(raw)
    w=d.shape[-1]
    t=d[:,:,:,GAP:-2]
    deadline=w-GAP
    arrivals=t+np.arange(deadline-2)
    hit=(t!=0)&(arrivals<deadline)
    runs=np.zeros(t.shape[:3],np.int16)
    result=np.full_like(runs,deadline)
    for j in range(deadline-2):
        runs=np.where(hit[:,:,:,j],runs+1,0)
        # Delay is 2 or 3, so in-stream arrival order cannot decrease.
        at_end=j+t[:,:,:,j]
        result=np.where((runs==3)&(result==deadline),at_end,result)
    h=activity[:,:,GAP:w-2].sum((1,2))
    return result,dict(stable=result.mean((1,2)),loss_pct=100*(1-hit.mean((1,2,3))),
           drop_pct=100*(t==0).mean((1,2,3)),last=result.max(2).mean(1),
           first=np.where(hit,arrivals,deadline).min(3).mean((1,2)),
           capped_pct=100*(result==deadline).mean((1,2)),deny_pct=100*(h[:,0]-h[:,1])/h[:,0],
           by8_pct=100*(result.max(2)<=8).mean(1),late_pct=100*((t>0)&~hit).mean((1,2,3)))


def check_job(args):
    path,case,g,i=args
    limit,batches,methods,w,shock,_=GROUPS[case]
    with np.load(file(path,case,g,i),allow_pickle=False) as z: x=z['packets'];h=z['activity']
    assert x.shape==(len(methods),batches*N,dimensions(SIZES[g])[1],w//2)
    counts=np.zeros((len(methods),len(CAUSES)),np.int64)
    for b in range(batches):
        t,c=scenario(test_seed(i,b),N,SIZES[g],w,shock)
        sl=slice(b*N,(b+1)*N)
        counts+=replay_access(t,c,limit,x[:,sl],h[:,sl])
    if case in ('long32','long16','no_second') or (case=='pooled32' and t.r<=32):
        compare={'long32':'shared32','long16':'shared16','no_second':'shared32','pooled32':'dedicated'}[case]
        with np.load(file(path,compare,g,i),allow_pickle=False) as z:
            old=z['packets'][:,:batches*N]
        for j,k in enumerate(methods):
            a,d=split(x[j]);b,e=split(old[GROUPS[compare][2].index(k)])
            if case=='no_second':np.testing.assert_array_equal(a[:,:,:GAP+1],b[:,:,:GAP+1])
            else:
                np.testing.assert_array_equal(a[:,:,:W],b)
                np.testing.assert_array_equal(d[:,:,:W-1],e[:,:,:W-1])
    t3,metrics=scores(x,h)
    return case,g,i,counts,metrics,t3,x.size*2


def verify(path,jobs):
    assert protocol()==json.loads((path/'protocol.json').read_text())
    seeds={(r['case'],int(r['gateways']),int(r['seed']),r['method']):r for r in read(path/'by_seed.csv')}
    summary={(r['case'],int(r['gateways']),r['method']):r for r in read(path/'summary.csv')}
    def close(x,y):assert abs(float(x)-float(y))<1e-8,(x,y)
    rows=[];all_t={};series={};decisions=0
    with ProcessPoolExecutor(jobs) as group:
        work=[(path,*j) for j in all_jobs()]
        for case,g,i,counts,stats,t3,size in group.map(check_job,work):
            decisions+=size
            if i==SEEDS[0]:print(case,g,'verified first seed',flush=True)
            for j,k in enumerate(GROUPS[case][2]):
                ref=seeds[case,g,i,k]
                all_t.setdefault((case,g,k),[]).append(t3[j].ravel())
                for key,values in stats.items():
                    close(ref[key],values[j])
                    series.setdefault((case,g,k,key),[]).append(values[j])
                total=counts[j].sum()
                close(ref['loss_pct'],100*counts[j,:6].sum()/total)
                close(ref['drop_pct'],100*counts[j,:5].sum()/total)
                rows.append(dict(case=case,gateways=g,seed=i,method=k,eligible=total,
                                 **dict(zip(CAUSES,counts[j]))))
    breakdown=[]
    for (case,g,k),v in all_t.items():
        u=np.sort(np.concatenate(v))
        r=summary[case,g,k]
        assert int(r['p95'])==int(u[int(np.ceil(.95*len(u)))-1])
        assert int(r['censored'])==np.count_nonzero(u==int(r['window']))
        items=[x for x in rows if x['case']==case and x['gateways']==g and x['method']==k]
        n=sum(x['eligible'] for x in items)
        breakdown.append(dict(case=case,gateways=g,method=k,eligible=n,
            **{f'{l}_pct':100*sum(y[l] for y in items)/n for l in CAUSES}))
    for (case,g,k,m),v in series.items():
        row=summary[case,g,k]
        close(row[m],np.mean(v));close(row[m+'_sd'],np.std(v,ddof=1))
    for r in read(path/'growth.csv'):
        c=r['case'];m=r['metric']
        def change(k):
            return np.subtract(series[c,int(r['large']),k,m],series[c,int(r['small']),k,m])
        v=change(r['method'])
        for key,x in zip(('delta','low','high'),interval(v)):close(r[key],x)
        for key,x in zip(('ours_increment_minus_method','diff_low','diff_high'),interval(change('ours')-v)):
            close(r[key],x)
    save(path/'loss_by_seed.csv',rows);save(path/'loss_breakdown.csv',breakdown)
    print('Checked',decisions,'source decisions,',len(seeds),'seed rows and',len(summary),'aggregates.',flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',type=Path,default=HERE/'results')
    ap.add_argument('--jobs',type=int,default=3)
    o=ap.parse_args();verify(o.out,o.jobs)
