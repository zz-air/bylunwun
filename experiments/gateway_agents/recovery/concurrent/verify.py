"""Independent service replay and accounting.

Do not call the policy's queue routine. A stable ordering of all arrivals by
physical relay and priority independently identifies the served/held packets.
All primary, tail and window statistics are recomputed from received sequences.
"""
import os
for e in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS',
          'NUMEXPR_NUM_THREADS','MKL_NUM_THREADS'):os.environ[e]='1'
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import argparse,json
from run_study import (BASE,N,SEEDS,ORDER,BATCHES,PRE,SCENES,ALL,DECISION,K,W,CAP,GAP,
                       test_seed,generate,protocol,read,save,names,dimensions)
from summarize import interval

REASONS=('access','overflow','expired_down','expired_busy','deadline','immediate','waited')

def packet_check(tr,packed,reports,methods):
    m,n,s,w=packed.shape
    r=tr.r
    ix=np.arange(m*n)[:,None]
    which=np.tile(np.arange(n),m)
    avail=tr.idle&~tr.down
    relay=(packed&63).reshape(m*n,s,w)
    delay=(packed>>6).reshape(m*n,s,w)
    # Inverse lookup works for both ring and planar neighborhoods.
    lookup=np.full((n,s,r),-1,np.int8)
    lookup[np.arange(n)[:,None,None],np.arange(s)[None,:,None],tr.links]=np.arange(K)
    local=lookup[which[:,None,None],np.arange(s)[None,:,None],relay]
    assert (local>=0).all() and (local<K).all()
    np.testing.assert_array_equal(relay,tr.links[which[:,None,None],np.arange(s)[None,:,None],local])
    hold=np.full((m*n,r),-1,np.int16)
    truth=np.zeros_like(delay)
    cause=np.full_like(delay,255)
    event_idx=methods.index('event') if 'event' in methods else None
    num=np.zeros(n,int)
    q=np.zeros((n,r),bool)
    for u in range(w+1):
        v=PRE+u+1
        # Older packets get one final attempt, including after the last launch.
        service=avail[v,which]
        i,h=np.nonzero(hold>=0)
        src=hold[i,h]
        good=service[i,h]
        truth[i,src,u-1]=3*good
        cause[i,src,u-1]=np.where(good,6,np.where(tr.down[v,which[i],h],2,3))
        if u==w:break
        if event_idx is not None:
            flags=np.stack([tr.idle[v-2],tr.down[v-2],q],axis=2)
            num+=r if u==0 or (u-1)%12==0 else (flags!=last).any(2).sum(1)
            last=flags
            q=hold.reshape(m,n,r)[event_idx]>=0
        selected=relay[:,:,u]
        ok=tr.access[u,which[:,None],np.arange(s),local[:,:,u]]
        # Sort arrivals lexicographically by relay then arbitration priority.
        ids=np.where(ok,selected,r).astype(np.int16)
        order=np.argsort(128*ids+tr.priority[u,which],axis=1)
        target=ids[ix,order]
        first=np.ones_like(target,bool)
        first[:,1:]=target[:,1:]!=target[:,:-1]
        second=np.zeros_like(first)
        second[:,1:]=(~first[:,1:])&first[:,:-1]
        available=(service&(hold<0))[ix,selected[ix,order]]
        send=available&first&(target<r)
        keep=np.where(available,second,first)&(target<r)
        cause[:,:,u]=np.where(ok,1,0)
        i,z=np.nonzero(send)
        truth[i,order[i,z],u]=2
        cause[i,order[i,z],u]=5
        hold.fill(-1)
        i,z=np.nonzero(keep)
        hold[i,target[i,z]]=order[i,z]
    np.testing.assert_array_equal(truth,delay)
    assert (cause<7).all()
    for j,key in enumerate(methods):
        if key=='event':np.testing.assert_array_equal(reports[j],num)
        elif key=='periodic':assert (reports[j]==r*16).all()
        else:assert (reports[j]==r*64).all()
    cause[:,:,-3]=np.where(delay[:,:,-3]==3,4,cause[:,:,-3])
    codes=cause.reshape(m,n,s,w)[:,:,:,GAP:-2]
    count=np.array([np.bincount(row.ravel(),minlength=7) for row in codes])
    assert (count.sum(1)==n*s*(CAP-2)).all()
    return count


def seq_check(packed):
    # With at most one extra wait, arrival times within a stream never decrease.
    w=packed.shape[-1]
    d=(packed[...,GAP:-2]>>6)
    arrives=d+np.arange(CAP-2)
    ok=(d>0)&(arrives<CAP)
    first=np.where(ok,arrives,CAP).min(-1)
    end=ok[...,2:]&ok[...,1:-1]&ok[...,:-2]
    index=np.argmax(end,axis=-1)+2
    t3=np.where(end.any(-1),np.take_along_axis(arrives,index[...,None],axis=-1)[...,0],CAP)
    a=packed[...,GAP:-2]&63
    n,s=a.shape[1:3]
    # Count duplicate choices using 64-bit sets of physical relay identifiers.
    bits=np.bitwise_or.reduce(np.left_shift(np.uint64(1),a.astype(np.uint64)),axis=2)
    used=np.unpackbits(np.ascontiguousarray(bits).view('u1').reshape(*bits.shape,8),axis=-1).sum(-1)
    values=dict(stable=t3.mean((1,2)),first=first.mean((1,2)),last=t3.max(2).mean(1),
        capped_pct=100*(t3==CAP).mean((1,2)),loss_pct=100*(~ok).mean((1,2,3)),
        by8_pct=100*(t3.max(2)<=8).mean(1),excess_pct=100*(1-used.mean((1,2))/s),
        wait_pct=100*((d==3)&ok).mean((1,2,3)),excess8_pct=100*(1-used[:,:,:8].mean((1,2))/s),
        spread_pct=100*np.ptp(ok.mean(3),axis=2).mean(1),
        worst_loss_pct=100*(1-ok.mean(3).min(2)).mean(1),
        switches=np.count_nonzero(np.diff(a,axis=-1),axis=3).mean((1,2)))
    return values,t3


def check_one(args):
    root,scene,i=args
    keys=names(scene)
    path=root/'raw'/f'{scene}_{i}.npz'
    with np.load(path,allow_pickle=False) as f:
        p=f['packed'];c=f['reports'];info=f['meta']
    assert p.shape==(len(keys),N*BATCHES[scene],dimensions(scene)[1],W)
    counts=np.zeros((len(keys),len(REASONS)),np.int64)
    for b in range(BATCHES[scene]):
        sl=slice(b*N,(b+1)*N)
        tr=generate(test_seed(i,b),N,scene)
        assert np.array_equal(info[sl],np.column_stack((tr.first,tr.length,tr.victims)))
        counts+=packet_check(tr,p[:,sl],c[:,sl],keys)
    stats,t3=seq_check(p)
    stats['reports']=c.mean(1)
    stats['reports_per_slot']=c.mean(1)/W
    stats['old_path_hit_pct']=100*((p[:,:,:,GAP-1,None]&63)==info[None,:,None,2:]).any(-1).mean((1,2))
    rows=[]
    for j,key in enumerate(keys):
        assert abs(stats['loss_pct'][j]-100*counts[j,:5].sum()/counts[j].sum())<1e-8
        result=dict(scene=scene,seed=i,method=key,denominator=counts[j].sum())
        result.update(zip(REASONS,counts[j]))
        rows.append(result)
    return scene,i,rows,stats,t3,p.size


def check(root,workers):
    assert protocol(root)==json.loads((root/'protocol.json').read_text())
    byseed={(r['scene'],int(r['seed']),r['method']):r for r in read(root/'by_seed.csv')}
    avg={(r['scene'],r['method']):r for r in read(root/'summary.csv')}
    pmap={(r['scene'],r['ref'],r['metric']):r for r in read(root/'paired.csv')}
    def close(a,b):assert abs(float(a)-float(b))<1e-8,(a,b)
    total=0;rows=[];pooled=[];history={};summary={}
    with ProcessPoolExecutor(workers) as group:
        jobs=[(root,s,i) for s in ORDER for i in SEEDS]
        for s,i,extra,metrics,t3,n in group.map(check_one,jobs):
            total+=n
            rows.extend(extra)
            if i==SEEDS[0]:print('Checking',s,flush=True)
            for j,k in enumerate(names(s)):
                entry=byseed[s,i,k]
                history.setdefault((s,k),[]).append(t3[j].ravel())
                for key,x in metrics.items():
                    close(entry[key],x[j])
                    summary.setdefault((s,k,key),[]).append(x[j])
    for (s,k,key),x in summary.items():
        close(avg[s,k][key],np.mean(x))
        close(avg[s,k][key+'_sd'],np.std(x,ddof=1))
        if k=='ours':continue
        delta=np.array(summary[s,'ours',key])-x
        ref=pmap[s,k,key]
        primary=s=='main' and k in DECISION and key=='stable'
        assert int(ref['primary'])==primary
        for label,value in zip(('difference','ci_low','ci_high'),interval(delta,primary)):
            close(ref[label],value)
    for (s,k),arr in history.items():
        all_t=np.sort(np.concatenate(arr))
        assert int(avg[s,k]['p95'])==all_t[int(np.ceil(len(all_t)*.95))-1]
        assert int(avg[s,k]['capped'])==np.count_nonzero(all_t==CAP)
        chosen=[item for item in rows if item['scene']==s and item['method']==k]
        denominator=sum(x['denominator'] for x in chosen)
        values={reason+'_pct':100*sum(x[reason] for x in chosen)/denominator for reason in REASONS}
        pooled.append(dict(scene=s,method=k,eligible=denominator,**values))
    save(root/'packet_counts.csv',rows)
    save(root/'packet_breakdown.csv',pooled)
    print(f'Passed: {total:,} source-slot decisions, {len(byseed)} seed rows, '
          f'{len(avg)} aggregate rows, {len(pmap)} paired rows.')


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--jobs',type=int,default=3)
    ap.add_argument('--out',type=Path,default=BASE/'results')
    opt=ap.parse_args();check(opt.out,opt.jobs)
