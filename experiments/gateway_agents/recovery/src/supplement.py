"""Exploratory follow-up on independent paired paths, after observing silent failures.
Reuses frozen weights and NEVER writes to primary data. An assigned relay reports
on receipt even if its B link is broken. A silent relay cannot send this receipt.
"""
from study import (BASE,N,SEEDS,load,generate,savecsv,pack,digest)
from policies import ALL,run
from world import (T,W,GAP,F,LOCAL,PAYLOAD,Receipts,channel,local_status,score)
from networks import argmax,forward
from calibration import enrich
from analyze import ci
from concurrent.futures import ProcessPoolExecutor
import json,argparse
from pathlib import Path
import numpy as np
SRC=86000000
SCENES=('double','silent','loss15','loss30','sustained')
REPEATS=2
NAMES=('ours','zoo','drama','receipt','miss1','miss2','rule_miss1')


def receive_policy(tr,p,threshold,greedy=False,inspect=False):
    """Reception of A's message at u+1 obliges the relay to send one status.
    A sees this status (or detects its absence) at u+2. If an event report was
    already due at u+1, the two messages coalesce into one. A and the relays
    never see per-slot message-drop flags, except via an expected missing reply.
    """
    n=tr.n
    cfg=ALL['ours']
    prior=channel(tr,cfg.messages,cfg.period)
    local,change=local_status(tr)
    prev_down=np.roll(tr.down,1,axis=0)
    prev_down[0]=False
    repeat=np.roll(tr.down&~prev_down,1,axis=0)&tr.down
    regular=change|repeat|((np.arange(T+2)[:,None,None]%cfg.period)==0)
    assert np.array_equal((regular[:T]&~tr.silent[:T]).sum((0,2)),prior.count)
    signals=prior.count.copy()
    rows=np.arange(n)
    down=tr.down
    silent=tr.silent
    start=tr.start
    service=tr.take(tr.service,+1)
    miss=np.zeros((n,2),int)
    hold=np.zeros((n,2),int)
    actions=np.zeros((W,n),np.int8)
    arrivals=np.zeros((W,n),bool)
    ack=Receipts(n)
    last=prior.seen[0].copy()
    logs=[]
    for t in range(W+2):
        # t is A's decision clock. Incoming reports were sent one slot earlier.
        u=start+t-1
        want=np.zeros((n,2),bool)
        if t>=2:
            want[rows,actions[t-2]]=True
        extra=want & ~regular[u,rows] & ~silent[u,rows]
        signals+=extra.sum(1)
        if t>=W:continue  # count replies due after last dispatch, no more choices
        arrived=(want | regular[u,rows]) & tr.control_ok[u,rows] & ~silent[u,rows]
        if t:
            last[...,:7]=np.where(arrived[...,None],local[u,rows],last[...,:7])
            last[...,7]=np.where(arrived,1./32,np.minimum(1.,last[...,7]+1./32))
            last[...,8]=np.where(arrived,1.,last[...,8])
        miss=np.where(arrived,0,miss+(want & ~arrived))
        hold=np.maximum(hold-1,0)
        hold[arrived]=0
        if threshold:
            trigger=want & ~arrived & (miss>=threshold)
            hold[trigger]=4
        # Compare with same four-slot withdrawal guard used by the main policy.
        down_age=last[...,7]*32+np.maximum(last[...,2]*32-1.,0.)
        revoked=(last[...,1]>.5)&(down_age<=cfg.ttl)&(last[...,8]>.5)
        legal=~(revoked | (hold>0))
        legal[~legal.any(1)]=True
        ack.receive(t)
        prob=enrich(last,p)
        obs=ack.view(last)
        obs[...,13]=prob
        obs=obs[...,[13,7,9,10]].copy()
        obs[...,1:]*=cfg.weight
        q=prob if greedy else forward(p,obs)
        a=argmax(q,legal)
        hit=service[t,rows,a]
        actions[t]=a
        arrivals[t]=hit
        ack.record(t,a,hit)
        if inspect:logs.append((last.copy(),want,arrived,hold.copy(),legal,a))
    m=score(arrivals,actions,tr.gap,signals,signals,signals*PAYLOAD)
    return m,arrivals,actions,logs


def trial(seed,out,weights):
    models={name:load(weights/'models'/f'{name}_{seed}.npz') for name in ('ours','drama')}
    records=[]
    for s in SCENES:
        combined=[]
        for j in range(REPEATS):
            tr=generate(SRC+seed*100+j,N,s)
            tmp=[]
            for key in NAMES:
                if key in ('ours','zoo','drama'):
                    x,y,a,_=run(tr,ALL[key],models.get(key),detail='packets')
                else:
                    h={'receipt':0,'miss1':1,'miss2':2,'rule_miss1':1}[key]
                    x,y,a,_=receive_policy(tr,models['ours'],h,key=='rule_miss1')
                via=tr.take(tr.service,+1)
                assert np.array_equal(y,np.take_along_axis(via,a[...,None],axis=2)[...,0])
                tmp.append((x,pack(y),pack(a)))
            combined.append(tmp)
        y=np.concatenate([np.stack([r[1] for r in tmp]) for tmp in combined],1)
        a=np.concatenate([np.stack([r[2] for r in tmp]) for tmp in combined],1)
        messages=[]
        for i,key in enumerate(NAMES):
            x={m:np.concatenate([tmp[i][0][m] for tmp in combined]) for m in combined[0][i][0]}
            messages.append(x['updates'])
            records.append(dict(scene=s,method=key,seed=seed,
                **{k:float(v.mean()) for k,v in x.items()}))
        np.savez_compressed(out/'raw'/f'{s}_{seed}.npz',ok=y,via=a,reports=np.array(messages,np.uint16))
    return records


def operate(job):
    return trial(*job)


def main():
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument('--weights',type=Path,default=BASE/'results')
    arg.add_argument('--out',type=Path,default=BASE/'followup')
    arg.add_argument('--jobs',type=int,default=4)
    opts=arg.parse_args();out=opts.out
    if out.exists() and any(out.iterdir()):raise SystemExit('Choose an empty follow-up folder.')
    (out/'raw').mkdir(parents=True)
    descr=dict(purpose='exploratory only; no new training',seeds=SEEDS,seed_base=SRC,
               generate='base + 100 * seed + batch',batch_size=N,batches=REPEATS,
               methods=NAMES,scenes=SCENES,reference=digest(opts.weights/'protocol.json'),
               source=digest(Path(__file__)))
    (out/'protocol.json').write_text(json.dumps(descr,indent=2)+'\n')
    rows=[]
    with ProcessPoolExecutor(max_workers=opts.jobs) as pool:
        for rr in pool.map(operate,[(s,out,opts.weights) for s in SEEDS]):rows+=rr
    savecsv(out/'by_seed.csv',rows)
    overall=[];diff=[]
    for s in SCENES:
        for key in NAMES:
            stats=[r for r in rows if r['scene']==s and r['method']==key]
            assert [r['seed'] for r in stats]==list(SEEDS)
            agg=dict(scene=s,method=key,n=N*REPEATS*len(SEEDS))
            for m in list(stats[0])[3:]:
                v=np.array([r[m] for r in stats])
                agg[m]=v.mean()
                agg[m+'_sd']=v.std(ddof=1)
                for ref in ('ours','zoo','drama','rule_miss1'):
                    if key==ref:continue
                    r=np.array([row[m] for row in rows if row['scene']==s and row['method']==ref])
                    d,_,lo,hi=ci(v-r,.05)
                    diff.append(dict(scene=s,method=key,ref=ref,metric=m,delta=d,low=lo,high=hi))
            overall.append(agg)
            print(s,key,round(agg['stable'],4),round(agg['loss_pct'],3),round(agg['updates'],2))
    savecsv(out/'summary.csv',overall)
    savecsv(out/'paired.csv',diff)


if __name__=='__main__':
    main()
