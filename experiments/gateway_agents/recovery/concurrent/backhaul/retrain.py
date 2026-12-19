"""Separately labelled sensitivity: train the four learned policies in contention."""
from study_fixed import (HERE,PARENT,N,SEEDS,GROUPS,SIZES,ALL,GAP,PRE,K,W,F,Path,scenario,
        grant,simulate_shared,physical_routes,pack,unpack,read,save,sha,file,test_seed,protocol,
        np,json,argparse,ProcessPoolExecutor,time,load)
from cooperation import Feed,BLOCKS,PARALLEL
from qnet import Learner
from traffic import D,serve
from validate_fixed import replay_access
from estimate import values,interval

METHODS=('ours','dqn','drama','drama_plus')
SIZES_TEST=(36,64,100)


def episode(t,ch,cfg,p,eps,rng,c=32,learner=None):
    n,s=t.n,t.s
    rows=np.arange(n)[:,None]
    actors=np.arange(s)
    pending=np.full((n,t.r),-1,np.int8)
    sent=np.zeros((n,t.r),bool)
    feed=Feed(t,cfg)
    delay=np.zeros((W,n,s),np.int8)
    actions=np.empty_like(delay)
    states=[]
    for u in range(W):
        a,valid,x=feed.choose(t,u,sent,p,eps,rng)
        actions[u]=a
        states.append((x.reshape(-1,K,D),valid.reshape(-1,K)))
        target=t.links[rows,actors,a]
        arrived=t.access[u,rows,actors,a]
        sent=pending>=0
        work=sent.copy()
        np.logical_or.at(work,(rows,target),arrived)
        v=PRE+u+1
        request=t.idle[v]&~t.down[v]&work
        allow=grant(request,ch.lane[u],ch.rank[u],c)
        old,new,pending=serve(pending,target,arrived,allow,t.priority[u])
        delay[u,new]=2
        if u:delay[u-1,old]=3
    v=PRE+W+1
    request=t.idle[v]&~t.down[v]&(pending>=0)
    i,j=np.nonzero(grant(request,ch.lane[W],ch.rank[W],c))
    delay[W-1,i,pending[i,j]]=3
    if learner is None:return actions.transpose(1,2,0),delay.transpose(1,2,0)
    ok=delay>0
    reward=ok.astype(F)-1-.20*(delay==3).astype(F)
    reward[2:]-=.25*(~(ok[2:]&ok[1:-1]&ok[:-2]))
    loss=[]
    for u,(x,_) in enumerate(states):
        xn,vn=states[min(W-1,u+1)]
        a=actions[u].ravel()
        z=x[np.arange(n*s),a]
        cost=z[:,0]*(1-z[:,1])-1-.20*z[:,2]
        learner.push(x,a,reward[u].ravel(),xn,vn,u==W-1,cost)
        loss.append(learner.step())
    return dict(reward=float(reward.mean()),delivery_pct=100*ok.mean(),objective=float(np.mean(loss)))


def fit_model(seed,k,limit=32):
    cfg=ALL[k]
    learner=Learner(np.random.default_rng(310000+seed),cfg.kind=='graph',cfg.alpha)
    rng=np.random.default_rng(320000+seed)
    rows=[]
    for j in range(BLOCKS):
        t,ch=scenario(seed*1000+j,PARALLEL,'train')
        eps=max(.04,.90*(1-j/(.75*BLOCKS)))
        info=episode(t,ch,cfg,learner.p,eps,rng,limit,learner)
        rows.append(dict(seed=seed,method=k,block=j+1,epsilon=eps,**info))
    return learner.p,rows


def train(args):
    dest,seed,k,action=args
    f=dest/'models'/f'{k}_{seed}.npz'
    p,rows=fit_model(seed,k)
    if action=='run':np.savez_compressed(f,**p)
    else:
        q=load(f)
        for name in p:np.testing.assert_allclose(p[name],q[name],rtol=1e-6,atol=1e-6)
    print('fit',seed,k,flush=True)
    return rows


def evaluate(args):
    root,seed,g,action=args
    out=root/'retrained'
    dest=out/'raw'/f'g{g}_{seed}.npz'
    models=[load(out/'models'/f'{k}_{seed}.npz') for k in METHODS]
    P=[];H=[];L=[]
    for b in range(2):
        t,ch=scenario(test_seed(seed,b),N,SIZES[g])
        a=[simulate_shared(t,ch,ALL[k],p,32) for k,p in zip(METHODS,models)]
        packed=np.stack([pack(x,d) for x,d,h in a])
        h=np.stack([y[-1] for y in a])
        replay_access(t,ch,32,packed,h)
        P.append(packed);H.append(h);L.append(t.links)
    obj=dict(packets=np.concatenate(P,1),activity=np.concatenate(H,1))
    links=np.concatenate(L)
    if action=='run':np.savez_compressed(dest,**obj)
    else:
        with np.load(dest,allow_pickle=False) as z:
            for k in obj:np.testing.assert_array_equal(z[k],obj[k])
    rows=[]
    with np.load(file(root,'shared32',g,seed),allow_pickle=False) as z:
        p=z['packets'][:,:2*N];act=z['activity'][:,:2*N]
    for j,k in enumerate(METHODS):
        pos=GROUPS['shared32'][2].index(k)
        for kind,raw,h in [('original',p[pos],act[pos]),('retrained',obj['packets'][j],obj['activity'][j])]:
            a,d=unpack(raw)
            v,_=values(d,np.take_along_axis(links,a,axis=2),h)
            rows.append(dict(gateways=g,seed=seed,method=k,fitting=kind,**v))
    return rows


def summary(rows):
    out=[]
    for g in SIZES_TEST:
        val={(k,a,m):np.array([u[m] for u in rows if u['gateways']==g and u['method']==k
                  and u['fitting']==a]) for k in METHODS for a in ('original','retrained')
                  for m in ('stable','loss_pct')}
        for k in METHODS:
            for m in ('stable','loss_pct'):
                old=val[k,'original',m];new=val[k,'retrained',m]
                d,l,h=interval(new-old)
                q,lo,hi=interval(val['ours','retrained',m]-new)
                out.append(dict(gateways=g,method=k,metric=m,original=old.mean(),retrained=new.mean(),
                    change=d,low=l,high=h,ours_minus=q,ours_low=lo,ours_high=hi,
                    reduction_pct=-100*q/new.mean()))
    return out


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('action',choices=['run','replay'])
    ap.add_argument('--out',type=Path,default=HERE/'results')
    ap.add_argument('--jobs',type=int,default=3)
    a=ap.parse_args()
    root=a.out.absolute()
    out=root/'retrained'
    assert protocol()==json.loads((root/'protocol.json').read_text())
    meta=dict(groups=list(SIZES_TEST),methods=list(METHODS),seeds=list(SEEDS),
        parent=sha(root/'protocol.json'),hashes={p:sha(HERE/p) for p in ('retrain.py','重新训练说明.md')},
        stage='additional training sensitivity, matching original environment/initialization seeds')
    lock=out/'protocol.json'
    if a.action=='run':
        for d in ('raw','models'):(out/d).mkdir(exist_ok=True,parents=True)
        with lock.open('x') as f:json.dump(meta,f,indent=2,ensure_ascii=False)
    else:assert meta==json.loads(lock.read_text())
    with ProcessPoolExecutor(a.jobs) as pool:
        history=[r for b in pool.map(train,[(out,i,k,a.action) for i in SEEDS for k in METHODS]) for r in b]
        rows=[r for b in pool.map(evaluate,[(root,i,g,a.action) for i in SEEDS for g in SIZES_TEST]) for r in b]
    for f,data in [('training',history),('by_seed',rows),('summary',summary(rows))]:
        dest=out/(f+'.csv')
        if a.action=='run':save(dest,data)
        else:
            saved=read(dest)
            assert len(data)==len(saved)
            for r,t in zip(saved,data):
                for k,v in t.items():
                    if isinstance(v,str):assert r[k]==v
                    else:np.testing.assert_allclose(float(r[k]),v,atol=1e-7,rtol=1e-6)
    print('Re-training sensitivity completed',a.action,flush=True)

if __name__=='__main__':main()
