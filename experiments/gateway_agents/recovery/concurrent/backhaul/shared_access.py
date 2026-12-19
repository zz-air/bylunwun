"""Limited shared service before B, extending the locked gateway simulator.

Relays contend ONLY when they have a queued packet or a newly admitted one.
The source policy sees feedback from queue evolution but cannot see the draws
for the backhaul, which are independent of relay choice and model identity.
"""
from pathlib import Path
from dataclasses import replace,dataclass
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from traffic import F,W,PRE,GAP,K,generate,serve,counters,metrics
from cooperation import Feed

LONG=GAP+120

@dataclass
class Shared:
    lane: np.ndarray   # [dispatch slot, trial, relay], service is one slot later
    rank: np.ndarray   # independent permutation for each trial and slot


def scenario(seed,n,scene,horizon=W,shock=True):
    t=generate(seed,n,scene)
    r,s=t.r,t.s
    if horizon<W:raise ValueError(horizon)
    if horizon>W:
        # Preserve every draw from the short experiment. Continue the latent
        # Markov chain with the same fast/slow classes on a disjoint RNG stream.
        latent=np.random.default_rng(np.random.SeedSequence(seed).spawn(6)[2])
        fast=latent.random((n,r)).argsort(1)<r//2
        p=np.where(fast,.20,.04)
        x,y,z=[np.random.default_rng(v) for v in np.random.SeedSequence([seed,727]).spawn(3)]
        extra=horizon-W
        idle=np.empty((PRE+horizon+2,n,r),bool)
        idle[:len(t.idle)]=t.idle
        for j in range(len(t.idle),len(idle)):
            idle[j]=idle[j-1]^(x.random((n,r),dtype=F)<np.where(idle[j-1],p,3*p))
        down=np.concatenate([t.down,np.zeros((extra,n,r),bool)])
        access=np.concatenate([t.access,y.random((extra,n,s,K),dtype=F)<t.prr])
        prio=np.concatenate([t.priority,z.random((extra,n,s)).argsort(2).astype(np.int8)])
        t=replace(t,idle=idle,down=down,status=counters(idle,down),access=access,priority=prio,
                  control=np.ones((horizon,n,1,r),bool))
    if not shock:
        down=np.zeros_like(t.down)
        t=replace(t,down=down,status=counters(t.idle,down))
    af,bf=np.random.SeedSequence([seed,991]).spawn(2)
    lane=np.random.default_rng(af).integers(64,size=(horizon+1,n,r),dtype=np.uint8)
    rank=np.random.default_rng(bf).random((horizon+1,n,r)).argsort(2).astype(np.int8)
    return t,Shared(lane,rank)


def grant(request,lane,rank,limit):
    """Positive limit = independent requests. Negative limit = pooled service.
    With limit=0 each relay has a dedicated opportunity, as in the parent study.
    """
    if limit==0:return request
    n,r=request.shape
    ranked=np.where(request,rank,127)
    if limit<0:
        if -limit>=r:return request
        threshold=np.partition(ranked,-limit-1,axis=1)[:,-limit-1]
        return request & (rank<=threshold[:,None])
    # Common random numbers for 16, 32, 64: a wider bank splits a narrow one.
    if limit not in (16,32,64):raise ValueError(limit)
    lane=lane%limit
    best=np.full((n,limit),127,np.int8)
    rows=np.arange(n)[:,None]
    np.minimum.at(best,(rows,lane),ranked)
    return request&(rank==best[rows,lane])


def simulate_shared(t,sh,cfg,p,limit,debug=None):
    n,s,r=t.n,t.s,t.r
    w=len(t.access)
    rows=np.arange(n)[:,None]
    src=np.arange(s)
    pending=np.full((n,r),-1,np.int8)
    advertised=np.zeros((n,r),bool)
    control=Feed(t,cfg)
    local=np.empty((w,n,s),np.uint8)
    delay=np.zeros_like(local)
    data=np.zeros((w+1,n,3),np.uint8)
    ready=t.idle & ~t.down
    for u in range(w):
        chosen,mask,features=control.choose(t,u,advertised,p,0.,None)
        local[u]=chosen
        physical=t.links[rows,src,chosen]
        passed=t.access[u,rows,src,chosen]
        advertised=pending>=0
        # Queue at end of slot u is invisible until decision u+1.
        work=advertised.copy()
        i,z=np.nonzero(passed)
        work[i,physical[i,z]]=True
        request=work & ready[PRE+u+1]
        allow=grant(request,sh.lane[u],sh.rank[u],limit)
        if debug is not None:
            debug.append((features.copy(),chosen.copy(),request.copy(),allow.copy()))
        old,new,pending=serve(pending,physical,passed,allow,t.priority[u])
        if u:delay[u-1,old]=3
        delay[u,new]=2
        data[u,:,0]=request.sum(1)
        data[u,:,1]=allow.sum(1)
        data[u,:,2]=(pending>=0).sum(1)
    # One extra service slot for the final queued messages. Out-of-window
    # deliveries are saved but excluded from the reported recovery metrics.
    request=(pending>=0)&ready[PRE+w+1]
    allow=grant(request,sh.lane[w],sh.rank[w],limit)
    i,h=np.nonzero(allow)
    delay[-1,i,pending[i,h]]=3
    data[w,:,0]=request.sum(1)
    data[w,:,1]=allow.sum(1)
    return local.transpose(1,2,0),delay.transpose(1,2,0),data.transpose(1,0,2)


def pack(a,d):
    # Five local positions times three outcomes fit into one half-byte.
    assert (a<K).all() and ((d==2)|(d==3)|(d==0)).all()
    v=a.astype('u1')+5*np.where(d==0,0,d-1).astype('u1')
    return v[...,::2]|(v[...,1::2]<<4)


def unpack(b):
    v=np.empty((*b.shape[:-1],b.shape[-1]*2),np.uint8)
    v[...,::2]=b&15
    v[...,1::2]=b>>4
    assert (v<15).all()
    return v%5,np.where(v<5,0,v//5+1).astype('u1')


def physical_routes(t,a):
    return np.take_along_axis(t.links,a,axis=2)
