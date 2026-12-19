"""Local route decisions and full trajectories. No simulator-side oracle.
A complete source schedule is reconstructed locally from a received snapshot.
The shared-view fast path evaluates identical replicas once. With report loss
a different plan is computed by each observer and only its own entry is used.
"""
from dataclasses import dataclass,replace
import numpy as np
from traffic import F,K,W,GAP,PRE,D,LOCAL,generate,serve,metrics
from qnet import forward,Learner

@dataclass(frozen=True)
class Policy:
    kind:str='dqn'
    coordinate:bool=True
    rotate:bool=True
    history:bool=True
    queue:bool=True
    messages:str='full'
    alpha:float=0.
    probe_window:int=4


MAIN=Policy()
BLOCKS,PARALLEL=40,10


def schedule(scores,valid,turns,coord,links,r):
    """Allocate distinct relays in priority order while any valid choice remains.

    scores/valid are [world,source,relay]. The world may be a local replica.
    The returned action mask is also used to bootstrap training targets.
    """
    if not coord:
        return np.where(valid,scores,-np.inf).argmax(2),valid
    m,s,k=scores.shape
    ix=np.arange(m)
    used=np.zeros((m,r),bool)
    chosen=np.empty((m,s),np.int8)
    masks=np.empty_like(valid)
    for h in range(s):
        i=(turns+h)%s
        possible=valid[ix,i]
        candidates=links[ix,i]
        allow=possible & ~used[ix[:,None],candidates]
        allow=np.where(allow.any(1,keepdims=True),allow,possible)
        j=np.where(allow,scores[ix,i],-np.inf).argmax(1)
        used[ix,candidates[ix,j]]=True
        chosen[ix,i],masks[ix,i]=j,allow
    return chosen,masks


class Feed:
    """Asynchronous status delivery. Reports on slot v describe end-of-v queue."""
    def __init__(self,tr,cfg):
        n,s=tr.n,tr.s
        self.cfg=cfg
        self.o=tr.control.shape[2]
        self.prev=np.broadcast_to(tr.status[PRE-4,:,None],(n,self.o,tr.r,LOCAL)).copy()
        # prev is the last snapshot before the simulation, formed in warm-up.
        self.prev[...,7]=2/8
        self.flags=np.zeros((n,tr.r,3),bool)
        self.sent=np.zeros(n,int)
        self.static=np.zeros((n,s,K,D-LOCAL),F)
        self.static[...,0]=tr.prr
        self.static[...,1]=tr.links==tr.home[:,:,None]
        counts=np.zeros((n,tr.r),F)
        rows=np.arange(n)[:,None,None]
        np.add.at(counts,(rows,tr.links),1)
        self.static[...,2]=counts[rows,tr.links]/K
        self.static[...,3]=np.arange(K)/(K-1)
        self.static[...,5]=s/tr.r
        self.last_action=np.full((n,s),2,int)
        if cfg.kind=='zoo':
            health=(tr.idle&~tr.down)[PRE-33:PRE-1]
            self.bad=~health[-5:].transpose(1,2,0)[:,None]
            self.streak=np.cumprod(health[::-1],axis=0).sum(0)[:,None]

    def see(self,tr,u,q):
        cfg=self.cfg
        v=u-1
        now=tr.status[PRE+v].copy()
        now[:,:,2]=q
        event=now[:,:,:3]!=self.flags
        self.flags=now[:,:,:3].copy()
        send=np.ones((tr.n,tr.r),bool)
        if cfg.messages=='every4':send[:]=(v%4==0)
        if cfg.messages=='event':send=(u==0)|(v%12==0)|event.any(2)
        self.sent+=send.sum(1)
        heard=tr.control[u]&send[:,None,:]
        self.prev[:,:,:,7]=np.minimum(1.,self.prev[:,:,:,7]+1/8)
        self.prev=np.where(heard[:,:,:,None],now[:,None],self.prev)
        if cfg.kind=='zoo':
            bad=~heard|(now[:,None,:,0]==0)|(now[:,None,:,1]>0)
            prev=self.bad[:,:,:,-1]
            self.bad=np.concatenate([np.broadcast_to(self.bad[:,:,:,1:],(*bad.shape,4)),bad[...,None]],3)
            self.healthy=~((bad&prev)|(self.bad.sum(3)>=3))
            self.streak=np.where(bad,0,self.streak+1)
        return self.prev

    def features(self,tr,seen,turns):
        n,s=tr.n,tr.s
        o=self.o if self.cfg.coordinate else 1
        x=np.empty((n,o,s,K,D),F)
        if self.cfg.coordinate:
            x[...,:LOCAL]=seen[np.arange(n)[:,None,None,None],np.arange(o)[None,:,None,None],
                                tr.links[:,None]]
        else:
            observer=np.arange(s) if self.o>1 else np.zeros(s,int)
            x[:,0,:,:,:LOCAL]=seen[np.arange(n)[:,None,None],observer[None,:,None],tr.links]
        self.static[...,4]=(np.arange(s)-turns[:,None])[:,:,None]%s/max(1,s-1)
        x[...,LOCAL:]=self.static[:,None]
        if not self.cfg.history:
            x[...,3:7]=0
            x[...,8]=0
        if not self.cfg.queue:x[...,2]=0
        return x.reshape(n*o,s,K,D)

    def choose(self,tr,u,q,p,eps,rng):
        n,s=tr.n,tr.s
        cfg=self.cfg
        turns=(tr.first+(u if cfg.rotate else 0))%s
        seen=self.see(tr,u,q)
        x=self.features(tr,seen,turns)
        reach=x[...,LOCAL]>0
        valid=reach&(x[...,1]==0)
        valid=np.where(valid.any(2,keepdims=True),valid,reach)
        if cfg.kind=='zoo':
            observer=np.arange(s) if self.o>1 else np.zeros(s,int)
            idx=(np.arange(n)[:,None,None],observer[None,:,None],tr.links)
            health=self.healthy[idx]
            age=np.minimum(self.streak[idx],cfg.probe_window)
            score=health*200.+age+x[...,LOCAL]
            # A healthy per-source home is the initial incumbent. Health and
            # recent failure-free duration determine rerouting, then access PRR.
            score+=400.*health*(self.last_action[:,:,None]==np.arange(K))
        elif cfg.kind=='home':
            score=x[...,LOCAL]
        elif cfg.kind=='history':
            score=x[...,LOCAL]*x[...,8]
        elif cfg.kind=='load':
            # Prefer reported idle without backlog. Use access quality as tie-breaker.
            score=2*x[...,0]-x[...,2]+x[...,LOCAL]
        else:
            score=forward(p,x.reshape(-1,K,D)).reshape(-1,s,K)
        if eps:
            random=rng.random(score.shape,dtype=F)
            score=np.where(rng.random((*score.shape[:2],1))<eps,random,score)
        o=len(x)//n
        tables=tr.links if o==1 else np.repeat(tr.links,o,axis=0)
        a,mask=schedule(score,valid,np.repeat(turns,o),cfg.coordinate,tables,tr.r)
        if len(a)>n:
            # Actual actions from local replicas, not an oracle merging inconsistent views.
            i,j=np.arange(n)[:,None],np.arange(s)
            a=a.reshape(n,s,s)[i,j,j]
            mask=mask.reshape(n,s,s,K)[i,j,j]
            x=x.reshape(n,s,s,K,D)[i,j,j]
        self.last_action=a
        return a,mask,x


def simulate(tr,cfg,p=None,training=None,eps=0.,rng=None,debug=None):
    n,s=tr.n,tr.s
    ix=np.arange(n)[:,None]
    sources=np.arange(s)
    route=np.zeros((W,n,s),np.int8)
    delay=np.zeros_like(route)
    pending=np.full((n,tr.r),-1,np.int8) # end of slot 0, before first arrivals
    reported=np.zeros((n,tr.r),bool)    # end of slot -1
    feed=Feed(tr,cfg)
    service=tr.idle&~tr.down
    log=[]
    for u in range(W):
        a,mask,x=feed.choose(tr,u,reported,p,eps,rng)
        route[u]=tr.links[ix,sources,a]
        if debug is not None:debug.append((x.copy(),mask.copy(),a.copy(),pending.copy()))
        if training is not None:
            log.append((x.reshape(-1,K,D),mask.reshape(-1,K),a.ravel()))
        # Send in u -> admission/service in u+1. The most recent report is u-1.
        admitted=tr.access[u,ix,sources,a]
        reported=pending>=0
        old,new,pending=serve(pending,route[u],admitted,service[PRE+u+1],tr.priority[u])
        if u:delay[u-1,old]=3
        delay[u,new]=2
    # Finish the last waiting packets. No post-repair arrivals count for T3.
    ok=(pending>=0)&service[PRE+W+1]
    i,k=np.nonzero(ok)
    delay[-1,i,pending[i,k]]=3
    if training is not None:
        # Offline simulation labels arrive only AFTER the entire rollout.
        # No reward, success flag or live environment state is an action feature.
        hit=delay>0
        r=hit.astype(F)-1-.20*(delay==3).astype(F)
        r[2:]-=.25*(~(hit[2:]&hit[1:-1]&hit[:-2]))
        losses=[]
        for u,(x,valid,a) in enumerate(log):
            xn,vn,_=log[min(W-1,u+1)]
            row=x[np.arange(n*s),a]
            cost=row[:,0]*(1-row[:,1])-1-.20*row[:,2]
            training.push(x,a,r[u].ravel(),xn,vn,u==W-1,cost)
            losses.append(training.step())
        return dict(reward=float(r.mean()),delivery_pct=100*hit.mean(),objective=np.mean(losses))
    return route.transpose(1,2,0),delay.transpose(1,2,0),feed.sent


def fit(seed,cfg,blocks=BLOCKS,steps=PARALLEL,validation=None):
    if cfg.kind not in ('dqn','graph'):raise ValueError(cfg)
    l=Learner(np.random.default_rng(310000+seed),cfg.kind=='graph',cfg.alpha)
    rng=np.random.default_rng(320000+seed)
    records=[]
    for j in range(blocks):
        tr=generate(seed*1000+j,steps,'train')
        eps=max(.04,.90*(1-j/(.75*blocks)))
        info=simulate(tr,cfg,l.p,l,eps,rng)
        row=dict(block=j+1,epsilon=eps,**info)
        if validation is not None and (j==0 or (j+1)%5==0 or j+1==blocks):
            a,d,_=simulate(validation,cfg,l.p)
            m,_=metrics(a,d)
            row.update({f'val_{k}':float(m[k].mean()) for k in
                        ('stable','last','excess_pct','loss_pct')})
        records.append(row)
    return l.p,records
