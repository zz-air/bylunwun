"""Shared synthetic traces. Absolute slot a is stored at index PRE+a.

There is no within-region network. The only endogenous state is a one-item
waiting position at each regional relay. All arrivals use the SAME random
access and arbitration tables across policies, indexed before routing.
"""
from dataclasses import dataclass
import numpy as np

F=np.float32
K,W,GAP,PRE=5,64,24,40
CAP=W-GAP
# Total gateways -> sources, physical relays. K is just one source's fanout.
SCALES={11:(4,6),25:(10,14),36:(14,21),64:(25,38),88:(35,52),100:(40,59)}
SCENES={('main' if z==36 else f'g{z}'):z for z in SCALES}
ACTIVE={'active1':1,'active4':4,'active7':7,'active10':10}
SCENES.update({k:36 for k in (*ACTIVE,'one_down','two_down','cluster','loss15')})

def dimensions(name):
    n=36 if name=='train' else SCENES[name]
    s,r=SCALES[n]
    fail={'one_down':1,'two_down':2}.get(name,(r+3)//6)
    return n,ACTIVE.get(name,s),r,fail

# Features 0..8 belong to status, 9..14 to preconfigured access and schedule.
LOCAL,D=9,15

@dataclass
class Trace:
    name: str
    links: np.ndarray       # [trial,source,K] local choices -> PHYSICAL relay IDs
    prr: np.ndarray         # [trial,source,K] access probabilities
    home: np.ndarray        # [trial,source], balanced initial deployment
    first: np.ndarray       # [trial], first source in the first rotation
    victims: np.ndarray     # [trial,number of simultaneous interruptions]
    onset: np.ndarray
    length: np.ndarray
    idle: np.ndarray        # [PRE+slot,trial,relay]
    down: np.ndarray
    control: np.ndarray     # [send decision,trial,observer,relay] received or missing
    access: np.ndarray      # [launch,trial,source,relay], one draw per physical edge
    priority: np.ndarray    # [launch,trial,source], independent of source actions
    status: np.ndarray      # public counts, filled only from past and current data

    @property
    def n(self):return self.prr.shape[0]

    @property
    def s(self):return self.prr.shape[1]

    @property
    def r(self):return self.idle.shape[2]


def counters(idle,down):
    """Fields in a local report, indexed by its creation slot, never its arrival.
    No hidden speed parameter or future channel realization is used.
    """
    def total(x,w=32):
        c=np.zeros((len(x)+1,*x.shape[1:]),np.int16)
        np.cumsum(x,0,dtype=np.int16,out=c[1:])
        return (c[1:]-c[np.maximum(np.arange(1,len(c))-w,0)]).astype(F)
    prev=np.concatenate([idle[:1],idle[:-1]])
    stay=total(prev)
    ib=total(prev & ~idle)
    bi=total(~prev & idle)
    span=np.minimum(np.arange(len(idle),dtype=F)+1,32)[:,None,None]
    # Smoothed conditional switch probabilities. Two transitions to first
    # service, then at most one additional chance before expiry.
    a=(ib+1)/(stay+4)
    b=(bi+1.5)/(span-stay+3)
    p1=np.where(idle,1-a,b)
    p2=p1*(1-a)+(1-p1)*b
    opportunity=p2+(1-p2)*b
    idx=np.arange(len(idle))[:,None,None]
    run=idx-np.maximum.accumulate(np.where(idle!=prev,idx,0),0)+1
    return np.stack((idle,down,np.zeros_like(idle),np.minimum(run,32)/32,
                     total(idle,4)/4,total(idle)/32,(ib+bi)/32,
                     np.zeros_like(idle),opportunity),axis=-1).astype(F)


def generate(seed,n,name):
    """Separate streams avoid changes to the common random numbers as S changes."""
    total,s,r,fails=dimensions(name)
    roster=SCALES[total][0]
    a,b,c,d,e,f=[np.random.default_rng(x) for x in np.random.SeedSequence(seed).spawn(6)]
    # A connected ring of overlapping neighborhoods. In the active-load sweep
    # only a prefix of a randomly permuted roster sends traffic; no new nodes.
    slots=(np.arange(roster)*r)//roster
    home=(slots[a.random((n,roster)).argsort(1)]+a.integers(r,size=(n,1)))%r
    links=(home[:,:,None]+np.arange(-2,3))%r
    quality=a.uniform(.85,.97,(n,roster,K)).astype(F)
    quality[:,:,2]=.99
    prr=quality[:,:s].copy()
    first=a.integers(s,size=n)
    victim=b.random((n,r)).argsort(1)[:,:fails]
    if name=='cluster':
        victim=(victim[:,:1]+np.arange(fails))%r
    size=b.integers(4,13,n)
    onset=np.full(n,GAP)
    if name=='train':onset=b.integers(12,34,n)
    t=np.arange(-PRE,W+2)[:,None]
    active=(t>=onset)&(t<onset+size)
    hit=np.zeros((n,r),bool)
    hit[np.arange(n)[:,None],victim]=True
    down=active[...,None]&hit
    fast=c.random((n,r)).argsort(1)<r//2
    p=np.where(fast,.20,.04)
    u=c.random(down.shape,dtype=F)
    idle=np.empty_like(down)
    idle[0]=u[0]<.75
    for j in range(1,len(u)):
        idle[j]=idle[j-1]^(u[j]<np.where(idle[j-1],p,3*p))
    priority=d.random((W,n,roster)).argsort(2)[:,:,:s].astype(np.int8)
    access=e.random((W,n,roster,K),dtype=F)[:,:,:s]<prr
    control=(f.random((W,n,s,r),dtype=F)>=.15 if name=='loss15'
             else np.ones((W,n,1,r),bool))
    return Trace(name,links[:,:s],prr,home[:,:s],first,victim,onset,size,idle,down,
                 control,access,priority,counters(idle,down))


def serve(pending,actions,admitted,available,priority):
    """Arrival at v=u+1. Old work has priority, expires if still unserved.
    Result is (successful old and new source masks, next waiting source IDs).
    """
    n,s=actions.shape
    busy=pending>=0
    old_hit=np.zeros((n,s),bool)
    i,j=np.nonzero(busy&available)
    old_hit[i,pending[i,j]]=True
    # rank of each new arrival is the number of higher-priority contenders.
    # Find first and second winner per relay, without any s-by-s tensor.
    rows=np.arange(n)[:,None]
    top=np.full_like(pending,127)
    np.minimum.at(top,(rows,actions),np.where(admitted,priority,127))
    winner=admitted&(priority==top[rows,actions])
    top.fill(127)
    np.minimum.at(top,(rows,actions),np.where(admitted&~winner,priority,127))
    runnerup=admitted&(priority==top[rows,actions])
    free=(available&~busy)[np.arange(n)[:,None],actions]
    new_hit=free & winner
    waits=np.where(free,runnerup,winner)
    nxt=np.full_like(pending,-1)
    i,j=np.nonzero(waits)
    nxt[i,actions[i,j]]=j
    return old_hit,new_hit,nxt


def metrics(route,delay):
    """Arrays [trial,source,dispatch], each trial weighted once."""
    n,s,_=route.shape
    # Last eligible dispatch is W-3. For W-3, a 3-slot arrival is too late.
    d=delay[:,:,GAP:W-2]
    arrival=np.arange(CAP-2)+d
    at=np.where((d>0)&(arrival<CAP),arrival,CAP)
    first=at.min(2)
    third=np.maximum(np.maximum(at[:,:,:-2],at[:,:,1:-1]),at[:,:,2:]).min(2)
    pct=100*(at<CAP).mean(2)
    a=route[:,:,GAP:W-2]
    # Fraction of all attempts in excess of the first arrival on each route.
    occupied=1+np.count_nonzero(np.diff(np.sort(a,axis=1),axis=1),axis=1)
    extra=100*(s-occupied).mean(1)/s
    wait=100*((d==3)&(arrival<CAP)).mean((1,2))
    return dict(stable=third.mean(1),first=first.mean(1),last=third.max(1),
                by8_pct=100*(third.max(1)<=8),capped_pct=100*(third==CAP).mean(1),
                loss_pct=100-pct.mean(1),excess_pct=extra,wait_pct=wait,
                spread_pct=pct.max(1)-pct.min(1),worst_loss_pct=100-pct.min(1),
                switches=(a[:,:,1:]!=a[:,:,:-1]).sum(2).mean(1)),third
