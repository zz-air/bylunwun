"""Common interaction loop for training, evaluation and ablations."""
from dataclasses import dataclass, replace
from calibration import calibrate,enrich
import numpy as np
from world import (F, W, T, PAYLOAD, D, Receipts, channel, generate, score, EXPIRE)
from networks import (H, LR, GAMMA, Learner, forward, argmax)


@dataclass(frozen=True)
class Policy:
    kind: str='dqn'
    messages: str='event'
    period: int=12
    ttl: int=EXPIRE
    history: bool=True
    ec: float=0.
    streak: float=.25
    lr: float=LR
    gamma: float=GAMMA
    table: bool=False
    from_start: bool=False
    compact: int=0
    weight: float=1.


FULL=Policy(table=True,from_start=True,compact=4,weight=.05)
GRAPH=Policy('graph','full',ec=1.,ttl=0)
LEARN={
    'ours':FULL,
    'dqn':Policy(messages='periodic',period=4,ttl=0),
    'drama':GRAPH,
    'graph_guard':replace(GRAPH,ttl=4,from_start=True),
    'no_event':replace(FULL,messages='periodic',period=4),
    'no_mask':replace(FULL,ttl=0),
    'no_history':replace(FULL,history=False),
    'no_table':Policy(from_start=True),
    'no_streak':replace(FULL,streak=0.),
    'repeat':replace(FULL,messages='repeated'),
}
RULE={
    'fixed':Policy('rule','off',ttl=0),
    'same_rule':Policy('rule',from_start=True),
    'full_rule':Policy('rule','full',from_start=True),
    'table_rule':replace(FULL,kind='rule'),
    'zoo':Policy('probe','full',period=1,ttl=0),
}
ALL={**RULE,**LEARN}
BLOCKS, PARALLEL = 40,64


def probes(tr,period):
    """ZooRoute mechanism at gateway scale. A probe is a local service check.
    The result costs just one report hop to A; no extra full RTT is imposed.
    Sample on the schedule, confirm any bad sample next slot. Keep a rolling
    five-sample window and rank by duration of uninterrupted positive results.
    """
    n=tr.n
    success=tr.service
    alive=~tr.silent
    streak=np.zeros((n,2),int)
    unhealthy=np.zeros((n,2),bool)
    previous=np.zeros((n,2),bool)
    trials=np.zeros((n,2,5),bool)
    health=np.empty((T,n,2),bool)
    duration=np.empty((T,n,2),int)
    sent=np.empty((T,n,2),bool)
    for t in range(T):
        due=(t%period==0) | previous
        sent[t]=due & alive[t]
        # For a scheduled test a missing reply is a failure indication.
        bad=~success[t] | ~tr.control_ok[t]
        trials[:,:,1:]=np.where(due[:,:,None],trials[:,:,:-1],trials[:,:,1:])
        trials[:,:,0]=np.where(due,bad,trials[:,:,0])
        unhealthy=np.where(due,(bad & previous) | (trials.sum(2)>=3),unhealthy)
        streak=np.where(due & bad,0,streak+1)
        previous=bad & due
        health[t]=~unhealthy
        duration[t]=streak
    return tr.take(health,-1),tr.take(duration,-1),sent.sum((0,2))


def run(tr,cfg,p=None,train=None,eps=0.,rng=None,detail=False):
    """A dispatches at u=f1+t, informed only by previously arrived messages."""
    n=tr.n
    idx=np.arange(n)
    pref=tr.fallback.copy()
    if cfg.kind=='probe':
        health,unbroken,signals=probes(tr,cfg.period)
        payload=signals   # one byte per result
    else:
        c=channel(tr,cfg.messages,cfg.period)
        signals=c.count
        payload=signals*(H*4 if cfg.kind=='graph' else PAYLOAD)
        valid=c.valid(cfg.ttl,cfg.from_start)
        if cfg.table:
            if cfg.history:
                prob=enrich(c.seen,p)
            else:
                # Suppress the 32-slot counts, interruption age estimator and EMA.
                prob=c.seen[...,0]*(1-c.seen[...,1])
    y=tr.take(tr.service,+1)
    ack=Receipts(n)
    actions=np.empty((W,n),np.int8)
    hits=np.empty((W,n),bool)
    log=[]
    prev=None
    loss=gain=0.
    for t in range(W):
        receipt=ack.receive(t)
        if cfg.kind=='probe':
            ok=health[t]
            # Prefer healthy paths, then longer clean history; hold incumbent if healthy.
            rank=ok*(T+1)+unbroken[t]
            best=rank.argmax(1)
            tie=rank[:,0]==rank[:,1]
            change=(~ok[idx,pref] | (t==0)) & ~tie
            chosen=np.where(change,best,pref)
        elif cfg.kind=='rule':
            if receipt is not None:
                a,b=receipt
                pref=np.where((pref==a)&~b,1-pref,pref)
            # Ties keep the ACK preference, no privileged observations.
            val=valid[t]*2. + (prob[t] if cfg.table else c.seen[t,:,:,0]*(1-c.seen[t,:,:,1]))
            chosen=np.where(val[:,0]==val[:,1],pref,val.argmax(1))
        else:
            obs=ack.view(c.seen[t],cfg.history)
            if cfg.table:
                obs[...,13]=prob[t]
                # P(usable on arrival), report age, delayed ACK, ACK moving average.
                obs=obs[..., [13,7,9,10]].copy()
                obs[...,1:]*=cfg.weight
            q=forward(p,obs)
            chosen=argmax(q,valid[t])
            if train is not None:
                alt=rng.integers(2,size=n)
                explore=(rng.random(n)<eps)&valid[t,idx,alt]
                chosen=np.where(explore,alt,chosen)
            if detail is True:
                log.append((obs.copy(),valid[t].copy(),q.copy()))
        actions[t]=chosen
        pref=chosen.copy()
        hit=y[t,idx,chosen]
        hits[t]=hit
        ack.record(t,chosen,hit)
        if train is not None:
            # Delayed outcome is an offline label, not a feature for the next action.
            reward=hit.astype(F)-1
            if t>=2:
                reward-=cfg.streak*(~(hit & hits[t-1] & hits[t-2]))
            gain+=float(reward.mean())
            # In this fixed two-hop graph all paths have equal nominal length.
            # A one-unit proxy cost is incurred by a busy or blocked forwarding slot.
            cost=c.seen[t,idx,chosen,0]*(1-c.seen[t,idx,chosen,1])-1
            if prev is not None:
                train.push(*prev[:3],obs,valid[t],False,prev[3])
            prev=(obs,chosen,reward,cost)
            if t==W-1:
                train.push(obs,chosen,reward,obs,valid[t],True,cost)
            loss+=train.step()
    if train is not None:
        return (loss/W,gain/W,100*hits.mean(),signals.mean())
    stats=score(hits,actions,tr.gap,signals,signals,payload)
    if detail:
        return stats,hits,actions,log
    return stats


def fit(seed,cfg,blocks=BLOCKS,check=None,steps=PARALLEL):
    if cfg.kind not in ('dqn','graph'):
        raise ValueError(cfg)
    learner=Learner(np.random.default_rng(200000+seed),cfg.kind=='graph',
                    cfg.ec,cfg.lr,cfg.gamma,cfg.compact or D)
    if cfg.table and cfg.history:
        learner.p.update(calibrate(seed,blocks,steps))
    rng=np.random.default_rng(100000+seed)
    history=[]
    for j in range(blocks):
        # Seed streams for environments, exploration and replay are disjoint.
        tr=generate(seed*1000+j,steps,'train')
        eps=max(.04,.90*(1-j/(.75*blocks)))
        loss,gain,service,num=run(tr,cfg,learner.p,learner,eps,rng)
        row=dict(block=j+1,epsilon=eps,loss=loss,reward=gain,delivery=service,signals=num)
        if check is not None and (j==0 or (j+1)%4==0 or j+1==blocks):
            x=run(check,cfg,learner.p)
            row.update(val_stable=float(x['stable'].mean()),val_loss_pct=float(x['loss_pct'].mean()))
        history.append(row)
    return learner.p,history
