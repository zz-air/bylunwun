"""Centralised simulator training. At execution only the two local forward passes are needed."""
from dataclasses import dataclass
import numpy as np
from neural import Learner, qvalues
from world import F, Cache, Acks, D_GATE, D_PICK, LAMBDA, generate, relay_view, selector_view

BLOCKS, STEPS, BATCH_ENVS = 46, 64, 64
GAMMA_A, GAMMA_G = .4, .70
PATTERNS = np.array([[0,0],[1,0],[0,1],[1,1]],bool)


@dataclass(frozen=True)
class Config:
    sender: str = 'learn'
    history: bool = True
    cost: float = LAMBDA
    counterfactual: bool = True


VARIANTS = {
    'team': Config(),
    'no_history': Config(history=False),
    'no_cost': Config(cost=0.),
    'vdn': Config(counterfactual=False),
    'ddqn_ack': Config(sender='off'),
    'ddqn_periodic': Config(sender='periodic'),
    'ddqn_change': Config(sender='change'),
    'ddqn_full': Config(sender='full'),
}


def fixed_sender(name,t,bits,prev):
    if name=='change':
        return bits!=prev
    if name=='periodic':
        return np.full(bits.shape,t%4==0,bool)
    if name=='full':
        return np.ones(bits.shape,bool)
    if name=='off':
        return np.zeros(bits.shape,bool)
    raise ValueError(name)


def choose(q,eps,rng):
    greedy = q.argmax(-1)
    return np.where(rng.random(greedy.shape)<eps,rng.integers(q.shape[-1],size=greedy.shape),greedy)


def train(seed,variant='team',blocks=BLOCKS,verbose=False):
    cfg = VARIANTS[variant]
    rng = np.random.default_rng(seed)
    select = Learner(np.random.default_rng(seed+100000),D_PICK,False)
    gate = Learner(np.random.default_rng(seed+200000),D_GATE,True)
    train_gate = cfg.sender=='learn'
    trace = []
    n = BATCH_ENVS
    idx, active = np.arange(n), np.ones(n,bool)
    for block in range(blocks):
        # Independent RNGs make the external traffic identical for all ablations.
        tr = generate(seed*1000+block,n,'train',STEPS)
        history = not cfg.history
        local, remote = Cache(n,2), Cache(n,2)
        ack = Acks(n,2)
        a_loss = g_loss = delivered = reports = 0.
        eps = max(.04,.85*(1-block/(.75*blocks)))
        pending = None
        for t in range(STEPS):
            # t is the relay's announcement slot; A chooses at t+1. Service at t+2.
            bits = tr.state[t].astype(F)*2-1
            ack.receive(t)
            g = relay_view(bits,tr.gate_history[t],local.last,local.age,history)
            sampled = choose(qvalues(gate.p,g,True),eps,rng).astype(bool)
            if train_gate:
                # Warm-start by showing both communicating and uncommunicative senders.
                if block < 5:
                    sampled = np.where(rng.random((n,1))<.6,bits!=local.last,sampled)
                send = sampled
            else:
                send = fixed_sender(cfg.sender,t,bits,local.last)
            if train_gate and cfg.counterfactual:
                # Only train on alternatives: evaluate the same request with each
                # pair of binary report decisions. Future availability is a reward label.
                masks = np.broadcast_to(PATTERNS[:,None,:],(4,n,2))
                alt_last,alt_age = remote.next(bits,masks)
                alt_obs = selector_view(alt_last,alt_age,ack,history)
                alt_sel = qvalues(select.p,alt_obs,False).argmax(-1)
                alt_ok = tr.state[t+2,idx[None,:],alt_sel]
                alt_reward = alt_ok.astype(F)-1 - cfg.cost*masks.sum(-1)
                new_vals,new_ages = local.next(bits,masks)
                next_g = relay_view(np.broadcast_to(tr.state[t+1].astype(F)*2-1,(4,n,2)),
                                    tr.gate_history[t+1],new_vals,new_ages,history)
                gate.push(np.broadcast_to(g,(4,*g.shape)).reshape(-1,2,D_GATE),masks.reshape(-1,2),
                          alt_reward.reshape(-1),next_g.reshape(-1,2,D_GATE),
                          GAMMA_G if t<STEPS-1 else 0.)
            local.update(bits,send)
            remote.update(bits,send)
            z = selector_view(remote.last,remote.age,ack,history)
            action = choose(qvalues(select.p,z,False),eps,rng)
            ok = tr.state[t+2,idx,action]
            ack.record(t,action,ok,active)
            reward = ok.astype(F)-1
            if pending is not None:
                select.push(*pending,z,GAMMA_A)
            pending = (z,action,reward)
            if t==STEPS-1:
                select.push(*pending,z,0.)
            if train_gate and not cfg.counterfactual:
                next_g = relay_view(tr.state[t+1].astype(F)*2-1,tr.gate_history[t+1],
                                    local.last,local.age,history)
                gate.push(g,send,reward-cfg.cost*send.sum(-1),next_g,
                          GAMMA_G if t<STEPS-1 else 0.)
            a_loss += select.step()
            if train_gate:
                g_loss += gate.step()
            delivered += int(ok.sum())
            reports += int(send.sum())
        trace.append(dict(seed=seed,variant=variant,block=block+1,epsilon=eps,
                          service_pct=100*delivered/(STEPS*n),messages_per_slot=reports/(STEPS*n),
                          selector_loss=a_loss/STEPS,gate_loss=g_loss/STEPS if train_gate else ''))
        if verbose and (block+1)%10==0:
            print(trace[-1],flush=True)
    return (select.p, gate.p if train_gate else None),trace


def save_model(path,model):
    p,g = model
    params = {'A_'+k:v for k,v in p.items()}
    if g is not None:
        params.update({'relay_'+k:v for k,v in g.items()})
    np.savez_compressed(path,**params)


def load_model(path):
    with np.load(path,allow_pickle=False) as data:
        a = {k[2:]:data[k] for k in data if k.startswith('A_')}
        r = {k[6:]:data[k] for k in data if k.startswith('relay_')}
    return a,r or None
