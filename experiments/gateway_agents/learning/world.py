"""No lamps or intra-zone paths. A -> C/D -> B. One slot per hop, ACK via the relay."""
from dataclasses import dataclass
import numpy as np

F = np.float32
T, OUTAGE = 144, 64
D_GATE, D_PICK = 10, 10
LAMBDA = .06
SETTINGS = ('slow','fast','mixed','switch','loss','four_relays')


@dataclass
class Trial:
    # Sequence length T+2 allows look-ahead only for calculating outcomes, NOT for observations.
    state: np.ndarray
    report_ok: np.ndarray
    start: np.ndarray
    fallback: np.ndarray
    gate_history: np.ndarray

    @property
    def n(self):
        return len(self.start)

    @property
    def k(self):
        return self.state.shape[2]


def history(x):
    """Causal summaries over own local observations. No regime label or future state."""
    y = x.astype(F)
    transitions = np.zeros_like(y)
    transitions[1:] = x[1:] != x[:-1]
    def avg(z,w):
        c = np.concatenate((np.zeros_like(z[:1]),np.cumsum(z,axis=0)),axis=0)
        t = np.arange(1,len(z)+1)
        return ((c[1:] - c[np.maximum(0,t-w)])/np.minimum(w,t)[:,None,None]).astype(F)
    return np.stack([avg(y,4),avg(y,16),avg(transitions,4),avg(transitions,16),
                     transitions],axis=-1)


def generate(seed, n, kind, slots=T):
    """The two chains share stationary availability .75 but differ in persistence."""
    rng = np.random.default_rng(seed)
    k = 4 if kind == 'four_relays' else 2
    if kind not in SETTINGS and kind != "train":
        raise ValueError(kind)
    if kind == 'train':
        # Independently mix slow and fast peers. Neither switching nor loss is seen in training.
        fast = rng.integers(2,size=(n,k)).astype(bool)
    elif kind in ('slow','fast'):
        fast = np.full((n,k),kind=='fast')
    else:
        fast = (np.arange(k)[None,:] + rng.integers(2,size=(n,1))) % 2 == 1
    start = rng.integers(32,48,size=n)
    fallback = rng.integers(k,size=n)
    uniform = rng.random((slots+2,n,k))
    status = np.empty_like(uniform,dtype=bool)
    status[0] = uniform[0] < .75
    for t in range(1,slots+2):
        if kind=='switch' and t % 16 == 0:
            fast = ~fast
        prob = np.where(fast,.20,.04) * np.where(status[t-1],1.,3.)
        status[t] = status[t-1] ^ (uniform[t]<prob)
    report_ok = rng.random((slots+2,n,k)) >= (.15 if kind=='loss' else 0.)
    return Trial(status,report_ok,start,fallback,history(status))


class Cache:
    """Local (transmitted) and remote (successfully received) records are separate."""
    def __init__(self,n,k):
        self.last = np.zeros((n,k), F)  # 0 unknown, +/- 1 available / busy
        self.age = np.full((n,k),32,F)

    def next(self,bits,mask):
        return np.where(mask,bits,self.last), np.where(mask,F(1),np.minimum(self.age+1,32))

    def update(self,bits,mask):
        self.last,self.age = self.next(bits,mask)


def relay_view(x,stats,prev,age,ablate=False):
    # x already encodes +/-1. Each peer sees its OWN row only.
    z = np.zeros((*x.shape,D_GATE),F)
    z[...,0] = x
    z[...,1] = prev
    z[...,2] = np.minimum(age,16)/16
    z[...,3] = x!=prev
    z[...,4] = prev==0
    if not ablate:
        z[...,5:] = stats
    return z


class Acks:
    """Outcome of an action at A is disclosed to A exactly four slots later."""
    def __init__(self,n,k):
        self.v = np.zeros((n,k),F)
        self.age = np.full((n,k),32,F)
        self.avg = np.zeros((n,k),F)
        self.known = np.zeros((n,k),F)
        self.pending = [None]*4
        self.idx = np.arange(n)

    def receive(self,t):
        self.age = np.minimum(self.age+1,32)
        item = self.pending[t%4]
        self.pending[t%4] = None
        if item is None:
            return
        action, success, active = item
        i = self.idx[active]
        j = action[active]
        r = success[active].astype(F)*2-1
        self.v[i,j], self.age[i,j] = r,0
        self.avg[i,j] = .6*self.avg[i,j] + .4*r
        self.known[i,j] = 1

    def record(self,t,action,success,active):
        self.pending[t%4] = (action.copy(),success.copy(),active.copy())


def selector_view(last,age,ack,ablate=False):
    z = np.zeros((*last.shape,D_PICK),F)
    z[...,0] = last
    z[...,1] = last!=0
    z[...,2] = age==1
    z[...,3] = np.minimum(age,16)/16
    z[...,4] = last * (age<=4)
    z[...,5] = ack.v
    z[...,6] = ack.known
    z[...,7] = np.minimum(ack.age,16)/16
    z[...,8] = ack.avg
    z[...,9] = ack.v * (ack.age<=3)
    if ablate:
        z[...,2:5] = 0
        z[...,7:] = 0
    return z
