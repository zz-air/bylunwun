"""Four gateways, no within-area network. Time-major arrays. The simulator stores
future states for scoring only. The only policy inputs are reports and expired ACKs.
"""
from dataclasses import dataclass
import numpy as np

F = np.float32
T, W, GAP = 144, 64, 24
SCENES = ('double','single','sustained','silent','loss15','loss30','slow','fast')
# A status report contains two flags, one run length, and 4 local counters.
# Since the reference and test kernels are deterministic, packets need no wall clock.
PAYLOAD, LOCAL, D = 6, 9, 14
EXPIRE = 4


@dataclass
class Trial:
    kind: str
    start: np.ndarray                 # [N], direct link outage start
    victim: np.ndarray                # [N], pre-drawn, independent of routing policy
    length: np.ndarray                # [N], secondary outage duration
    fast: np.ndarray                  # [N,2], hidden, never fed to a policy
    idle: np.ndarray                  # [T+2,N,2], no interfering load
    down: np.ndarray                  # [T+2,N,2], forced interruption
    control_ok: np.ndarray            # [T+2,N,2], successful report channel
    fallback: np.ndarray              # [N], initial priority
    @property
    def n(self):
        return self.start.size

    @property
    def gap(self):
        return 0 if self.kind == 'single' else GAP

    @property
    def service(self):
        return self.idle & ~self.down

    @property
    def silent(self):
        return self.down if self.kind=='silent' else np.zeros_like(self.down)

    def take(self, a, shift):
        """Select the W transmissions starting at user-selected offset."""
        times = self.start[None,:] + np.arange(W)[:,None] + shift
        return a[times,np.arange(self.n)]


def generate(seed,n,kind):
    if kind not in (*SCENES,'train'):
        raise ValueError(kind)
    r = np.random.default_rng(seed)
    start = r.integers(32,48,n)
    fallback = r.integers(2,size=n)
    target = r.integers(2,size=n)
    size = r.integers(4,13,n)
    fast = (np.arange(2)[None,:] == r.integers(2,size=(n,1)))
    if kind=='train':
        # Randomize the onset during training. Do not reveal the clock to a network.
        gap = r.integers(12,34,n)
        size = r.integers(4,13,n)
        case = r.random(n)
        size = np.where(case < .16,0,np.where(case>.9,W-gap,size))
        same = r.random(n) < .4
        fast[same,1] = fast[same,0]
        p_loss = r.choice([0.,0.,0.,.1],size=(1,n,1))
    else:
        gap = GAP
        p_loss = dict(loss15=.15,loss30=.30).get(kind,0.)
        if kind=='single':
            size.fill(0)
        if kind=='sustained':
            size.fill(W-GAP)
        if kind in ('slow','fast'):
            fast.fill(kind=='fast')
    uniform = r.random((T+2,n,2))
    ready = np.empty_like(uniform,dtype=bool)
    ready[0] = uniform[0] < .75
    off = np.where(fast,.20,.04)
    for t in range(1,T+2):
        ready[t] = ready[t-1] ^ (uniform[t] < np.where(ready[t-1],off,3*off))
    age = np.arange(T+2)[:,None]-start[None,:]-gap
    down = ((age>=0)&(age<size))[...,None] & (np.arange(2)==target[:,None])
    control = r.random(ready.shape)>=p_loss
    if kind=='silent':
        # Silent failure: affected gateway cannot send withdrawal or respond.
        control &= ~down
    return Trial(kind,start,target,size,fast,ready,down,control,fallback)


def counters(tr):
    flip = np.zeros_like(tr.idle)
    flip[1:] = tr.idle[1:]!=tr.idle[:-1]
    t = np.arange(len(flip))[:,None,None]
    c = np.concatenate([np.zeros_like(flip[:1],np.int16),np.cumsum(flip,0,dtype=np.int16)])
    switches = c[1:]-c[np.maximum(np.arange(1,len(c))-32,0)]
    change = flip & ~tr.down
    change[1:] |= tr.down[1:]!=tr.down[:-1]
    change[0] = True
    run = t - np.maximum.accumulate(np.where(change,t,0),axis=0) + 1
    return switches,np.minimum(run,32)


def local_status(tr):
    """Load and B-link status are observed separately by each local gateway."""
    y = tr.idle
    flip = np.zeros_like(y)
    flip[1:] = y[1:]!=y[:-1]
    change = flip.copy()
    change[1:] |= tr.down[1:]!=tr.down[:-1]
    change[0] = True
    _,run = counters(tr)
    def avg(x,n):
        s = np.concatenate([np.zeros_like(x[:1],F),x.cumsum(0,dtype=F)])
        k = np.arange(len(y))+1
        return (s[1:]-s[np.maximum(k-n,0)])/np.minimum(k,n)[:,None,None]
    # 7 fields, encoded in 6 bytes (two flags in the first byte).
    local = np.stack((y,tr.down,np.minimum(run,32)/32,avg(y,4),avg(y,32),
                      avg(flip,4),avg(flip,32)),axis=-1).astype(F)
    return local,change


@dataclass
class Channel:
    seen: np.ndarray          # [W,n,2,9], at A, includes age and known bits
    count: np.ndarray         # reports sent over the whole T slots
    drops: np.ndarray
    active_count: np.ndarray
    def valid(self,ttl,from_start=False):
        """Temporarily exclude hard failures. All actions remain possible on a tie."""
        age = self.seen[...,7]*32
        if from_start:
            age = age + np.maximum(0,self.seen[...,2]*32-1)
        blocked = (self.seen[...,1]>.5) & (age<=ttl) & (self.seen[...,8]>.5)
        return ~blocked | blocked.all(axis=-1,keepdims=True)


def channel(tr,mode,period=4):
    # A receives a report at u only if it left the reporting gateway by u-1.
    local,change = local_status(tr)
    t = np.arange(T+2)[:,None,None]
    if mode in ('event','repeated'):
        # State transitions, a repeat of the initial withdrawal, and periodic refresh.
        rise = np.zeros_like(change)
        rise[1:] = tr.down[1:] & ~tr.down[:-1]
        repeat = np.zeros_like(change)
        repeat[1:] = rise[:-1] & tr.down[1:]
        if mode=='repeated':
            repeat[1:]=change[:-1]
        send = change | repeat | (t%period==0)
    elif mode=='periodic':
        send = np.broadcast_to(t%period==0,change.shape).copy()
    elif mode=='full':
        send = np.ones_like(change)
    elif mode=='off':
        send = np.zeros_like(change)
    else:
        raise ValueError(mode)
    send[tr.silent] = False
    send[T:] = False
    received = send & tr.control_ok
    stamp = np.maximum.accumulate(np.where(received,t,-1),axis=0)
    last = tr.take(stamp,-1)
    available = last>=0
    age = np.where(available,tr.start[None,:,None]+np.arange(W)[:,None,None]-last,32)
    n = tr.n
    seen = np.zeros((W,n,2,LOCAL),F)
    seen[...,:7] = local[np.maximum(last,0),np.arange(n)[:,None],np.arange(2)] * available[...,None]
    seen[...,7] = np.minimum(age,32)/32
    seen[...,8] = available
    return Channel(seen,send.sum((0,2)),(send&~received).sum((0,2)),tr.take(send,0).sum((0,2)))


class Receipts:
    """An ACK for frame k, or its timeout, becomes visible at k+4 only."""
    def __init__(self,n):
        self.n = n
        self.idx = np.arange(n)
        self.last = np.zeros((n,2),F)
        self.ema = np.zeros((n,2),F)
        self.age = np.full((n,2),16,F)
        self.pending = [None]*4
        self.prev = np.zeros((n,2),F)

    def receive(self,t):
        self.age = np.minimum(self.age+1,16)
        x = self.pending[t%4]
        self.pending[t%4] = None
        if x is not None:
            a,y = x
            i = self.idx
            signed = 2*y.astype(F)-1
            self.last[i,a],self.age[i,a] = signed,0
            self.ema[i,a] = .6*self.ema[i,a]+.4*signed
        return x

    def record(self,t,a,y):
        self.pending[t%4] = (a.copy(),y.copy())
        self.prev.fill(0)
        self.prev[self.idx,a] = 1

    def view(self,heard,history=True):
        x = np.empty((self.n,2,D),F)
        x[:,:,:LOCAL] = heard
        x[...,9] = self.last
        x[...,10] = self.ema
        x[...,11] = self.age/16
        x[...,12] = self.prev
        x[...,13] = (self.age<=2)*self.last
        if not history:
            x[...,2:7] = 0
            x[...,10:] = 0
        return x


def score(success,actions,gap,signals,ctrl_hops,payload):
    """Count only sequences born on or after the event and received before repair."""
    assert success.shape==actions.shape and success.shape[0]==W
    y = success[gap:W-2].T
    cap = W-gap
    k3 = y[:,2:] & y[:,1:-1] & y[:,:-2]
    first = np.where(y.any(1),y.argmax(1)+2,cap)
    stable = np.where(k3.any(1),k3.argmax(1)+4,cap)
    ack = T-W+2*success.sum(0)
    return dict(first=first,stable=stable,recover_pct=100*k3.any(1),
        by6_pct=100*(stable<=6),loss_pct=100*(1-y.mean(1)),
        whole_loss_pct=100*(1-success[:W-2].mean(0)),
        switches=(actions[1:]!=actions[:-1]).sum(0),updates=signals,
        ack_hops=ack,ctrl_hops=ctrl_hops+ack,signal_bytes=payload)
