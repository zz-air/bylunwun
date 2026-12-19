"""Small dueling double-Q networks and additive team value learning, using NumPy."""
import numpy as np

WIDTH = 24
TARGET = 100
LR = .0015
F = np.float32


def init(rng, dim, relay):
    p = {}
    for i,(a,b) in enumerate(((dim,WIDTH),(WIDTH,WIDTH),(WIDTH,3 if relay else 2))):
        p[f'w{i}'] = rng.normal(0, np.sqrt(2/a) if i<2 else .06,(a,b)).astype(F)
        p[f'b{i}'] = np.zeros(b, F)
    return p


def qvalues(p, x, relay, cache=False):
    """x is [batch, peers, features]. The selector scores each peer equivariantly.
    Relay policies do not pool across peers. Each one has actions silent/send.
    """
    a = x.reshape(-1, x.shape[-1])
    h1 = np.maximum(0, a @ p['w0'] + p['b0'])
    h2 = np.maximum(0, h1 @ p['w1'] + p['b1'])
    z = (h2 @ p['w2'] + p['b2']).reshape(*x.shape[:-1], -1)
    if relay:
        q = z[..., :1] + z[..., 1:] - z[..., 1:].mean(-1,keepdims=True)
    else:
        v, adv = z[..., 0], z[..., 1]
        q = v.mean(-1,keepdims=True) + adv - adv.mean(-1,keepdims=True)
    return (q, (a,h1,h2)) if cache else q


def action_value(q, action, relay):
    selected = np.take_along_axis(q,action[...,None],axis=-1)[...,0]
    return selected.sum(axis=1) if relay else selected


def gradients(p, x, actions, targets, relay):
    q,(a,u,v) = qvalues(p,x,relay,True)
    delta = action_value(q,actions,relay)-targets
    clipped = np.clip(delta,-1,1)
    loss = float((clipped*(delta-.5*clipped)).mean())
    d = clipped/len(delta)
    k = x.shape[1]
    if relay:
        dz = np.empty((len(x)*k,3),q.dtype)
        rep = np.repeat(d,k)
        dz[:,0] = rep
        dz[:,1:] = -rep[:,None]/2
        dz[np.arange(len(dz)),1+actions.reshape(-1)] += rep
    else:
        dz = np.empty((len(x),k,2),q.dtype)
        dz[:,:,0] = d[:,None]/k
        dz[:,:,1] = -d[:,None]/k
        dz[np.arange(len(x)),actions,1] += d
        dz = dz.reshape(-1,2)
    dv = (dz @ p['w2'].T)*(v>0)
    du = (dv @ p['w1'].T)*(u>0)
    return loss, dict(w0=a.T @ du,b0=du.sum(0),w1=u.T @ dv,b1=dv.sum(0),
                      w2=v.T @ dz,b2=dz.sum(0))


class Learner:
    def __init__(self, rng, dim, relay, size=32768):
        self.rng,self.relay,self.size = rng,relay,size
        self.p = init(rng,dim,relay)
        self.fixed = {k:v.copy() for k,v in self.p.items()}
        self.m = {k:np.zeros_like(v) for k,v in self.p.items()}
        self.s = {k:np.zeros_like(v) for k,v in self.p.items()}
        self.x = np.empty((size,2,dim),F)
        self.xn = np.empty_like(self.x)
        self.action = np.empty((size,2) if relay else size,np.int16)
        self.gain = np.empty(size,F)
        self.disc = np.empty(size,F)
        self.count = self.updates = 0

    def push(self,x,a,r,xn,gamma):
        idx = np.arange(self.count,self.count+len(x)) % self.size
        self.x[idx],self.action[idx],self.gain[idx] = x,a,r
        self.xn[idx], self.disc[idx] = xn,gamma
        self.count += len(x)

    def step(self,batch=96):
        if self.count<768:
            return 0.
        idx = self.rng.integers(min(self.count,self.size),size=batch)
        xn = self.xn[idx]
        best = qvalues(self.p,xn,self.relay).argmax(-1)
        v = action_value(qvalues(self.fixed,xn,self.relay),best,self.relay)
        target = self.gain[idx] + self.disc[idx]*v
        loss, grad = gradients(self.p,self.x[idx],self.action[idx],target,self.relay)
        self.updates += 1
        rate = LR*np.sqrt(1-.999**self.updates)/(1-.9**self.updates)
        for k,v in self.p.items():
            g = grad[k]
            self.m[k] = .9*self.m[k] + .1*g
            self.s[k] = .999*self.s[k] + .001*g*g
            v -= rate*self.m[k]/(np.sqrt(self.s[k])+1e-8)
        if self.updates % TARGET == 0:
            self.fixed = {k:v.copy() for k,v in self.p.items()}
        if not np.isfinite(loss):
            raise ValueError('nonfinite loss')
        return loss
