"""Ordinary DQN and a gateway adaptation of DRAMA, with explicit NumPy gradients.

The DRAMA communication graph is a star (A with C,D). B terminates packets.
All computations are batched. No latent environment state is passed to a model.
"""
import numpy as np
from world import F, D

H, WIDTH = 16,32
LR, BATCH, REPLAY, GAMMA, TAU = .0015,128,32768,.45,.02


def initialize(rng,graph,dim=D):
    p={}
    def block(name,d,h,scale=None):
        s = np.sqrt(2/d) if scale is None else scale
        p[name] = rng.normal(0,s,(d,h)).astype(F)
        p[name+'b'] = np.zeros(h,F)
    if graph:
        block('enc',D+1,H)
        for k in ('query','key','val'):
            block(k,H,H,1/np.sqrt(H))
        block('msg',H,H)
    # Each candidate is evaluated with the same two-layer scalar Q(s, action).
    # Scoring both ordered candidate pairs gives the two discrete action values.
    block('x',4*H+D-7 if graph else 2*dim,WIDTH)
    block('y',WIDTH,WIDTH)
    block('out',WIDTH,1,.06)
    return p


def linear(p,name,x):
    return x@p[name]+p[name+'b']


def propagate(p,g,name,x,dy):
    d = dy.reshape(-1,dy.shape[-1])
    g[name] = x.reshape(-1,x.shape[-1]).T @ d
    g[name+'b'] = d.sum(0)
    return dy @ p[name].T


def communicate(p,x):
    """One synchronous round. Relay messages encode the last delivered local report.
    Feedback and packet age are attributes visible at A, never inputs at the relay.
    Equations 2-5 of Zhang et al. on the three-node decision star.
    """
    n=len(x)
    node = np.zeros((n,3,D+1),x.dtype)
    node[:,0,-1] = 1
    node[:,0,9:D] = x[:,:,9:D].mean(1)
    node[:,1:,:7] = x[:,:,:7]
    h = np.maximum(0,linear(p,'enc',node))
    # C,D each have a single control neighbor A, so their attention weight is 1.
    q = linear(p,'query',h[:,0])
    k = linear(p,'key',h[:,1:])
    v = linear(p,'val',h)
    logits = (q[:,None,:]*k).sum(-1)/(H**.5)
    a=np.exp(logits-logits.max(1,keepdims=True))
    a/=a.sum(1,keepdims=True)
    pooled = np.empty_like(v)
    pooled[:,0]=(a[...,None]*v[:,1:]).sum(1)
    pooled[:,1:]=v[:,:1]
    m = np.maximum(0,linear(p,'msg',pooled))
    f = np.concatenate((h,m),axis=-1)
    features = np.concatenate((np.broadcast_to(f[:,:1],f[:,1:].shape),f[:,1:],x[:,:,7:]),axis=-1)
    return features,(node,h,q,k,v,a,pooled,m)


def back_graph(p,g,tape,df):
    node,h,q,k,v,a,pooled,m=tape
    grad=np.empty((len(df),3,2*H),dtype=df.dtype)
    grad[:,0]=df[:,:,:2*H].sum(1)
    grad[:,1:]=df[:,:,2*H:4*H]
    dh=grad[:,:,:H].copy()
    dp=propagate(p,g,'msg',pooled,grad[:,:,H:]*(m>0))
    dv=np.empty_like(v)
    dv[:,0]=dp[:,1:].sum(1)
    dv[:,1:]=a[...,None]*dp[:,:1]
    da=(dp[:,:1]*v[:,1:]).sum(-1)
    dl=a*(da-(a*da).sum(1,keepdims=True))/(H**.5)
    dq=(dl[...,None]*k).sum(1)
    dk=dl[...,None]*q[:,None,:]
    dh+=propagate(p,g,'val',h,dv)
    dh[:,0]+=propagate(p,g,'query',h[:,0],dq)
    dh[:,1:]+=propagate(p,g,'key',h[:,1:],dk)
    propagate(p,g,'enc',node,dh*(h>0))


def forward(p,obs,cache=False):
    if 'enc' in p:
        features,tape=communicate(p,obs)
    else:
        features=np.concatenate((obs,obs[:,::-1]),axis=-1)
        tape=None
    x=features.reshape(len(obs)*2,-1)
    y=np.maximum(0,linear(p,'x',x))
    z=np.maximum(0,linear(p,'y',y))
    q=linear(p,'out',z).reshape(len(obs),2)
    return (q,(x,y,z,tape)) if cache else q


def gradients(p,obs,actions,target,ec=None,alpha=0.):
    q,(x,y,z,tape)=forward(p,obs,True)
    n=len(q)
    ids=np.arange(n)
    pred=q[ids,actions]
    diff=pred-target
    loss=(diff**2).mean()
    if alpha:
        loss+=alpha*((pred-ec)**2).mean()
        diff=diff+alpha*(pred-ec)
    g={}
    d=np.zeros_like(q)
    d[ids,actions]=2*diff/n
    dz=propagate(p,g,'out',z,d.reshape(-1,1))
    dy=propagate(p,g,'y',y,dz*(z>0))
    dx=propagate(p,g,'x',x,dy*(y>0))
    if tape is not None:
        back_graph(p,g,tape,dx.reshape(n,2,-1))
    return float(loss),g


def argmax(q,valid):
    return np.where(valid,q,-np.inf).argmax(1)


class Learner:
    """DQN with uniform replay. A single target network both selects and scores."""
    def __init__(self,rng,graph,alpha=0.,lr=LR,gamma=GAMMA,dim=D):
        self.rng,self.alpha,self.gamma,self.lr=rng,alpha,gamma,lr
        self.p=initialize(rng,graph,dim)
        self.fixed={k:a.copy() for k,a in self.p.items()}
        self.m={k:np.zeros_like(a) for k,a in self.p.items()}
        self.s={k:np.zeros_like(a) for k,a in self.p.items()}
        self.state=np.empty((REPLAY,2,dim),F)
        self.next_state=np.empty_like(self.state)
        self.valid=np.empty((REPLAY,2),bool)
        self.act=np.empty(REPLAY,np.int8)
        self.reward,self.discount,self.cost=np.empty((3,REPLAY),F)
        self.count=self.updates=0

    def push(self,x,a,r,xn,vn,done,cost):
        b=np.arange(self.count,self.count+len(x))%REPLAY
        self.state[b],self.act[b],self.reward[b]=x,a,r
        self.next_state[b],self.valid[b]=xn,vn
        self.discount[b]=0. if done else self.gamma
        self.cost[b]=cost
        self.count+=len(x)

    def step(self):
        if self.count < BATCH*8:
            return 0.
        b=self.rng.integers(min(self.count,REPLAY),size=BATCH)
        nxt=forward(self.fixed,self.next_state[b])
        bootstrap=np.max(np.where(self.valid[b],nxt,-np.inf),axis=1)
        target=self.reward[b]+self.discount[b]*bootstrap
        loss,grad=gradients(self.p,self.state[b],self.act[b],target,self.cost[b],self.alpha)
        if not np.isfinite(loss):
            raise FloatingPointError(loss)
        self.updates+=1
        lr=self.lr*np.sqrt(1-.999**self.updates)/(1-.9**self.updates)
        for k,x in self.p.items():
            if k.startswith("_"):
                continue
            g=grad[k]
            self.m[k]=.9*self.m[k]+.1*g
            self.s[k]=.999*self.s[k]+.001*g*g
            x-=lr*self.m[k]/(np.sqrt(self.s[k])+1e-8)
            self.fixed[k]+=TAU*(x-self.fixed[k])
        return loss


def load(path):
    with np.load(path,allow_pickle=False) as f:
        return {k:f[k] for k in f.files}
