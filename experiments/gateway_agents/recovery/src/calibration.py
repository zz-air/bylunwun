"""Fit two local lookup tables from the same simulated trajectories used for replay."""
import numpy as np
from world import F,T,generate,counters
NBIN=33


def calibrate(seed,blocks=40,parallel=64):
    # Each table targets the actual arrival at the forwarding gateway (lag 2).
    hist=np.zeros((2,2*NBIN))
    outage=np.zeros((2,NBIN))
    for j in range(blocks):
        tr=generate(seed*1000+j,parallel,'train')
        switch,run=counters(tr)
        # Skip the partial 32-slot history during warmup.
        code=tr.idle[31:T].astype(int)*NBIN+switch[31:T]
        hist[0]+=np.bincount(code.ravel(),weights=tr.idle[33:].ravel(),minlength=2*NBIN)
        hist[1]+=np.bincount(code.ravel(),minlength=2*NBIN)
        mask=tr.down[:T]
        bucket=run[:T][mask]
        outage[0]+=np.bincount(bucket,weights=(~tr.down[2:])[mask],minlength=NBIN)
        outage[1]+=np.bincount(bucket,minlength=NBIN)
    q=((hist[0]+3)/(hist[1]+4)).astype(F).reshape(2,NBIN)
    release=((outage[0]+1)/(outage[1]+2)).astype(F)
    release[0]=1.
    return dict(_idle=q,_release=release)


def enrich(x,tables):
    """Pointwise on received summaries, never on the simulated failure schedule."""
    known=x[...,8]>.5
    load=(x[...,0]>.5).astype(int)
    switch=np.rint(x[...,6]*32).astype(int)
    # Absent a new notice, assume the reported outage has continued to the
    # most recent possible observation time. This assumption may fail under loss.
    duration=np.clip(np.rint((x[...,2]+x[...,7])*32).astype(int)-1,1,32)
    p_idle=tables['_idle'][load,switch]
    p_up=np.where(x[...,1]>.5,tables['_release'][duration],1.)
    return np.where(known,p_idle*p_up,.5).astype(F)
