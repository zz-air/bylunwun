"""Causality, mechanics and numerical checks. Run with python src/test_recovery.py."""
import unittest
from dataclasses import replace
import numpy as np
from world import (T,W,D,GAP,generate,channel,Receipts,score,local_status)
from networks import (initialize,forward,gradients,argmax,Learner)
from policies import run,ALL,Policy,probes
from calibration import calibrate,enrich


class Timing(unittest.TestCase):
    def test_report_arrival_and_scoring(self):
        tr=generate(1234,24,'double')
        tr.idle[:]=True
        c=channel(tr,'event',12)
        I=np.arange(tr.n)
        self.assertFalse(c.seen[GAP,I,tr.victim,1].any())
        self.assertTrue(c.seen[GAP+1,I,tr.victim,1].all())
        self.assertTrue(c.valid(4,True)[GAP].all())
        self.assertFalse(c.valid(4,True)[GAP+1,I,tr.victim].any())
        self.assertTrue(c.valid(4,True)[GAP+5,I,tr.victim].all())
        self.assertTrue((tr.take(tr.service,+1)[GAP-1,I,tr.victim]==False).all())

    def test_receipts(self):
        f=Receipts(2)
        f.receive(0)
        f.record(0,np.array([0,1]),np.array([True,False]))
        for j in range(1,4):
            self.assertIsNone(f.receive(j))
            self.assertTrue((f.last==0).all())
        f.receive(4)
        np.testing.assert_array_equal(f.last,[[1,0],[0,-1]])
        self.assertIsNone(f.receive(8))

    def test_outage_limits(self):
        y=np.zeros((W,5),bool)
        y[:GAP]=True
        y[GAP:GAP+3,0]=True
        y[GAP+1:GAP+4,1]=True
        y[W-5:W-2,2]=True
        y[-3:,3]=True
        z=np.zeros(5)
        m=score(y,np.zeros_like(y),GAP,z,z,z)
        np.testing.assert_array_equal(m['first'],[2,3,37,39,40])
        np.testing.assert_array_equal(m['stable'],[4,5,39,40,40])
        np.testing.assert_array_equal(m['recover_pct'],[100,100,100,0,0])
        self.assertAlmostEqual(m['loss_pct'][0],100*(1-3/38))

    def test_silence_and_load(self):
        a,b=(generate(32,90,s) for s in ('double','silent'))
        np.testing.assert_array_equal(a.idle,b.idle)
        np.testing.assert_array_equal(a.down,b.down)
        self.assertFalse(channel(b,'full').seen[GAP+1,:, :,1].any())
        self.assertTrue((channel(b,'full').count==T*2-b.length).all())
        self.assertTrue((channel(a,'periodic',4).count==72).all())
        self.assertTrue((channel(a,'off').count==0).all())
        self.assertFalse(channel(a,'off').seen[...,8].any())

    def test_scenario_pairing(self):
        a,b,c=(generate(102,128,k) for k in ('double','loss15','loss30'))
        for tr in b,c:
            for key in 'start victim length fast idle down fallback'.split():
                np.testing.assert_array_equal(getattr(a,key),getattr(tr,key))
        self.assertTrue((b.control_ok>=c.control_ok).all())
        self.assertTrue(a.control_ok.all())
        self.assertTrue(set(a.length)==set(range(4,13)))

    def test_probes_and_fallback(self):
        tr=generate(15,6,'single')
        tr.start.fill(35)
        tr.idle[:]=True
        tr.idle[39:41,:,0]=False
        health,_,sent=probes(tr,1)
        self.assertTrue(health[5,:,0].all())
        self.assertFalse(health[6,:,0].any())
        self.assertTrue(health[7,:,0].all())
        self.assertTrue((sent==T*2).all())
        tr.idle[[47,49,51],:,0]=False
        health,_,_=probes(tr,1)
        self.assertFalse(health[17,:,0].any())
        tr.fallback.fill(0)
        tr.idle[:,:,0]=False
        z,y,a,log=run(tr,ALL['fixed'],detail=True)
        self.assertFalse(a[:4].any())
        self.assertTrue(a[4:].all())
        self.assertTrue((z['first']==6).all())
        self.assertTrue((z['stable']==8).all())

    def test_future_perturbation(self):
        tr=generate(705,48,'double')
        u=tr.start+GAP+1
        later=np.arange(T+2)[:,None,None]>=u[None,:,None]
        changed=replace(tr,idle=tr.idle ^ later,down=tr.down ^ later,
                        control_ok=tr.control_ok ^ later)
        for mode in ('event','periodic','full','repeated'):
            x=channel(tr,mode).seen
            xp=channel(changed,mode).seen
            np.testing.assert_array_equal(x[:GAP+2],xp[:GAP+2])
        for key,cfg in ALL.items():
            if cfg.kind in ('graph','dqn'):
                p=initialize(np.random.default_rng(2),cfg.kind=='graph',cfg.compact or D)
            else:
                p={}
            if cfg.table:p.update(calibrate(12,2,32))
            r=run(tr,cfg,p,detail=True)
            s=run(changed,cfg,p,detail=True)
            np.testing.assert_array_equal(r[2][:GAP+2],s[2][:GAP+2],err_msg=key)
            if r[3]:
                for a,b in zip(r[3][GAP+1],s[3][GAP+1]):
                    np.testing.assert_array_equal(a,b,err_msg=key)

    def test_calibration_visibility(self):
        p=calibrate(71,4,64)
        tr=generate(15,24,'double')
        msg=channel(tr,'full')
        x=msg.seen
        prob=enrich(x,p)
        self.assertTrue(((0<=prob)&(prob<=1)).all())
        self.assertEqual(p['_idle'].shape,(2,33))
        self.assertTrue(np.isfinite(p['_release']).all())
        np.testing.assert_allclose(enrich(channel(tr,'off').seen,p),.5)
        self.assertTrue((p['_idle'][1,:3] > p['_idle'][0,:3]).all())

    def test_each_gateway_observes_itself(self):
        tr=generate(808,9,'double')
        other=tr.idle.copy()
        other[:,:,1]=~other[:,:,1]
        s0=local_status(tr)
        s1=local_status(replace(tr,idle=other))
        np.testing.assert_array_equal(s0[0][:,:,0],s1[0][:,:,0])
        np.testing.assert_array_equal(s0[1][:,:,0],s1[1][:,:,0])


class Models(unittest.TestCase):
    def test_q_sign_and_mask(self):
        q=np.array([[1,9],[10,-1],[4,0]])
        ok=np.array([[True,False],[False,True],[True,True]])
        np.testing.assert_array_equal(argmax(q,ok),[0,1,0])

    def test_analytic_derivatives_and_symmetry(self):
        for graph,d in [(False,D),(True,D),(False,4)]:
            rng=np.random.default_rng(11)
            p={k:v.astype(float) for k,v in initialize(rng,graph,d).items()}
            x=rng.normal(size=(36,2,d))
            a=rng.integers(2,size=len(x))
            target=rng.normal(size=len(a))
            cost=rng.random(size=len(a))
            def fn():return gradients(p,x,a,target,cost,.6)
            _,g=fn()
            self.assertEqual(set(g),set(p))
            np.testing.assert_allclose(forward(p,x),forward(p,x[:,::-1])[:,::-1],atol=1e-8)
            for k,t in p.items():
                for j in range(3):
                    h=rng.normal(size=t.shape)
                    h*=1e-6/np.linalg.norm(h)
                    v=t.copy()
                    t[:]=v+h
                    r=fn()[0]
                    t[:]=v-h
                    l=fn()[0]
                    t[:]=v
                    self.assertLess(abs((r-l)/2-(g[k]*h).sum())/1e-6,1e-5,k)


if __name__=='__main__':
    unittest.main(verbosity=2)
