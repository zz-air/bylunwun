"""Checks on the causal boundary, queues, access, schedule and network gradients."""
from dataclasses import replace
import unittest
from traffic import *
from qnet import initialize,forward,gradients
from cooperation import MAIN,Policy,Feed,simulate,schedule,fit

class TestConcurrent(unittest.TestCase):
    def test_scales_and_connectivity(self):
        for name in ['main','g11','g25','g64','g88','g100']:
            tr=generate(300,16,name)
            n,s,r,f=dimensions(name)
            self.assertEqual(s+r+1,n)
            self.assertEqual((tr.s,tr.r),(s,r))
            self.assertTrue((tr.down[PRE+GAP].sum(1)==f).all())
            self.assertFalse(tr.down[PRE+GAP-1].any())
            for table in tr.links:
                reached=set(table[0])
                for _ in range(s):
                    for row in table:
                        if reached.intersection(row):reached.update(row)
                self.assertEqual(reached,set(range(r)))
            self.assertTrue((tr.prr[:,:,2]==F(.99)).all())
            self.assertTrue((tr.home==tr.links[:,:,2]).all())

    def test_identical_exogenous_draws(self):
        a=generate(333,12,'main')
        for name in ('one_down','two_down','cluster','loss15',*ACTIVE):
            b=generate(333,12,name)
            for x in ('priority','access'):
                np.testing.assert_array_equal(getattr(b,x),getattr(a,x)[:,:,:b.s])
            for x in ('prr','links'):
                np.testing.assert_array_equal(getattr(b,x),getattr(a,x)[:,:b.s])
            for x in ('length','idle'):
                np.testing.assert_array_equal(getattr(b,x),getattr(a,x))
            if name in ACTIVE:
                np.testing.assert_array_equal(a.down,b.down)

    def test_small_queue(self):
        a=np.array([[1,1,1],[0,0,0],[0,0,1],[1,1,1]])
        avail=np.array([[1,1],[1,0],[0,1],[1,0]],bool)
        wait=np.array([[-1,-1],[1,-1],[0,1],[-1,-1]],np.int8)
        accepted=np.ones_like(a,bool)
        accepted[3,1]=False
        old,new,nxt=serve(wait,a,accepted,avail,np.tile([2,0,1],(4,1)))
        np.testing.assert_array_equal(old,[[0,0,0],[0,1,0],[0,1,0],[0,0,0]])
        np.testing.assert_array_equal(new,[[0,1,0],[0,0,0],[0,0,0],[0,0,0]])
        np.testing.assert_array_equal(nxt,[[-1,2],[1,-1],[1,2],[-1,2]])

    def test_queue_not_visible_early(self):
        tr=generate(400,3,'main')
        tr.idle.fill(False);tr.down.fill(False);tr.access.fill(True)
        tr.status=counters(tr.idle,tr.down)
        debug=[]
        a,d,_=simulate(tr,Policy('home',False),debug=debug)
        self.assertFalse(d.any())
        self.assertFalse(debug[0][0][...,2].any())
        self.assertFalse(debug[1][0][...,2].any()) # arrival u+1 still unannounced
        self.assertTrue(debug[2][0][:,:,2,2].all())
        self.assertTrue(np.all(a==tr.home[...,None]))

    def test_future_cannot_change_routes(self):
        a=generate(303,6,'main')
        b=generate(303,6,'main')
        boundary=GAP+2
        b.idle[PRE+boundary:]=~b.idle[PRE+boundary:]
        b.down[PRE+boundary:]=~b.down[PRE+boundary:]
        b.access[boundary:]=~b.access[boundary:]
        b.status=counters(b.idle,b.down)
        for typ in [MAIN,Policy('graph',False),Policy('zoo',False),Policy('load')]:
            model=initialize(np.random.default_rng(46),typ.kind=='graph')
            pairs=[simulate(env,typ,model)[0][:,:,:boundary+1] for env in [a,b]]
            np.testing.assert_array_equal(*pairs)

    def test_physical_relay_conflicts(self):
        # Same physical relay can have two different local indices.
        links=np.array([[[3,4,5],[5,3,6],[6,4,3]]])
        scores=np.array([[[9,5,4],[3,9,7],[5,7,9]]])
        v=np.ones_like(links,bool)
        for h in range(3):
            a,valid=schedule(scores,v,np.array([h]),True,links,7)
            routes=links[0,np.arange(3),a[0]]
            self.assertEqual(routes[h],3)
            self.assertEqual(len(set(routes)),3)
            self.assertTrue(valid[0,np.arange(3),a[0]].all())
        a,_=schedule(scores,v,np.array([2]),False,links,7)
        np.testing.assert_array_equal(links[0,np.arange(3),a[0]],[3,3,3])
        a,_=schedule(scores,links==3,np.array([2]),True,links,7)
        np.testing.assert_array_equal(links[0,np.arange(3),a[0]],[3,3,3])

    def test_replicas(self):
        x=generate(301,8,'main')
        y=replace(x,control=np.repeat(x.control,x.s,2))
        for cfg in (MAIN,Policy('history'),Policy('load'),Policy('graph',False)):
            p=initialize(np.random.default_rng(55),cfg.kind=='graph')
            for l,r in zip(simulate(x,cfg,p),simulate(y,cfg,p)):
                np.testing.assert_array_equal(l,r)
        z=generate(301,8,'loss15')
        z.control[:]=False
        z.control[:,:,0]=True
        debug=[]
        simulate(z,Policy('history'),debug=debug)
        self.assertEqual(debug[0][0][0,0,2,7],0)
        self.assertEqual(debug[0][0][0,1,2,7],3/8)

    def test_metric_boundary(self):
        a=np.zeros((2,3,W),np.int8)
        d=np.zeros_like(a)
        d[0,0,GAP:GAP+3]=[3,2,2]
        d[0,1,GAP:GAP+3]=[2,2,3]
        d[0,2,GAP-2:GAP+1]=2
        d[1,0,-5:-2]=[2,2,3]
        d[1,1,-5:-2]=[2,2,2]
        m,t=metrics(a,d)
        np.testing.assert_array_equal(t,[[4,5,40],[40,39,40]])
        np.testing.assert_allclose(m['excess_pct'],200/3)
        np.testing.assert_array_equal(m['last'],[40,40])

    def test_gradients(self):
        rng=np.random.default_rng(202)
        for graph in (False,True):
            p={k:v.astype('float64') for k,v in initialize(rng,graph).items()}
            x=rng.random((12,K,D))
            a=rng.integers(K,size=12)
            y=rng.normal(size=12)
            cost=rng.normal(size=12)
            loss,g=gradients(p,x,a,y,cost,.1)
            for _ in range(4):
                v={k:rng.normal(size=t.shape) for k,t in p.items()}
                def objective(t):
                    par={k:val+t*v[k] for k,val in p.items()}
                    q=forward(par,x)[np.arange(12),a]
                    return ((q-y)**2+.1*(q-cost)**2).mean()
                true=(objective(1e-7)-objective(-1e-7))/2e-7
                calc=sum(np.vdot(g[k],v[k]) for k in p)
                np.testing.assert_allclose(calc,true,rtol=2e-5,atol=2e-6)

if __name__=='__main__':unittest.main(verbosity=2)
