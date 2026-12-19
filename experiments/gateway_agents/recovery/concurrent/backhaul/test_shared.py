import unittest
from shared_access import *
from run_study import ALL
from cooperation import simulate
from qnet import initialize


class Checks(unittest.TestCase):
    def test_zero_loss_of_equivalence(self):
        for s in ('g11','g25','main','g64','g88','g100'):
            tr,sh=scenario(991,5,s)
            for name in ['ours','dqn','drama','zoo','drama_plus','load_plus']:
                cfg=ALL[name]
                p=initialize(np.random.default_rng(63),cfg.kind=='graph')
                x,d,h=simulate_shared(tr,sh,cfg,p,0)
                a,y,_=simulate(tr,cfg,p)
                np.testing.assert_array_equal(physical_routes(tr,x),a)
                np.testing.assert_array_equal(d,y)
                xx,dd=unpack(pack(x,d))
                np.testing.assert_array_equal(x,xx);np.testing.assert_array_equal(d,dd)

    def test_grant(self):
        req=np.array([[1,1,0,1],[1,0,1,1]],bool)
        rank=np.array([[3,1,0,2],[2,1,0,3]],np.int8)
        lane=np.array([[0,0,0,16],[0,1,2,0]],np.uint8)
        np.testing.assert_array_equal(grant(req,lane,rank,16),[[0,1,0,0],[1,0,1,0]])
        np.testing.assert_array_equal(grant(req,lane,rank,32),[[0,1,0,1],[1,0,1,0]])
        np.testing.assert_array_equal(grant(req,lane,rank,-2),[[0,1,0,1],[1,0,1,0]])
        np.testing.assert_array_equal(grant(req,lane,rank,-32),req)

    def test_future_unavailable(self):
        t,sh=scenario(151,4,'main')
        other=Shared(sh.lane.copy(),sh.rank.copy())
        other.lane[20:]=1
        x,d,m=simulate_shared(t,sh,ALL['load_plus'],None,32)
        xx,dd,mm=simulate_shared(t,other,ALL['load_plus'],None,32)
        np.testing.assert_array_equal(x[:,:,:22],xx[:,:,:22])
        self.assertTrue((mm[:,20:,1]<=1).all())
        self.assertFalse(np.array_equal(d,dd))
        self.assertFalse(np.array_equal(x[:,:,22:],xx[:,:,22:]))

    def test_long_window(self):
        a,b=scenario(222,6,'g64')
        e,f=scenario(222,6,'g64',LONG)
        for k in ('access','priority','down','idle','control','status'):
            v=getattr(a,k)
            np.testing.assert_array_equal(v,getattr(e,k)[:len(v)])
        np.testing.assert_array_equal(b.lane,f.lane[:W+1])
        np.testing.assert_array_equal(b.rank,f.rank[:W+1])
        for c in (16,32,64,-32):
            p,d,h=simulate_shared(a,b,ALL['load_plus'],None,c)
            pp,dd,hh=simulate_shared(e,f,ALL['load_plus'],None,c)
            np.testing.assert_array_equal(p,pp[:,:,:W])
            np.testing.assert_array_equal(d[:,:,:W-1],dd[:,:,:W-1])
            np.testing.assert_array_equal(h[:,:W],hh[:,:W])
            self.assertTrue((hh[:,:,1]<=abs(c)).all())

    def test_counterfactual(self):
        a,b=scenario(555,4,'g100')
        t,c=scenario(555,4,'g100',shock=False)
        for k in ('access','priority','idle','control','prr','links'):
            np.testing.assert_array_equal(getattr(a,k),getattr(t,k))
        self.assertFalse(t.down.any())
        np.testing.assert_array_equal(b.lane,c.lane)
        np.testing.assert_array_equal(b.rank,c.rank)
        p,d,h=simulate_shared(a,b,ALL['load_plus'],None,32)
        pp,dd,hh=simulate_shared(t,c,ALL['load_plus'],None,32)
        np.testing.assert_array_equal(p[:,:,:GAP+1],pp[:,:,:GAP+1])

if __name__=='__main__':unittest.main(verbosity=2)
