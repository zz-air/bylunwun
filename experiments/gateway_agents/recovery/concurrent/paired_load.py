"""Exactly paired load sweep: at all five levels use the same first two batches.
This keeps the published 1024-trial main estimates intact in summary.csv.
"""
from argparse import ArgumentParser
from run_study import BASE,SEEDS,Path,N,save,names,GAP,generate,test_seed,metrics,np
from summarize import interval

def calculate(root):
    out=[]
    by=[]
    for scene in ('active1','active4','active7','active10','main'):
        values=[]
        methods=('ours','drama','dqn','zoo','load_plus','drama_plus','event')
        for i in SEEDS:
            f=root/'raw'/f'{scene}_{i}.npz'
            with np.load(f,allow_pickle=False) as d:raw=d['packed'][:,:2*N]
            # Confirm that active rosters are prefixes of the same full roster.
            for b in range(2):
                full=generate(test_seed(i,b),N,'main')
                t=generate(test_seed(i,b),N,scene)
                for p in ('links','prr','home'):
                    np.testing.assert_array_equal(getattr(t,p),getattr(full,p)[:,:t.s])
                for p in ('priority','access'):
                    np.testing.assert_array_equal(getattr(t,p),getattr(full,p)[:,:,:t.s])
                for p in ('idle','down'):np.testing.assert_array_equal(getattr(t,p),getattr(full,p))
            per=[]
            for k in methods:
                x=raw[names(scene).index(k)]
                v,_=metrics(x&63,x>>6)
                row={q:float(v[q].mean()) for q in ('stable','last','excess_pct','loss_pct')}
                by.append(dict(active=t.s,seed=i,method=k,**row))
                per.append(list(row.values()))
            values.append(per)
        values=np.array(values)
        for j,k in enumerate(methods):
            d,l,h=interval(values[:,0,0]-values[:,j,0])
            mt=values[:,j,:].mean(0)
            out.append(dict(active=t.s,method=k,per_seed=2*N,
                 **dict(zip(('stable','last','excess_pct','loss_pct'),mt)),
                 difference=d,ci_low=l,ci_high=h,reduction_pct=-100*d/mt[0]))
    save(root/'load_by_seed.csv',by)
    save(root/'load_pairs.csv',out)

if __name__=='__main__':
    ap=ArgumentParser()
    ap.add_argument('--out',type=Path,default=BASE/'results')
    calculate(ap.parse_args().out)
