"""Verify that fitting from scratch reproduces the saved first-seed weights."""
from run_study import BASE,SEEDS,VAL,STEPS,Path,LEARN,ALL,load,fit,generate,ProcessPoolExecutor,np,argparse

def refit(arg):
    root,i,key=arg
    val=generate(VAL+i,STEPS,'main')
    actual,_=fit(i,LEARN[key],validation=val)
    stored=load(root/'models'/f'{key}_{i}.npz')
    assert stored.keys()==actual.keys()
    for name in stored:np.testing.assert_allclose(actual[name],stored[name],rtol=1e-6,atol=1e-6)
    print(i,key,sum(x.size for x in stored.values()),'parameters OK',flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--jobs',type=int,default=3)
    ap.add_argument('--out',type=Path,default=BASE/'results')
    ap.add_argument('--all',action='store_true')
    opt=ap.parse_args()
    seeds=SEEDS if opt.all else SEEDS[:1]
    with ProcessPoolExecutor(opt.jobs) as group:
        list(group.map(refit,[(opt.out,i,k) for i in seeds for k in LEARN]))
