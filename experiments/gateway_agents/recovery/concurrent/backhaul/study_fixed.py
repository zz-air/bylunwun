"""Locked evaluation of finite receiver capacity, never selects models by test scores."""
import os
for e in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS',
          'NUMEXPR_NUM_THREADS','MKL_NUM_THREADS'):os.environ[e]='1'
import time,json,argparse,hashlib
from concurrent.futures import ProcessPoolExecutor
from shared_access import *
from run_study import (BASE as PARENT,SEEDS,ALL,LEARN,N,load,sha,save,read,
                       dimensions,protocol as previous_protocol)

HERE=Path(__file__).resolve().parent
SIZES={11:'g11',25:'g25',36:'main',64:'g64',88:'g88',100:'g100'}
MAIN=('ours','dqn','drama','zoo','drama_plus','load_plus')
SECOND=('ours','drama','load_plus')
TAIL=('ours','drama','zoo')
# (number of opportunities, trajectory batches per seed, methods, end, secondary, sizes)
GROUPS={
    'shared32':(32,4,MAIN,W,True,tuple(SIZES)),
    'dedicated':(0,4,MAIN,W,True,tuple(SIZES)),
    'shared16':(16,2,SECOND,W,True,tuple(SIZES)),
    'shared64':(64,2,SECOND,W,True,tuple(SIZES)),
    'pooled32':(-32,2,SECOND,W,True,tuple(SIZES)),
    'no_second':(32,2,SECOND,W,False,tuple(SIZES)),
    'long32':(32,2,TAIL,LONG,True,(36,64,100)),
    'long16':(16,2,('ours','drama'),LONG,True,(36,64,100)),
}
TEST=47000000
def test_seed(i,b):return TEST+100*i+b

def protocol():
    res=PARENT/'results'
    assert previous_protocol(res)==json.loads((res/'protocol.json').read_text())
    d={name:dict(resources=c,per_seed=n*N,methods=list(m),slots=h,
                 shock=f,sizes=list(s)) for name,(c,n,m,h,f,s) in GROUPS.items()}
    w={f'{m}_{seed}.npz':sha(res/'models'/f'{m}_{seed}.npz')
       for m in MAIN if m in LEARN for seed in SEEDS}
    return dict(stage='prospective extension after the proportional expansion experiment',
        parent_hash=sha(res/'protocol.json'),test_base=TEST,batch=N,seeds=list(SEEDS),
        topology={str(j):s for j,s in SIZES.items()},cases=d,
        primary_case='shared32',contrasts=['64 minus 36','100 minus 11'],
        endpoints=['per-source restricted mean T3','loss_pct'],
        ci='descriptive paired two-sided 95% t intervals on 10 seed means',
        files={k:sha(HERE/k) for k in ('实验设计.md','shared_access.py','study_fixed.py')},
        weights=w)


def all_jobs():
    for case,(_,_,_,_,_,sizes) in GROUPS.items():
        # Process target contrasts first. Every predeclared size remains in the output.
        for g in [36,64,100,11,25,88]:
            if g in sizes:
                for i in SEEDS:yield case,g,i


def file(root,case,g,seed):
    return root/'raw'/f'{case}_g{g}_{seed}.npz'


def execute(args):
    root,mode,case,g,i=args
    start=time.monotonic()
    limit,batches,methods,w,shock,_=GROUPS[case]
    f=file(root,case,g,i)
    if mode=='resume' and f.exists():
        with np.load(f,allow_pickle=False) as z:
            assert z['packets'].shape[1]==batches*N and 'activity' in z
        return
    data=PARENT/'results'/'models'
    models={k:load(data/f'{k}_{i}.npz') for k in methods if k in LEARN}
    packet=[];usage=[]
    for b in range(batches):
        t,ch=scenario(test_seed(i,b),N,SIZES[g],w,shock)
        block=[];trace=[]
        for k in methods:
            a,d,h=simulate_shared(t,ch,ALL[k],models.get(k),limit)
            assert (h[:,:,1]<=h[:,:,0]).all()
            if limit:assert h[:,:,1].max()<=abs(limit)
            block.append(pack(a,d));trace.append(h)
        packet.append(np.stack(block));usage.append(np.stack(trace))
    obj=dict(packets=np.concatenate(packet,1),activity=np.concatenate(usage,1))
    if mode=='replay':
        with np.load(f,allow_pickle=False) as z:
            for key,x in obj.items():np.testing.assert_array_equal(x,z[key])
    else:
        part=f.with_suffix('.partial.npz')
        np.savez_compressed(part,**obj)
        part.replace(f)
    def report(k):
        d=unpack(obj['packets'][methods.index(k)])[1][:,:,:W]
        return metrics(np.zeros_like(d),d)[0]['stable'].mean()
    print(f'{case:12} {g:3} {i} {mode} ours={report("ours"):.4f} drama={report("drama"):.4f} '
          f'{time.monotonic()-start:.2f}s',flush=True)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('action',choices=['run','resume','replay'])
    ap.add_argument('--out',type=Path,default=HERE/'results')
    ap.add_argument('--jobs',type=int,default=4)
    opt=ap.parse_args()
    root=opt.out.absolute()
    (root/'raw').mkdir(exist_ok=True,parents=True)
    lock=root/'protocol.json'
    spec=protocol()
    if opt.action=='run':
        with lock.open('x') as f:json.dump(spec,f,indent=2,ensure_ascii=False)
    else:assert spec==json.loads(lock.read_text())
    start=time.monotonic()
    jobs=[(root,opt.action,*job) for job in all_jobs()]
    with ProcessPoolExecutor(opt.jobs) as group:list(group.map(execute,jobs))
    assert spec==protocol()
    assert all(file(root,*j).exists() for j in all_jobs())
    print('Finished',len(jobs),'jobs in',round(time.monotonic()-start,1),'seconds',flush=True)

if __name__=='__main__':main()
