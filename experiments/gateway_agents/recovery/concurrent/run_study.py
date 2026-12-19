"""Lock a new protocol, fit policies, save and exactly replay coupled rollouts."""
import os
for e in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS',
          'NUMEXPR_NUM_THREADS','MKL_NUM_THREADS'):os.environ[e]='1'
import csv,json,hashlib,time,platform,argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from dataclasses import asdict,replace
import numpy as np
from traffic import K,W,GAP,CAP,D,PRE,SCENES,dimensions,generate,metrics
from cooperation import MAIN,Policy,BLOCKS,PARALLEL,fit,simulate
from qnet import LR,GAMMA,H,WIDTH,TAU,BATCH,REPLAY,load
from select_controls import best,DEV,GRID,TRIALS

BASE=Path(__file__).resolve().parent
SEEDS=tuple(range(5101,5111))
N=64
VAL,TEST=13400000,24500000
BATCHES={s:16 if s=='main' else 2 for s in SCENES}
DECISION=('drama','zoo')
# Fixed by the validation-only comparison in select_controls.py.
GRAPH=Policy('graph',False,alpha=.01)
PROBE=Policy('zoo',False,probe_window=2)
LEARN={'ours':MAIN,'dqn':replace(MAIN,coordinate=False),'drama':GRAPH,
       'drama_plus':replace(GRAPH,coordinate=True),'no_queue':replace(MAIN,queue=False),
       'no_history':replace(MAIN,history=False),'fixed':replace(MAIN,rotate=False),
       'event':replace(MAIN,messages='event'),'periodic':replace(MAIN,messages='every4'),
       'graph_full':replace(GRAPH,alpha=1.),'graph_td':replace(GRAPH,alpha=0.)}
ALL={**LEARN,'home':Policy('home',False),'zoo':PROBE,
     'zoo_full':replace(PROBE,probe_window=96),'zoo_plus':replace(PROBE,coordinate=True),
     'history':Policy('history',False),'history_plus':Policy('history'),
     'load':Policy('load',False),'load_plus':Policy('load'),
     'reassign':replace(MAIN,coordinate=False),
     'attach':replace(GRAPH,coordinate=True)}
REUSE={'reassign':'ours','attach':'drama'}
EXTRA=('ours','dqn','drama','drama_plus','event','home','zoo','history_plus','load_plus')
ORDER=('main',)+tuple(s for s in SCENES if s!='main')
STEPS=64

def names(s):return tuple(ALL) if s=='main' else EXTRA

def test_seed(i,j):return TEST+100*i+j

def read(path):
    with path.open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))

def save(path,rows):
    with path.open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),
                              lineterminator='\n')
        writer.writeheader();writer.writerows(rows)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def protocol(root):
    core=('traffic.py','qnet.py','cooperation.py','select_controls.py','run_study.py','实验设计.md')
    m=best(read(root/'selection.csv'))
    assert m['drama']==GRAPH.alpha and m['zoo']==PROBE.probe_window
    return dict(training_seeds=list(SEEDS),development_seeds=list(DEV),
        validation_choices=m,selection_sha=sha(root/'selection.csv'),
        shapes={s:dict(zip(['gateways','sources','relays','failed'],dimensions(s))) for s in ORDER},
        scenario_order=list(ORDER),main_names=list(ALL),extra_names=list(EXTRA),
        trained=list(LEARN),reuse=REUSE,configs={k:asdict(v) for k,v in ALL.items()},
        train=dict(blocks=BLOCKS,parallel=PARALLEL,width=WIDTH,message=H,input_width=D,
                   batch=BATCH,replay=REPLAY,lr=LR,gamma=GAMMA,target_tau=TAU,
                   primary='last weights, no test selection'),
        test=dict(base=TEST,validation_base=VAL,batch=N,counts=BATCHES,
                  outage=W,gap=GAP,cap=CAP,sources_per_trial='shapes',fanout=K),
        primary='main / restricted mean T3 per source, then per trial then per seed',
        comparisons=list(DECISION),decision='Two paired Student t 97.5% CIs on 10 seed means '
        '(ours minus reference). Both upper limits must be below zero.',
        core_sha256={file:sha(BASE/file) for file in core})


def train_item(task):
    root,seed,name,mode=task
    f=root/'models'/f'{name}_{seed}.npz'
    g=root/'logs'/f'{name}_{seed}.csv'
    if mode=='resume' and f.exists() and g.exists():return
    start=time.monotonic()
    val=generate(VAL+seed,STEPS,'main')
    p,rows=fit(seed,LEARN[name],validation=val)
    np.savez_compressed(f,**p)
    save(g,[dict(seed=seed,method=name,**r) for r in rows])
    print(f'{seed} {name:12} val {rows[-1]["val_stable"]:.4f}  {time.monotonic()-start:.1f}s',flush=True)


def evaluate(task):
    root,seed,s,mode=task
    dest=root/'raw'/f'{s}_{seed}.npz'
    if mode=='resume' and dest.exists():
        with np.load(dest,allow_pickle=False) as f:assert 'packed' in f
        return
    start=time.monotonic()
    methods=names(s)
    models={m:load(root/'models'/f'{m}_{seed}.npz') for m in LEARN if m in methods}
    n=BATCHES[s]*N
    _,sources,r,fails=dimensions(s)
    out=np.empty((len(methods),n,sources,W),dtype='u1')
    reports=np.empty((len(methods),n),dtype='<u2')
    meta=np.empty((n,2+fails),dtype='u1')
    for j in range(BATCHES[s]):
        tr=generate(test_seed(seed,j),N,s)
        sl=slice(j*N,(j+1)*N)
        meta[sl]=np.column_stack((tr.first,tr.length,tr.victims))
        for z,key in enumerate(methods):
            a,d,c=simulate(tr,ALL[key],models.get(REUSE.get(key,key)))
            assert a.min()>=0 and a.max()<r<=64
            assert ((a[:,:,None,:]==tr.links[...,None]).any(2)).all()
            assert ((d==0)|(d==2)|(d==3)).all()
            out[z,sl]=a.astype('u1') | (d.astype('u1')<<6)
            reports[z,sl]=c
    if mode=='replay':
        with np.load(dest,allow_pickle=False) as f:
            for key,x in (('packed',out),('reports',reports),('meta',meta)):
                np.testing.assert_array_equal(f[key],x)
    else:
        tmp=dest.with_suffix('.partial.npz')
        np.savez_compressed(tmp,packed=out,reports=reports,meta=meta)
        tmp.replace(dest)
    def avg(name):
        dat=out[methods.index(name)]
        return metrics(dat&63,dat>>6)[0]['stable'].mean()
    print(f'{seed} {s:10} T3 ours {avg("ours"):.4f} drama {avg("drama"):.4f}'
          f' zoo {avg("zoo"):.4f}  {mode} {time.monotonic()-start:.1f}s',flush=True)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('action',choices=('run','resume','replay'))
    ap.add_argument('--jobs',type=int,default=4)
    ap.add_argument('--out',type=Path,required=True)
    opt=ap.parse_args()
    root=opt.out.absolute()
    lock=root/'protocol.json'
    state=protocol(root)
    if opt.action=='run':
        with lock.open('x') as f:json.dump(state,f,indent=2,ensure_ascii=False)
        (root/'runtime.txt').write_text(f'Python {platform.python_version()}, NumPy {np.__version__}, '
                                        f'{platform.system()} {platform.machine()}\n')
    else:assert json.loads(lock.read_text())==state
    for path in ('raw','logs','models'):(root/path).mkdir(exist_ok=True)
    def run(pool,job,inputs):
        for _ in pool.map(job,inputs):pass
    start=time.monotonic()
    with ProcessPoolExecutor(opt.jobs) as pool:
        if opt.action!='replay':
            run(pool,train_item,[(root,i,k,opt.action) for k in LEARN for i in SEEDS])
            lines=[r for i in SEEDS for k in LEARN for r in read(root/'logs'/f'{k}_{i}.csv')]
            save(root/'training.csv',lines)
            print('Models completed. Starting test.',flush=True)
        run(pool,evaluate,[(root,i,s,opt.action) for s in ORDER for i in SEEDS])
    assert json.loads(lock.read_text())==protocol(root)
    print('Completed',opt.action,'seconds',round(time.monotonic()-start,1),flush=True)


if __name__=='__main__':main()
