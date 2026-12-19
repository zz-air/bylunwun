"""Only development environments. Select strongest control variants before test."""
import os
for envname in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS',
                'MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[envname]='1'
import argparse,csv,json,time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from cooperation import MAIN,Policy,fit,simulate
from traffic import generate,metrics,np

BASE=Path(__file__).resolve().parent
DEV=(821,822,823)
VAL=12100000
TRIALS=256
GRID={'drama':(.01,.1,1.),'zoo':(2,4,8,96)}

def evaluate(arg):
    seed,name,x=arg
    cfg=(Policy('graph',False,alpha=x) if name=='drama' else
         Policy('zoo',False,probe_window=x))
    val=generate(VAL+seed,TRIALS,'main')
    p=fit(seed,cfg)[0] if cfg.kind=='graph' else None
    a,d,_=simulate(val,cfg,p)
    v,_=metrics(a,d)
    line={'seed':seed,'method':name,'value':x,**{k:float(v[k].mean()) for k in v}}
    print(seed,name,x,'val T3',round(line['stable'],4),flush=True)
    return line


def best(lines):
    return {name:min(values,key=lambda x:np.mean([float(r['stable']) for r in lines
                   if r['method']==name and float(r['value'])==x])) for name,values in GRID.items()}


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--jobs',type=int,default=4)
    ap.add_argument('--out',type=Path,required=True)
    opt=ap.parse_args()
    opt.out.mkdir(exist_ok=True,parents=True)
    tasks=[(i,m,x) for i in DEV for m,values in GRID.items() for x in values]
    with ProcessPoolExecutor(opt.jobs) as group:lines=list(group.map(evaluate,tasks))
    with (opt.out/'selection.csv').open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=lines[0],lineterminator='\n')
        w.writeheader()
        w.writerows(lines)
    print('Selected by mean validation T3:',best(lines))
