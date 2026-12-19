"""Run or replay the locked four-gateway experiment. No network or GPU required."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS',
            'OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import argparse,csv,hashlib,json,platform,time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
import numpy as np
from world import W,T,GAP,SCENES,generate
from networks import BATCH,REPLAY,WIDTH,TAU,H,load
from policies import BLOCKS,PARALLEL,LEARN,ALL,fit,run

BASE=Path(__file__).resolve().parent.parent
SEEDS=tuple(range(4401,4411))
N=512
BATCHES={s:8 if s=='double' else 2 for s in SCENES}
TEST=75000000
VAL=66000000
PRIMARY=('drama','zoo')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def savecsv(path,rows):
    with path.open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),
                              lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def protocol():
    core=['world.py','calibration.py','networks.py','policies.py','study.py']
    return dict(algorithms={k:asdict(v) for k,v in ALL.items()},seeds=list(SEEDS),
                methods=list(ALL),scenarios=list(SCENES),primary=list(PRIMARY),
                target='paired restricted mean T3 from event 2 (double), lower is better',
                decision='Each upper endpoint < 0 for paired mean (ours - reference). '
                'Two-sided Student-t with df 9, Bonferroni familywise alpha 0.05 over 2 comparisons.',
                slots=T,outage=W,second_offset=GAP,blocks=BLOCKS,parallel=PARALLEL,
                replay=REPLAY,train_batch=BATCH,target_tau=TAU,width=WIDTH,message_dim=H,
                test_base=TEST,validation_base=VAL,test_batch=N,batches=BATCHES,
                hashes={k:digest(BASE/'src'/k) for k in core})


def seed_for(seed,batch):
    # Matches exogenous paths across stress tests as well as across policies.
    return TEST+seed*100+batch


def pack(x):
    return np.packbits(x.T.astype(bool),axis=1,bitorder='little')


def unpack(x):
    return np.unpackbits(x,axis=-1,bitorder='little').astype(bool)


def simulate(seed,models):
    for s in SCENES:
        batches=[]
        for b in range(BATCHES[s]):
            tr=generate(seed_for(seed,b),N,s)
            success=[]; routes=[]; updates=[]; payload=[]
            service=tr.take(tr.service,+1)
            for key,cfg in ALL.items():
                p=models.get('ours' if key=='table_rule' else key)
                stats,y,a,_=run(tr,cfg,p,detail='packets')
                assert np.all((a==0)|(a==1))
                assert np.array_equal(y,np.take_along_axis(service,a[...,None],axis=2)[...,0])
                success.append(pack(y))
                routes.append(pack(a))
                updates.append(stats['updates'].astype('<u2'))
                payload.append(stats['signal_bytes'].astype('<u2'))
            meta=np.stack([tr.start,tr.victim,tr.length,tr.fast[:,0],tr.fallback],1).astype('u1')
            batches.append(dict(ok=np.stack(success),via=np.stack(routes),
                                reports=np.stack(updates),payload=np.stack(payload),meta=meta))
        yield s,{k:np.concatenate([v[k] for v in batches],axis=0 if k=='meta' else 1)
                 for k in batches[0]}


def do_seed(arg):
    seed,out,replay=arg
    check=generate(VAL+seed,256,'double')
    models={}
    curves=[]
    for key,cfg in LEARN.items():
        if replay:
            models[key]=load(out/'models'/f'{key}_{seed}.npz')
        else:
            start=time.perf_counter()
            p,hist=fit(seed,cfg,check=check)
            seconds=time.perf_counter()-start
            fp=out/'models'/f'{key}_{seed}.npz'
            np.savez_compressed(fp,**p)
            models[key]=load(fp)
            assert all(np.isfinite(v).all() and np.array_equal(v,models[key][k]) for k,v in p.items())
            for row in hist:
                curves.append(dict(seed=seed,method=key,**row))
            print(f'Seed {seed} {key} fitted in {seconds:.1f} s',flush=True)
    if not replay:
        savecsv(out/'curves'/f'{seed}.csv',curves)
    for scene,arrays in simulate(seed,models):
        target=out/'raw'/f'{scene}_{seed}.npz'
        if replay:
            with np.load(target,allow_pickle=False) as ref:
                for k,v in arrays.items():
                    if not np.array_equal(ref[k],v):
                        raise ValueError(f'Replay mismatch {scene} {seed} {k}')
        else:
            np.savez_compressed(target,**arrays)
    return seed


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('freeze','run','replay'))
    parser.add_argument('--out',type=Path,default=BASE/'replication')
    parser.add_argument('--jobs',type=int,default=3)
    arg=parser.parse_args()
    out=arg.out.resolve()
    manifest=out/'protocol.json'
    replay=arg.mode=='replay'
    if not 1<=arg.jobs<=len(SEEDS):
        raise SystemExit('Select 1-10 workers.')
    if manifest.exists():
        if json.loads(manifest.read_text(encoding='utf-8'))!=protocol():
            raise SystemExit('Source or protocol changed. Use a new output directory.')
    elif not replay:
        out.mkdir(parents=True,exist_ok=True)
        manifest.write_text(json.dumps(protocol(),indent=2)+'\n',encoding='utf-8')
    else:
        raise SystemExit('No saved run to replay.')
    if arg.mode=='freeze':
        print('Frozen',digest(manifest));return
    if not replay:
        for name in ('raw','models','curves'):
            path=out/name
            if path.exists() and any(path.iterdir()):
                raise SystemExit(f'Refusing to overwrite {path}. Use a new --out folder.')
            path.mkdir(exist_ok=True)
        (out/'runtime.json').write_text(json.dumps(dict(python=platform.python_version(),
            numpy=np.__version__,machine=platform.machine(),os=platform.system(),
            workers=arg.jobs),indent=2)+'\n',encoding='utf-8')
    with ProcessPoolExecutor(max_workers=arg.jobs) as pool:
        for seed in pool.map(do_seed,[(seed,out,replay) for seed in SEEDS]):
            print(f'{arg.mode} completed seed {seed}',flush=True)
    print('Verified' if replay else 'Saved',len(SEEDS)*len(SCENES),'sets of paired results.')


if __name__=='__main__':
    main()
