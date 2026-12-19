"""Post-primary sensitivity. Same fitted weights; new paired synthetic layouts."""
import os
for e in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS',
          'NUMEXPR_NUM_THREADS','MKL_NUM_THREADS'):os.environ[e]='1'
from pathlib import Path
import json,argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import numpy as np
from run_study import BASE,SEEDS,N,ALL,LEARN,read,save,sha,protocol,W,GAP,load,generate,simulate
from traffic import K,metrics,counters
from verify import packet_check,seq_check
from summarize import interval

EX=33900000
METHODS=('ours','dqn','drama','zoo','drama_plus','load_plus','event')
BATCHES={'ring':4,'no_second':4,'grid36':4,'grid100':2}


def layout(s,r,seed,n):
    """Rejection-sample only connected neighborhoods covering all physical relays.
    Positions are cell numbers, row-major. Deterministic for fixed seed and shape.
    """
    g=s+r+1
    size=int(g**.5)
    assert size*size==g
    dest=(size//2-1)*size+size//2
    pool=np.array([i for i in range(g) if (i//size+i%size)%2==0])
    rng=np.random.default_rng(70000000+seed)
    srcs=[];relays=[];edges=[];tries=0
    while len(srcs)<n:
        tries+=1
        if tries>500*n:raise RuntimeError('unable to sample connected layouts')
        a=rng.permutation(pool)[:s]
        b=np.setdiff1d(np.arange(g),np.append(a,dest))
        dist=(a[:,None]//size-b//size)**2+(a[:,None]%size-b%size)**2
        # Break exact lattice-distance ties randomly; never change distance order.
        rank=(dist+rng.uniform(0,.1,dist.shape)).argsort(1)
        table=np.empty((s,K),int)
        taken=set()
        for src,choices in enumerate(rank):
            home=next(int(j) for j in choices if j not in taken)
            other=choices[choices!=home][:4]
            table[src]=[other[0],other[1],home,other[2],other[3]]
            taken.add(home)
        if np.unique(table).size<r:continue
        reached=np.zeros(r,bool)
        reached[table[0]]=True
        while True:
            count=reached.sum()
            reached[table[reached[table].any(1)]]=True
            if reached.sum()==count:break
        if not reached.all():continue
        srcs.append(a);relays.append(b);edges.append(table)
    return np.stack(edges),np.column_stack((np.stack(srcs),np.stack(relays),np.full(n,dest))),tries


def env(s,seed,n=N):
    tr=generate(seed,n,'g100' if s=='grid100' else 'main')
    pos=np.full((n,tr.s+tr.r+1),-1,np.int16)
    tries=0
    if s=='no_second':
        down=np.zeros_like(tr.down)
        tr=replace(tr,down=down,status=counters(tr.idle,down))
    if s.startswith('grid'):
        table,pos,tries=layout(tr.s,tr.r,seed,n)
        tr=replace(tr,links=table,home=table[:,:,2])
    return tr,pos,tries


def manifest(root):
    assert protocol(root)==json.loads((root/'protocol.json').read_text())
    return dict(stage='exploratory, after main test',base=EX,batches=BATCHES,
                seeds=list(SEEDS),methods=list(METHODS),batch=N,
                hashes={k:sha(BASE/k) for k in ('geographic.py','补充验证.md')},
                primary=sha(root/'protocol.json'))


def process(task):
    root,out,seed,run=task
    trained={m:load(root/'models'/f'{m}_{seed}.npz') for m in METHODS if m in LEARN}
    lines=[]
    routes={}
    for s,count in BATCHES.items():
        file=out/'raw'/f'{s}_{seed}.npz'
        if not run:
            with np.load(file,allow_pickle=False) as saved:old={k:saved[k] for k in saved.files}
        packs=[];reports=[];positions=[];mapping=[]
        attempts=0
        for b in range(count):
            tr,pos,tries=env(s,EX+100*seed+b)
            attempts+=tries
            sl=slice(b*N,(b+1)*N)
            positions.append(pos.astype(np.int16))
            mapping.append(tr.links.astype('u1'))
            if run:
                results=[simulate(tr,ALL[m],trained.get(m)) for m in METHODS]
                packed=np.stack([a.astype('u1')|(d.astype('u1')<<6) for a,d,c in results])
                c=np.stack([c for a,d,c in results]).astype('<u2')
            else:
                packed=old['packed'][:,sl];c=old['reports'][:,sl]
                np.testing.assert_array_equal(old['links'][sl],tr.links)
                np.testing.assert_array_equal(old['positions'][sl],pos)
            packet_check(tr,packed,c,METHODS)
            reports.append(c);packs.append(packed)
        x=np.concatenate(packs,axis=1)
        c=np.concatenate(reports,axis=1)
        if run:
            np.savez_compressed(file,packed=x,reports=c,positions=np.concatenate(positions),
                                links=np.concatenate(mapping))
        if s=='ring':routes['ring']=x[...,:GAP+1]&63
        if s=='no_second':
            np.testing.assert_array_equal(routes['ring'],x[...,:GAP+1]&63)
        v,t3=seq_check(x)
        for j,m in enumerate(METHODS):
            a=x[j]&63
            d=x[j]>>6
            obs,t=metrics(a,d)
            np.testing.assert_array_equal(t,t3[j])
            unique=np.count_nonzero(np.diff(np.sort(a[:,:,GAP:GAP+8],axis=1),axis=1),axis=1)+1
            obs['excess8_pct']=100*(1-unique.mean(1)/tr.s)
            for k in v:np.testing.assert_allclose(v[k][j],obs[k].mean(),atol=1e-10)
            lines.append(dict(scene=s,seed=seed,method=m,trials=count*N,layout_draws=attempts,
                reports=c[j].mean(),**{k:float(val[j]) for k,val in v.items()}))
    print('Supplement',seed,'OK',flush=True)
    return lines


def tables(out,lines,run):
    vals={(s,m):np.array([x['stable'] for x in lines if x['method']==m and x['scene']==s])
          for s in BATCHES for m in METHODS}
    records=[];diffs=[]
    for s in BATCHES:
        for m in METHODS:
            sample=[x for x in lines if x['method']==m and x['scene']==s]
            row={k:float(np.mean([x[k] for x in sample])) for k in
                 ('stable','last','excess_pct','loss_pct','by8_pct','reports')}
            d,l,h=interval(vals[s,'ours']-vals[s,m])
            records.append(dict(scene=s,method=m,**row,ours_minus=d,low=l,high=h,
                                reduction_pct=-100*d/vals[s,m].mean()))
    extra={m:vals['ring',m]-vals['no_second',m] for m in METHODS}
    for m in METHODS:
        d,l,h=interval(extra['ours']-extra[m])
        diffs.append(dict(method=m,no_second=vals['no_second',m].mean(),with_second=vals['ring',m].mean(),
                          penalty=extra[m].mean(),difference=d,low=l,high=h))
    for k,data in [('by_seed',lines),('summary',records),('penalty',diffs)]:
        target=out/(k+'.csv')
        if run:save(target,data)
        else:
            old=read(target)
            assert len(old)==len(data)
            for a,b in zip(old,data):
                for field,v in b.items():
                    if isinstance(v,str):assert a[field]==v
                    else:np.testing.assert_allclose(float(a[field]),v,atol=1e-10,rtol=1e-10)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('action',choices=('run','verify'))
    ap.add_argument('--out',type=Path,default=BASE/'results')
    ap.add_argument('--jobs',type=int,default=3)
    opt=ap.parse_args();root=opt.out.absolute();out=root/'sensitivity'
    run=opt.action=='run'
    cfg=manifest(root)
    lock=out/'protocol.json'
    if run:
        (out/'raw').mkdir(parents=True,exist_ok=True)
        with lock.open('x') as f:json.dump(cfg,f,ensure_ascii=False,indent=2)
    else:assert cfg==json.loads(lock.read_text())
    with ProcessPoolExecutor(opt.jobs) as group:
        rows=[x for lines in group.map(process,[(root,out,i,run) for i in SEEDS]) for x in lines]
    tables(out,rows,run)
    assert cfg==manifest(root)

if __name__=='__main__':main()
