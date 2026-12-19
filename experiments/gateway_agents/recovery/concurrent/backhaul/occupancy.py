"""Cross-check grants against occupancy of independent uniform requests."""
from study_fixed import HERE,SEEDS,GROUPS,file,np,Path,GAP,save,argparse,read
from summarize import interval


def measure(root):
    rows=[];detail=[]
    for case in ('shared16','shared32','shared64','pooled32','dedicated'):
        C,b,keys,w,_,sizes=GROUPS[case]
        for g in sizes:
            samples=[]
            for seed in SEEDS:
                with np.load(file(root,case,g,seed),allow_pickle=False) as z:
                    h=z['activity'][:,:,GAP:w-2,:2]
                req=h[...,0].astype(float)
                if C>0:pred=C*(1-(1-1/C)**req)
                elif C<0:pred=np.minimum(req,-C)
                else:pred=req
                data=np.stack((req,pred,h[...,1].astype(float)),axis=-1).mean((1,2))
                samples.append(data)
                for k,(n,t,x) in zip(keys,data):
                    detail.append(dict(case=case,gateways=g,seed=seed,method=k,
                                        requests=n,expected=t,observed=x,bias=x-t))
            for j,k in enumerate(keys):
                val=np.stack(samples)[:,j]
                residual=val[:,2]-val[:,1]
                d,l,h=interval(residual)
                n,p,x=val.mean(0)
                rows.append(dict(case=case,gateways=g,method=k,requests=n,expected=p,observed=x,
                                 bias=d,low=l,high=h))
    save(root/'occupancy.csv',rows)
    save(root/'occupancy_by_seed.csv',detail)
    return rows

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',type=Path,default=HERE/'results')
    out=ap.parse_args().out
    for r in measure(out):
        if r['case']=='shared32' and r['method']=='ours':
            print(r['gateways'],*[f'{r[m]:.5f}' for m in ('requests','expected','observed','bias')])
