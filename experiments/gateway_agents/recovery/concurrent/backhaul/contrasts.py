"""Paired changes across sizes versus unrestricted, shared and pooled reception."""
from study_fixed import HERE,read,save,np,SEEDS,Path,argparse
from summarize import interval

def contrast_rows(root):
    x={(r['case'],int(r['gateways']),int(r['seed']),r['method']):r for r in read(root/'by_seed.csv')}
    losses={(r['case'],int(r['gateways']),int(r['seed']),r['method']):r for r in read(root/'loss_by_seed.csv')}
    def value(c,g,i,k,v):
        row=losses[c,g,i,k]
        if v=='expired_shared_pct':return 100*int(row['expired_shared'])/int(row['eligible'])
        return float(x[c,g,i,k][v])
    rows=[]
    for small,large in [(36,64),(11,100),(36,100)]:
        for m in ('ours','drama','load_plus'):
            for k in ('stable','loss_pct','expired_shared_pct','last','deny_pct'):
                def change(c):
                    return np.array([value(c,large,i,m,k)-value(c,small,i,m,k) for i in SEEDS])
                a=change('shared32');b=change('dedicated')
                d,l,u=interval(a-b)
                rows.append(dict(small=small,large=large,method=m,metric=k,
                     shared32=a.mean(),dedicated=b.mean(),difference=d,low=l,high=u))
    return rows

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',type=Path,default=HERE/'results')
    out=ap.parse_args().out
    data=contrast_rows(out);save(out/'change_by_receiver.csv',data)
    for d in data[:3]:print(d)
