"""Recheck matched windows, competing candidates and the cost of the second outage."""
from study_fixed import (HERE,SEEDS,N,W,GAP,K,GROUPS,SIZES,SECOND,read,save,file,
                         dimensions,Path,protocol,argparse,json,np)
from validate_fixed import scores
from summarize import interval
from fixed_load import NETWORKS,ACTIVE,contract,estimates


def overlap():
    # A uniformly picked active source and a uniformly picked candidate.
    # The other active sources are sampled without replacement.
    rows=[]
    for g in NETWORKS:
        _,s,r,_=dimensions(SIZES[g])
        homes=np.arange(s)*r//s
        physical=(homes[:,None]+np.arange(K)-K//2)%r
        count=np.bincount(physical.ravel(),minlength=r)
        expected=(count*(count-1)).sum()/(s*K)
        check=np.mean([sum(int(j in row) for row in physical)-1 for j in physical.ravel()])
        np.testing.assert_allclose(expected,check)
        rows.append(dict(gateways=g,roster=s,relays=r,candidates=K,
             peers_full=expected,peers_14=expected*(ACTIVE-1)/(s-1)))
    return rows


def raw(root,case,g,seed):
    with np.load(file(root,case,g,seed),allow_pickle=False) as z:
        return z['packets'][:,:2*N],z['activity'][:,:2*N]


def summary(v,key):
    d,l,h=interval(np.array(v))
    return {key:d,key+'_low':l,key+'_high':h}


def verify(root):
    assert protocol()==json.loads((root/'protocol.json').read_text())
    assert contract(root)==json.loads((root/'fixed_load'/'protocol.json').read_text())
    data={(r['case'],int(r['gateways']),r['method']):r for r in read(root/'summary.csv')}
    paired={(int(r['gateways']),r['alternative'],r['method'],r['metric']):r
            for r in read(root/'comparisons.csv')}
    def close(a,b):np.testing.assert_allclose(float(a),float(b),atol=1e-9,rtol=1e-10)
    for r in read(root/'loss_breakdown.csv'):
        q=data[r['case'],int(r['gateways']),r['method']]
        close(sum(float(r[f+'_pct']) for f in ('access','overflow','expired_link',
                   'expired_background','expired_shared','deadline')),q['loss_pct'])
        close(float(r['immediate_pct'])+float(r['waited_pct']),100-float(q['loss_pct']))
    # The cohorts must be an exact decomposition, also on the stored seed means.
    rows=[]
    for r in read(root/'fixed_load'/'by_seed.csv'):
        for k in ('gateways','active','seed'):r[k]=int(r[k])
        for k in ('only14','same14_under_full','full','added_traffic','cohort_minus_full'):
            r[k]=float(r[k])
        rows.append(r)
    other=estimates(rows,root)
    saved=read(root/'fixed_load'/'summary.csv')
    assert len(other)==len(saved)==48
    for x,y in zip(other,saved):
        for k in x:
            if isinstance(x[k],str):assert x[k]==y[k]
            else:close(x[k],y[k])
    outage=[];details=[];windows=[]
    for g in SIZES:
        short={}
        for i in SEEDS:
            for case in ('shared32','no_second'):
                a,h=raw(root,case,g,i)
                t,m=scores(a,h)
                for k in SECOND:
                    j=GROUPS[case][2].index(k)
                    for key in ('stable','loss_pct'):
                        short[i,case,k,key]=float(m[key][j])
            for k in SECOND:
                for key in ('stable','loss_pct'):
                    yes=short[i,'shared32',k,key]
                    no=short[i,'no_second',k,key]
                    details.append(dict(gateways=g,seed=i,method=k,metric=key,shock_on=yes,
                                          shock_off=no,penalty=yes-no))
        for key in ('stable','loss_pct'):
            v={}
            for k in SECOND:
                yes,no=[np.array([short[i,c,k,key] for i in SEEDS])
                           for c in ('shared32','no_second')]
                v[k]=yes-no
                ref=paired[g,'no_second',k,key]
                close(yes.mean(),ref['shared32']);close(no.mean(),ref['other'])
                for x,y in zip(interval(v[k]),('difference','low','high')):close(x,ref[y])
            for k in SECOND:
                outage.append(dict(gateways=g,method=k,metric=key,
                     **summary(v[k],'penalty'),**summary(v['ours']-v[k],'ours_minus_method')))
        for c in (16,32):
            long=f'long{c}'
            if g not in GROUPS[long][-1]:continue
            sc=f'shared{c}'
            keys=GROUPS[long][2]
            for i in SEEDS:
                x,h=raw(root,long,g,i)
                a,b=raw(root,sc,g,i)
                indices=[GROUPS[sc][2].index(k) for k in keys]
                # The final dispatch of the short sequence uses a special flush
                # slot. Only slots 24..61 affect the short T3 and loss metrics.
                np.testing.assert_array_equal(a[indices,:,:,:-1],x[:,:,:,:W//2-1])
                np.testing.assert_array_equal(b[indices,:,:W],h[:,:,:W])
                t=scores(x,h)[0]
                u=scores(a[indices],b[indices])[0]
                np.testing.assert_array_equal(np.minimum(t,W-GAP),u)
                if i==SEEDS[0]:s=[];l=[]
                s.append(u);l.append(t)
            for j,k in enumerate(keys):
                m,n=[np.stack(z)[:,j] for z in (s,l)]
                vals=dict(gateways=g,resources=c,method=k,records=m.size)
                for limit,x in [(40,m),(120,n)]:
                    vals['mean'+str(limit)]=x.mean()
                    vals['capped_pct'+str(limit)]=100*(x==limit).mean()
                    vals['p95_'+str(limit)]=int(np.quantile(x,.95,method='inverted_cdf'))
                close(n.mean(),data[long,g,k]['stable'])
                if c==32 and k in SECOND:close(m.mean(),paired[g,'no_second',k,'stable']['shared32'])
                if c==16:close(m.mean(),data[sc,g,k]['stable'])
                vals.update(summary((n-m).mean((1,2)),'increment'))
                windows.append(vals)
    return [('overlap',overlap()),('outage_by_seed',details),
            ('outage_cost',outage),('matched_windows',windows)]


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',type=Path,default=HERE/'results')
    ap.add_argument('--check',action='store_true')
    a=ap.parse_args()
    for name,r in verify(a.out):
        p=a.out/(name+'.csv')
        if a.check:
            saved=read(p)
            assert len(saved)==len(r)
            for u,v in zip(saved,r):
                assert set(u)==set(v)
                for k,x in v.items():
                    if isinstance(x,str):assert x==u[k]
                    else:np.testing.assert_allclose(float(u[k]),x,rtol=1e-10,atol=1e-9)
        else:save(p,r)
        print('checked' if a.check else 'wrote',p.name,len(r),'rows')

if __name__=='__main__':main()
