"""Descriptive cross-study diagnostic. No pooling across experimental designs."""
import json
import numpy as np
from run_study import BASE,Path,SEEDS,names,save,GAP,CAP,W
from traffic import metrics


def get(root=BASE):
    folder=root.parent/'results'
    order=json.loads((folder/'protocol.json').read_text())
    rows=[]
    for mode in ('four','concurrent'):
        old=(mode=='four')
        indices=[(order['methods'] if old else names('main')).index(k) for k in ('ours','drama')]
        act=[];time=[]
        for seed in (order['seeds'] if old else SEEDS):
            path=(folder/'raw'/f'double_{seed}.npz' if old else
                  root/'results/raw'/f'main_{seed}.npz')
            with np.load(path,allow_pickle=False) as dat:
                if old:
                    a,d=[np.unpackbits(dat[k][indices],axis=-1,bitorder='little') for k in ('via','ok')]
                    d=d*2
                else:
                    x=dat['packed'][indices]
                    a,d=[y.reshape(2,-1,W) for y in (x&63,x>>6)]
                act.append(a[:,:,GAP:GAP+3])
                times=np.stack([metrics(a[i,:,None,:],d[i,:,None,:])[1][:,0] for i in range(2)])
                time.append(times)
        a=np.concatenate(act,1)
        t=np.concatenate(time,1)
        rows.append(dict(study=mode,source_records=t.shape[1],
              same_decisions=int(np.count_nonzero(a[0]==a[1])),
              total_decisions=a[0].size,same_pct=100*np.mean(a[0]==a[1]),
              earlier=(t[0]<t[1]).sum(),equal=(t[0]==t[1]).sum(),later=(t[0]>t[1]).sum(),
              equal_pct=100*np.mean(t[0]==t[1]),ours=t[0].mean(),drama=t[1].mean()))
    return rows

if __name__=='__main__':
    data=get()
    save(BASE/'results/agreement.csv',data)
    for x in data:print(x)
