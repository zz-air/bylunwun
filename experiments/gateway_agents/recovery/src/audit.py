"""Independent checks on packed actions, packet-level service, citations and chapter tables."""
from study import BASE,ALL,SEEDS,TEST,SCENES,N,GAP,T,W,BATCHES,generate,seed_for,digest,protocol
from analyze import rows,ci
from pathlib import Path
import csv,re,json,sys
import numpy as np
from supplement import SRC,REPEATS,SCENES as SUPP,NAMES
from networks import load
from policies import fit


def independent(folder,scenes,names,seedbase):
    hdr=json.loads((folder/'protocol.json').read_text())
    assert hdr['methods']==list(names)
    byseed={(r['scene'],r['method'],int(r['seed'])):r for r in rows(folder/'by_seed.csv')}
    metrics={(r['scene'],r['method']):r for r in rows(folder/'summary.csv')}
    main=(seedbase==TEST)
    totals=0
    for kind in scenes:
        chunk=BATCHES[kind] if main else REPEATS
        all_t3=[]
        for seed in SEEDS:
            with np.load(folder/'raw'/f'{kind}_{seed}.npz',allow_pickle=False) as f:
                ok=np.unpackbits(f['ok'],axis=2,bitorder='little').astype(bool)
                via=np.unpackbits(f['via'],axis=2,bitorder='little')
                reports=f['reports']
                if main:meta=f['meta']
            for j in range(chunk):
                tr=generate(seedbase+seed*100+j,N,kind)
                sl=slice(j*N,(j+1)*N)
                if main:
                    assert np.array_equal(meta[sl],np.column_stack(
                        [tr.start,tr.victim,tr.length,tr.fast[:,0],tr.fallback]))
                # Rebuild all trial outcomes from independently indexed service slots.
                ticks=tr.start[:,None]+1+np.arange(W)
                ready=(tr.idle & ~tr.down)[ticks,np.arange(N)[:,None]]
                truth=np.where(via[:,sl].astype(bool),ready[:,:,1],ready[:,:,0])
                assert np.array_equal(truth,ok[:,sl])
            gap=0 if kind=='single' else GAP
            cap=W-gap
            packet=ok[:,:,gap:-2]
            assert packet.shape==(len(names),chunk*N,cap-2)
            st=np.full(packet.shape[:-1],cap,dtype=np.int16)
            first=st.copy()
            seq=np.zeros_like(st)
            for t in range(cap-2):
                y=packet[:,:,t]
                first[y]=np.minimum(first[y],t+2)
                seq=np.where(y,seq+1,0)
                st[(seq==3)&(st==cap)]=t+2
            all_t3.append(st)
            result=dict(stable=st,first=first,by6_pct=(st<=6)*100,
                recover_pct=(st<cap)*100,loss_pct=100*(1-packet.mean(2)),
                updates=reports,ctrl_hops=reports+2*ok.sum(2)+(T-W),
                switches=np.count_nonzero(np.diff(via,axis=2),axis=2))
            for i,name in enumerate(names):
                ref=byseed[kind,name,seed]
                for metric,mat in result.items():
                    assert abs(mat[i].mean()-float(ref[metric]))<1e-8,(kind,name,seed,metric)
            totals+=ok.shape[0]*ok.shape[1]
        together=np.concatenate(all_t3,axis=1)
        for j,name in enumerate(names):
            truth=metrics[kind,name]
            assert abs(float(truth['stable'])-together[j].mean())<1e-10
            if main:
                assert int(truth['p95'])==np.sort(together[j])[int(np.ceil(.95*together.shape[1]))-1]
                assert int(truth['censored'])==int((together[j]==cap).sum())
    return totals


def check_chapter(directory,correct=False):
    p=next(directory.glob('第五章*.md'))
    s=p.read_text()
    source=(directory/'实验计划.md').read_text().split('## 参考文献')[-1].strip()
    # The initial protocol has seven references. The concurrent experiment
    # appends five more; the complete initial reference block must stay intact.
    assert s.split('## 参考文献')[-1].split('<a id="ref-8">')[0].strip()==source
    assert len(re.findall('^@', (directory/'references.bib').read_text(),re.M))==12
    cit=set(re.findall(r'\(#ref-(\d+)\)',s))
    dst=set(re.findall('id="ref-(\\d+)"',s))
    assert cit==dst=={str(j) for j in range(1,13)}
    paths=re.findall(r'!\[.*?\]\((figures/[^)]+)\)',s)
    assert len(paths)==len(set(paths))==16
    for path in paths:
        assert (directory/path).read_bytes()[:4]==b'\x89PNG'
        assert (directory/path).with_suffix('.pdf').read_bytes()[:4]==b'%PDF'
    assert s.split('## 5.7　')[0].count('$$')==18
    assert s.count('$$')==28
    a={(r['scene'],r['method']):r for r in rows(directory/'results/summary.csv')}
    cp={(r['scene'],r['ref']):r for r in rows(directory/'results/paired.csv') if r['metric']=='stable'}
    sp={(r['scene'],r['method']):r for r in rows(directory/'followup/summary.csv')}
    lines=s.splitlines()
    diff=[];count=0
    def validate(number,keys,formatrow):
        nonlocal count
        start=next(j for j,l in enumerate(lines) if l.startswith('**表 5-'+str(number)+'　'))
        idx=next(j for j in range(start+1,len(lines)) if lines[j].startswith('|---'))+1
        for i,k in enumerate(keys):
            old=lines[i+idx].strip('|').split('|')
            values=formatrow(k)
            assert len(values)+1==len(old)
            cells=[old[0].strip()]
            for orig,x in zip(old[1:],values):
                emphasis='**' if orig.strip().startswith('**') else ''
                new=emphasis+x+emphasis
                count+=1
                if orig.strip()!=new:diff.append((number,k,orig.strip(),new))
                cells.append(new)
            lines[i+idx]='| '+' | '.join(cells)+' |'
        assert not lines[idx+len(keys)].startswith('|')
    ff=lambda x,n=3:f'{float(x):.{n}f}'
    signed=lambda x,n=4:f'{float(x):+.{n}f}'.replace('-','−')
    plain=lambda x,n=4:ff(x,n).replace('-','−')
    def m3(k):
        r=a['double',k]
        return [ff(r['first']),ff(r['stable'],4)+' ± '+ff(r['stable_sd'],4),r['p95'],
                ff(r['by6_pct'],2),ff(r['loss_pct'],2),ff(r['updates'],2)]
    def m4(k):
        r=cp['double',k]
        return [plain(r['difference']),f"[{plain(r['ci_low'])}, {plain(r['ci_high'])}]",
                ff(r['percent_reduction'],2)+'%',r['seed_lower']+'/10']
    def m5(k):
        val='参照'
        if k!='ours':
            r=cp['double',k]
            val=f"{signed(-float(r['difference']))} [{plain(-float(r['ci_high']))}, {plain(-float(r['ci_low']))}]"
        return [ff(a['double',k]['stable'],4),val,ff(a['double',k]['loss_pct'],2)]
    def m6(k):
        r=cp[k,'drama']
        val='见表 5-4 的校正区间' if k=='double' else f"{signed(r['difference'],3)} [{plain(r['ci_low'])}, {plain(r['ci_high'])}]"
        return [ff(a[k,key]['stable']) for key in ('dqn','drama','zoo','ours')]+[val]
    def m7(k):return [ff(sp[k,key]['stable']) for key in ('ours','receipt','miss1','miss2','drama','zoo')]
    validate(3,('fixed','dqn','same_rule','full_rule','table_rule','drama','graph_guard','zoo','ours'),m3)
    validate(4,('drama','zoo'),m4)
    validate(5,('ours','no_event','same_rule','no_history','no_table','no_mask','table_rule','no_streak'),m5)
    validate(6,SCENES,m6)
    validate(7,SUPP,m7)
    if diff:
        print('Different cells:',diff)
        if not correct:raise AssertionError('Please inspect the chapter tables')
        p.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(count,'derived chapter cells,',len(paths),'figures,',len(cit),'references')


if __name__=='__main__':
    assert protocol()==json.loads((BASE/'results/protocol.json').read_text())
    assert digest(BASE/'src/supplement.py')==json.loads((BASE/'followup/protocol.json').read_text())['source']
    check_chapter(BASE,'--correct-derived-tables' in sys.argv)
    print('Main policy-trajectories:',independent(BASE/'results',SCENES,tuple(ALL),TEST))
    print('Supplement policy-trajectories:',independent(BASE/'followup',SUPP,NAMES,SRC))
    if '--retrain' in sys.argv:
        for name in ('ours','drama','dqn'):
            p,_=fit(SEEDS[0],ALL[name])
            stored=load(BASE/'results/models'/f'{name}_{SEEDS[0]}.npz')
            assert set(stored)==set(p)
            for key in stored.keys():np.testing.assert_allclose(p[key],stored[key],atol=1e-6)
            print('Independent refit:',name,'OK')
