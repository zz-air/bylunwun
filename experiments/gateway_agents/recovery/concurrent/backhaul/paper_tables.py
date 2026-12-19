"""Generate or validate the new tables from source CSVs with full precision."""
from study_fixed import HERE,read,SIZES
from chapter_tables import table,f

def tables_fixed():
    out={}
    root=HERE/'results'
    readrows=lambda name:read(root/(name+'.csv'))
    a={(r['case'],int(r['gateways']),r['method']):r for r in readrows('summary')}
    c={int(r['gateways']):r for r in readrows('paired') if r['case']=='shared32' and r['metric']=='stable' and r['ref']=='drama'}
    u={int(r['gateways']):r for r in readrows('capacity_sweep') if r['method']=='ours' and r['metric']=='stable'}
    p={int(r['gateways']):r for r in readrows('comparisons') if r['method']=='ours' and r['metric']=='stable' and r['alternative']=='no_second'}
    data=[]
    for g in SIZES:
        v=a['shared32',g,'ours']
        data.append([str(g),*[f(a['shared32',g,m]['stable']) for m in ('dqn','drama','zoo','ours')],
              v['p95'],f(a['shared32',g,'drama']['loss_pct'],2),f(v['loss_pct'],2),f(c[g]['reduction_pct'],2)+'%'])
    out[16]=table('表 5-16　每时隙 32 个共享接收机会下的稳定恢复用时和丢包率',
       ['网关数','独立 DQN','DRAMA','ZooRoute','协同 DQN','协同 P95','DRAMA 丢包（%）','协同丢包（%）','协同较 DRAMA 用时缩短'],data)
    data=[]
    for g in SIZES:
        data.append([str(g),*[f(u[g][k]) for k in ('shared16','shared32','shared64','pooled32')],
                 f(p[g]['other']),f(p[g]['difference'])])
    out[17]=table('表 5-17　接收资源和分配方式对协同 DQN 平均恢复用时的影响',
        ['网关数','独立申请 16','独立申请 32','独立申请 64','统一分配 32','独立申请 32 无二次故障','二次故障额外用时'],data)
    if (root/'retrained/summary.csv').exists():
        fit={(int(r['gateways']),r['method']):r for r in readrows('retrained/summary') if r['metric']=='stable'}
        data=[]
        for g in [36,64,100]:
            v=fit[g,'drama']
            data.append([str(g),f(fit[g,'ours']['original']),*[f(fit[g,k]['retrained']) for k in ('ours','dqn','drama','drama_plus')],
                        f(v['reduction_pct'],2)+'%','['+f(v['ours_low'])+', '+f(v['ours_high'])+']'])
        out[18]=table('表 5-18　固定接收资源下重新训练后在不同规模上的表现',
            ['网关数','原权重协同 DQN','重训协同 DQN','重训独立 DQN','重训 DRAMA','重训 DRAMA 加避让','重训后较 DRAMA 缩短','重训后差值的 95% 区间'],data)
    return out

if __name__=='__main__':
    text=next(HERE.parents[1].glob('第五章*.md')).read_text()
    t=tables_fixed()
    assert len(t)==3
    fields=0
    for j,s in t.items():
        assert text.count(s)==1,('table',j)
        fields+=sum(r.count('|')-2 for r in s.splitlines()[4:])
    print('Verified',fields,'fields for Tables 5-16 to 5-18.')
