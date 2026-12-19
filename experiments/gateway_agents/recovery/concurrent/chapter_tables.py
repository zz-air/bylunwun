"""Render/check the numerical tables in §§5.8–5.9 without rounding intermediate values."""
import sys,re
from pathlib import Path
from run_study import BASE,read,protocol

def f(x,p=3):
    return f'{float(x):.{p}f}'.replace('-','−')

def table(title,columns,rows):
    def bar(a):return '| '+' | '.join(a)+' |'
    return '\n'.join(['**'+title+'**','',bar(columns),'|---|'+'---:|'*(len(columns)-1),*(bar(r) for r in rows)])

def tables():
    root=BASE/'results'
    get=lambda k:read(root/(k+'.csv'))
    v={(r['scene'],r['method']):r for r in get('summary')}
    c={(r['scene'],r['ref']):r for r in get('paired') if r['metric']=='stable'}
    u={(int(r['active']),r['method']):r for r in get('load_pairs')}
    b={r['method']:r for r in get('packet_breakdown') if r['scene']=='main'}
    geo={(r['scene'],r['method']):r for r in get('sensitivity/summary')}
    out={}
    names={'home':'静态优先分流','ours':'协同 DQN','dqn':'独立 DQN','drama':'DRAMA 适配版',
           'zoo':'ZooRoute 适配版','drama_plus':'DRAMA 加避让','zoo_plus':'ZooRoute 加避让',
           'history_plus':'历史概率加避让','load_plus':'负载规则加避让',
           'no_queue':'去掉队列状态','no_history':'去掉负载历史','fixed':'固定分配顺序',
           'event':'改用事件通报','periodic':'每 4 时隙通报','attach':'原 DRAMA 权重直接加避让'}
    matrix=[]
    for k in ('home','dqn','drama','zoo','ours','drama_plus','zoo_plus','history_plus','load_plus'):
        r=v['main',k]
        matrix.append([names[k],f(r['first']),f(r['stable'],4)+' ± '+f(r['stable_sd'],4),r['p95'],
                       f(r['last']),f(r['by8_pct'],2),f(r['loss_pct'],2)])
    out[9]=table('表 5-9　36 网关并发故障下的恢复表现',
            ['方法','首包用时','各源平均用时 ± 标准差','源级 P95','最晚源用时','8 时隙内全恢复（%）','丢包率（%）'],matrix)
    out[10]=table('表 5-10　评价窗口内未及时到达的原因，占全部纳入评价指令的百分比',
        ['方法','接入失败','缓存溢出','等待后遇断链','等待后仍忙','超过截止时刻','合计'],
        [[names[k],*[f(b[k][m+'_pct']) for m in ('access','overflow','expired_down','expired_busy','deadline')],
          f(v['main',k]['loss_pct'])] for k in ('dqn','drama','zoo','ours','drama_plus','load_plus')])
    matrix=[]
    for k in ('ours','dqn','fixed','no_queue','no_history','periodic','event','drama_plus','load_plus'):
        r=v['main',k]
        if k=='ours':delta='参照'
        else:
            q=c['main',k]
            delta=f(-float(q['difference']),4)+' ['+f(-float(q['ci_high']),4)+', '+f(-float(q['ci_low']),4)+']'
        matrix.append([names[k],f(r['stable'],4),delta,f(r['excess_pct'],2),f(r['loss_pct'],2),f(r['reports'],2)])
    out[11]=table('表 5-11　普通 DQN 的消融与相同调度下的替换实验',
        ['方法','平均用时','相对协同 DQN 的差值与 95% 区间','重复选择（%）','丢包率（%）','平均通报数'],matrix)
    matrix=[]
    for s in ('g11','g25','main','g64','g88','g100'):
        r=v[s,'ours']
        matrix.append([r['gateways'],r['active']+' / '+r['relays'],r['failed'],
             *[f(v[s,k]['stable']) for k in ('drama','zoo','ours','drama_plus')],
             f(c[s,'drama']['reduction_pct'],2)+'%',f(r['last'])])
    out[12]=table('表 5-12　相同权重在六档网关规模下的表现，时间单位为时隙',
       ['网关总数','源 / 中继','故障出口','DRAMA','ZooRoute','协同 DQN','DRAMA 加避让','较 DRAMA 缩短','协同 DQN 最晚源'],matrix)
    matrix=[]
    for i in (1,4,7,10,14):
        a=u[i,'ours'];d=u[i,'drama']
        matrix.append([str(i),f(d['stable']),f(a['stable']),f(d['difference'])+' ['+f(d['ci_low'])+', '+f(d['ci_high'])+']',
                       f(d['excess_pct'],2),f(a['excess_pct'],2)])
    out[13]=table('表 5-13　固定 36 个网关时的配对负荷实验，每档 1,280 条轨迹',
       ['活跃源数','DRAMA 用时','协同 DQN 用时','协同 DQN 减 DRAMA 与 95% 区间','DRAMA 重复选择（%）','协同 DQN 重复选择（%）'],matrix)
    matrix=[]
    for s,title in [('one_down','随机 1 个出口'),('two_down','随机 2 个出口'),('main','随机 4 个出口'),
                   ('cluster','相邻 4 个出口'),('loss15','随机 4 个出口，通报丢失 15%')]:
        matrix.append([title,*[f(v[s,k]['stable']) for k in ('dqn','drama','ours','drama_plus')],
                       f(c[s,'drama']['reduction_pct'],2)+'%',f(v[s,'ours']['excess_pct'],2)])
    out[14]=table('表 5-14　不同中断及控制信道条件下的平均恢复用时',
       ['条件','独立 DQN','DRAMA','协同 DQN','DRAMA 加避让','较 DRAMA 缩短','协同 DQN 重复选择（%）'],matrix)
    matrix=[]
    for s,title in [('grid36','6×6 网格'),('grid100','10×10 网格')]:
        q=geo[s,'drama']
        matrix.append([title,*[f(geo[s,k]['stable']) for k in ('drama','zoo','ours','drama_plus','load_plus')],
                      f(q['reduction_pct'],2)+'%', '['+f(q['low'])+', '+f(q['high'])+']'])
    out[15]=table('表 5-15　合成网格上的迁移结果，时间单位为时隙',
       ['布局','DRAMA','ZooRoute','协同 DQN','DRAMA 加避让','负载规则加避让','较 DRAMA 缩短','差值的 95% 区间'],matrix)
    return out


def check():
    p=next(BASE.parent.glob('第五章*.md'))
    text=p.read_text()
    cells=0
    for i,t in tables().items():
        assert text.count(t)==1,('Table mismatch',i)
        cells+=sum(line.count('|')-2 for line in t.splitlines()[4:])
    print(f'{cells} derived fields in new chapter tables, all match.')
    refs=[int(x) for x in re.findall(r'id="ref-(\d+)"',text)]
    assert refs==list(range(1,13))
    assert set(map(int,re.findall(r'\(#ref-(\d+)\)',text)))==set(refs)
    assert [int(x) for x in re.findall(r'\*\*表 5-(\d+)　',text)]==list(range(1,19))
    assert [int(x) for x in re.findall(r'\*图 5-(\d+)　',text)]==list(range(1,17))
    assert [int(x) for x in re.findall(r'\\tag\{5-(\d+)\}',text)]==list(range(1,15))
    print('12 references, 18 tables, 16 captions and 14 equations in order.')


if __name__=='__main__':check()
