"""Chapter figures, drawn from locked CSVs and the first recorded layouts."""
import sys,math
from pathlib import Path
import numpy as np
from run_study import BASE,read,generate,test_seed,SEEDS,N
sys.path.insert(0,str(BASE.parent/'src'))
import figures as g
from figures import (begin,finish,point,line,text,rect,INK,MUTE,TEAL,BLUE,ORANGE,
                     GRID,WHITE,GRAY,PALE)
ROOT=BASE/'results'
rows=lambda name:read(ROOT/(name+'.csv'))
summary={(v['scene'],v['method']):v for v in rows('summary')}
pair={(v['scene'],v['ref']):v for v in rows('paired') if v['metric']=='stable'}
load={(int(v['active']),v['method']):v for v in rows('load_pairs')}
labels={'ours':'协同 DQN','drama':'DRAMA 适配','zoo':'ZooRoute 适配',
        'dqn':'独立 DQN','drama_plus':'DRAMA 加避让','load_plus':'负载规则加避让'}
color={'ours':TEAL,'drama':BLUE,'zoo':ORANGE,'dqn':GRAY,'drama_plus':'#93567B'}
shape={'ours':0,'drama':1,'zoo':2,'dqn':2,'drama_plus':1}
SCALES=['g11','g25','main','g64','g88','g100']
LINK='#CFDAE2'
WARM='#F6E4D9'

def legend(keys,xx,y):
    for k,x in zip(keys,xx):
        line(x,y-3.5,x+21,y-3.5,color[k],1.75,(4,3) if k=='dqn' else ())
        point(x+10.5,y-3.5,3,color[k],shape[k])
        text(x+26,y,labels[k],10.8,INK)

def sqlegend(x,y,s,col,kind=0):
    point(x,y-3,4.3,col,kind)
    text(x+9,y,s,10.4,MUTE)

def plot_line(k,coordinates,markers=True):
    for (x,y),(u,v) in zip(coordinates,coordinates[1:]):
        line(x,y,u,v,color[k],1.9,(3.5,2.2) if k=='dqn' else ())
    if markers:
        for x,y in coordinates:point(x,y,2.75,color[k],shape[k])

def axes(left,right,top,bottom,xt,yt,xmin,xmax,ymin,ymax,xf,yf=str):
    xx=lambda t:left+(t-xmin)*(right-left)/(xmax-xmin)
    yy=lambda t:bottom-(t-ymin)*(bottom-top)/(ymax-ymin)
    for val in yt:
        y=yy(val)
        line(left,y,right,y,GRID,.7)
        text(left-7,y+3.8,yf(val),10,MUTE,False,'right',True)
    for t in xt:
        x=xx(t)
        line(x,bottom,x,bottom+4,GRAY,.7)
        text(x,bottom+17,xf(t),10.3,MUTE,False,'center',True)
    line(left,top,left,bottom,GRAY,.8);line(left,bottom,right,bottom,GRAY,.8)
    return xx,yy


def overview():
    begin('fig08_gateways',318,'并发拓扑与网关数量')
    text(14,21,'(a)   36 个网关的候选关系',13,INK,True)
    text(310,21,'(b)   六档规模的角色构成',13,INK,True)
    line(289,10,289,301)
    tr=generate(test_seed(SEEDS[0],0),N,'main')
    cx,cy=144,153
    def pos(i,rad):
        a=i*2*math.pi/tr.r-math.pi/2
        return cx+rad*math.cos(a),cy+rad*math.sin(a)
    for i in range(tr.r):line(cx,cy,*pos(i,74),LINK,.7)
    for i in range(tr.s):
        for j in tr.links[0,i]:line(*pos(tr.home[0,i],111),*pos(j,74),LINK,.7)
    src=int(np.argmin(tr.home[0]))
    for j in tr.links[0,src]:line(*pos(tr.home[0,src],111),*pos(j,74),BLUE,1.45)
    for i in range(tr.r):
        x,y=pos(i,74)
        ok=i not in tr.victims[0]
        point(x,y,5.2,TEAL if ok else ORANGE,1)
        if not ok:
            for dy in (2.6,-2.6):line(x-2.6,y-dy,x+2.6,y+dy,WHITE,1)
    for i in tr.home[0]:point(*pos(i,111),5.2,BLUE)
    point(cx,cy,12,INK);text(cx,cy+4,'B',12,WHITE,True,'center',True)
    for x,col,label,form in [(28,BLUE,'发送源',0),(105,TEAL,'中继',1),(170,ORANGE,'失效出口',1)]:
        sqlegend(x,283,label,col,form)
    text(144,305,'蓝线标出一个源的 5 个候选中继',10.4,MUTE,False,'center')
    for j,(col,lab,x) in enumerate([(BLUE,'发送源',316),(TEAL,'中继',393),(INK,'接收端 B',459)]):
        sqlegend(x,44,lab,col,1)
    for j,key in enumerate(SCALES):
        v=summary[key,'ours']
        t,s,r=[int(v[k]) for k in ('gateways','active','relays')]
        y=70+j*37
        if key=='main':rect(302,y-16,304,33,PALE)
        text(337,y+4,str(t),12,INK,key=='main','right',True)
        x=347
        for count,col in [(s,BLUE),(r,TEAL),(1,INK)]:
            rect(x,y-6.6,1.72*count,13.2,col)
            x+=1.72*count
        text(600,y+4,f'{s} + {r} + 1',10.5,INK,key=='main','right',True)
    line(310,278,605,278)
    text(310,299,'各源的候选数量固定，邻近源共享部分中继。',10.6,MUTE)
    finish()


def learning():
    begin('fig09_convergence',285,'多源训练过程与稳定恢复分布')
    text(14,21,'(a)   验证集平均恢复用时（时隙）',12.5,INK,True)
    text(325,21,'(b)   测试集已稳定恢复的源占比（%）',12.5,INK,True)
    line(308,10,308,239)
    xx,yy=axes(41,286,43,200,[1,10,20,30,40],[5,6,7,8,9,10,11],1,40,5,11,str)
    data=rows('training')
    for key in ('drama','dqn','ours'):
        v=[(j,np.mean([float(r['val_stable']) for r in data if r['method']==key
                   and r['block']==str(j)])) for j in [1]+list(range(5,41,5))]
        plot_line(key,[(xx(x),yy(y)) for x,y in v])
    text(165,237,'训练批次',10.5,MUTE,False,'center')
    xx,yy=axes(356,597,43,200,[4,8,12,16,20],[0,20,40,60,80,100],3,20,0,100,str)
    vals=rows('distribution')
    for k in ('zoo','drama','ours'):
        pts=[(xx(3),yy(0))]
        for row in vals:
            if row['scene']!='main' or row['method']!=k or int(row['t'])>20:continue
            x=xx(int(row['t']));y=yy(float(row['source_pct']))
            pts+=[(x,pts[-1][1]),(x,y)]
        plot_line(k,pts,False)
    text(475,237,'距二次中断的时隙数',10.5,MUTE,False,'center')
    legend(['ours','drama','dqn','zoo'],[68,185,317,439],268)
    finish()


def mechanism():
    begin('fig10_conflicts',291,'相同选路器接入轮转避让前后')
    text(99,21,'(a)   各源平均恢复用时（时隙）',12.5,INK,True)
    text(375,21,'(b)   同槽重复选择比例（%）',12.5,INK,True)
    keys=[('dqn','ours','普通 DQN'),('drama','drama_plus','DRAMA 适配'),
          ('zoo','zoo_plus','ZooRoute 适配'),('history','history_plus','历史概率规则'),
          ('load','load_plus','负载规则')]
    for i,(_,_,lab) in enumerate(keys):text(87,62+37*i,lab,10.6,INK,i==0,'right')
    for l,r,metric,limit,marks in [(114,319,'stable',18,[0,3,6,9,12,15,18]),
                                      (377,588,'excess_pct',45,[0,10,20,30,40])]:
        xx=lambda z:l+(r-l)*z/limit
        for z in marks:
            line(xx(z),36,xx(z),221,GRID,.65)
            text(xx(z),237,str(z),9.8,MUTE,False,'center',True)
        for i,(a,b,_) in enumerate(keys):
            y=58+37*i
            u,v=[float(summary['main',k][metric]) for k in (a,b)]
            line(xx(v),y,xx(u),y,'#A7B9C4',2.6)
            point(xx(u),y,3.4,BLUE,1);point(xx(v),y,3.7,TEAL)
            text(xx(v)-7,y-5.4,f'{v:.2f}',9.7,TEAL,True,'right',True)
            text(xx(u)+7,y+10.2,f'{u:.2f}',9.7,BLUE,True,'left',True)
    sqlegend(198,270,'独立选路',BLUE,1);sqlegend(320,270,'加入轮转避让',TEAL)
    finish()


def scale_plot():
    begin('fig11_scale',279,'网关规模与源竞争强度')
    text(12,20,'(a)   网关总数与平均恢复用时',12.6,INK,True)
    text(325,20,'(b)   固定 36 个网关，改变活跃源数',12.6,INK,True)
    line(308,10,308,235)
    for j,xv in enumerate([[11,25,36,64,88,100],[1,4,7,10,14]]):
        base=310*j
        text(base+18,41,'时隙',10.1,MUTE)
        xx,yy=axes(base+40,base+288,49,194,xv,[5,5.5,6,6.5,7],min(xv),max(xv),5,7,str)
        for key in ('drama','ours'):
            vals=[float((summary[z,key] if j==0 else load[x,key])['stable']) for z,x in
                  zip(SCALES,xv)]
            plot_line(key,[(xx(x),yy(y)) for x,y in zip(xv,vals)])
        text(base+165,232,('网关总数','活跃源数')[j],10.8,MUTE,False,'center')
    legend(['ours','drama'],[177,320],262)
    finish()


def grids():
    begin('fig12_streets',336,'平面候选邻域的迁移验证')
    v={(r['scene'],r['method']):float(r['stable']) for r in rows('sensitivity/summary')}
    line(309,9,309,291)
    for j,(name,side,s,r) in enumerate([('grid36',6,14,21),('grid100',10,40,59)]):
        base=j*310
        title='(a)   6 × 6 网格，14 个源' if not j else '(b)   10 × 10 网格，40 个源'
        text(base+154,21,title,12.5,INK,True,'center')
        with np.load(ROOT/'sensitivity'/'raw'/f'{name}_{SEEDS[0]}.npz',allow_pickle=False) as f:
            positions=f['positions'][0]
            links=f['links'][0]
        x=lambda u:base+160+192*((u%side)/(side-1)-.5)
        y=lambda u:142+192*((u//side)/(side-1)-.5)
        targets=positions[s:s+r]
        for pos,table in zip(positions[:s],links):
            for k in table:line(x(pos),y(pos),x(targets[k]),y(targets[k]),LINK,.72)
        p=positions[0]
        for k in links[0]:line(x(p),y(p),x(targets[k]),y(targets[k]),BLUE,1.55)
        for i,u in enumerate(positions[:-1]):
            point(x(u),y(u),4.7-j*.8,BLUE if i<s else TEAL,int(i>=s))
        p=positions[-1]
        point(x(p),y(p),7.3,INK)
        text(x(p),y(p)+3,'B',9,WHITE,True,'center',True)
        for b,key in enumerate(('drama','ours')):
            col=color[key];tx=base+85+b*137
            text(tx,265,labels[key],10.8,col,False,'center')
            text(tx,282,f'{v[name,key]:.3f}',12.3,col,True,'center',True)
    line(16,297,603,297)
    sqlegend(52,319,'发送源',BLUE);sqlegend(132,319,'中继',TEAL,1)
    text(200,319,'蓝线标出首个源的候选关系。图下列出各源平均恢复时隙数。',10.2,MUTE)
    finish()


if __name__=='__main__':
    overview();learning();mechanism();scale_plot();grids()
