"""Render absolute performance curves, resource controls and censoring check."""
from study_fixed import HERE,read,SIZES,SEEDS,np
from plots import (begin,finish,point,line,text,rect,INK,MUTE,TEAL,BLUE,ORANGE,
                   GRID,WHITE,GRAY,PALE,axes,legend,labels,color,shape)
import figures as g
from reportlab.lib.colors import HexColor

RES=HERE/'results'
val={(r['case'],int(r['gateways']),r['method']):r for r in read(RES/'summary.csv')}
sweep={(int(r['gateways']),r['metric']):r for r in read(RES/'capacity_sweep.csv') if r['method']=='ours'}
occ={int(r['gateways']):r for r in read(RES/'occupancy.csv')
        if r['method']=='ours' and r['case']=='shared32'}
xs=list(SIZES)
VIOLET='#864F7A'

def trace(pts,col,form=0,dash=(),w=1.5):
    for p,q in zip(pts,pts[1:]):line(*p,*q,col,w,dash)
    for x,y in pts:
        if form==3:
            point(x,y,3.9,col);point(x,y,2.25,WHITE)
        else:point(x,y,2.8,col,form)

def scale():
    begin('fig13_shared_backhaul',298,'固定回传资源下的稳定恢复时间和丢包率')
    line(311,41,311,268)
    legend(['ours','drama','zoo'],[127,253,390],20)
    for j,(metric,title,ticks,lo,hi) in enumerate([
         ('stable','(a)   平均稳定恢复用时（时隙）',[5,10,15,20,25],4,25),
         ('loss_pct','(b)   丢包率（%）',[10,20,30,40,50,60,70],10,70)]):
        offset=311*j
        text(offset+155,49,title,12,INK,True,'center')
        xx,yy=axes(offset+39,offset+286,66,235,xs,ticks,min(xs),max(xs),lo,hi,str)
        for method in ['zoo','drama','ours']:
            series=[val['shared32',n,method] for n in xs]
            coords=[(xx(n),yy(float(r[metric]))) for n,r in zip(xs,series)]
            col=color[method]
            for n,r in zip(xs,series):
                x=xx(n);a=yy(float(r[metric+'_low']));b=yy(float(r[metric+'_high']))
                line(x,a,x,b,col,1)
                for y in [a,b]:line(x-1.9,y,x+1.9,y,col,.85)
            if method=='drama':trace(coords,BLUE,1,(),1.55)
            else:trace(coords,col,shape[method],(),1.9)
            if method=='ours':
                for n,(x,y),r in zip(xs,coords,series):
                    if n not in (36,64,100):continue
                    text(x,y+14.2,f"{float(r[metric]):.{3 if j==0 else 2}f}",9.1,TEAL,True,'center',True)
        text(offset+158,270,'网关总数',10.5,MUTE,False,'center')
    text(310,290,'每时隙 32 个接收机会。误差线表示按 10 个训练种子计算的 95% 区间。',10,MUTE,False,'center')
    finish()


def resources():
    begin('fig14_capacity',298,'资源数量与分配方式对网关扩容的影响')
    for x,s,col,form,ds in [(60,'独立申请 16',ORANGE,2,()),(190,'独立申请 32',TEAL,0,()),
                      (316,'独立申请 64',BLUE,1,()),(443,'统一分配 32',VIOLET,3,(4,2))]:
        line(x,17,x+21,17,col,1.7,ds)
        point(x+10,17,3,col,form if form<3 else 0)
        if form==3:point(x+10,17,1.6,WHITE)
        text(x+28,21,s,10.6)
    line(311,40,311,266)
    for j,(metric,title,ticks,lo,hi) in enumerate([
     ('stable','(a)   协同 DQN 平均恢复用时（时隙）',[5,10,15,20,25],4,25),
     ('deny_pct','(b)   申请后未获得服务的比例（%）',[0,10,20,30,40,50,60],0,65)]):
        offset=311*j
        text(offset+155,49,title,11.7,INK,True,'center')
        xx,yy=axes(offset+39,offset+286,66,235,xs,ticks,min(xs),max(xs),lo,hi,str)
        for case,col,form in [('shared16',ORANGE,2),('shared64',BLUE,1),
                              ('pooled32',VIOLET,3),('shared32',TEAL,0)]:
            coords=[(xx(n),yy(float(sweep[n,metric][case]))) for n in xs]
            trace(coords,col,form,(4,2) if case=='pooled32' else (),1.75)
        text(offset+165,270,'网关总数',10.5,MUTE,False,'center')
    text(310,290,'同一规模下共用业务和链路抽样，每个规模 1,280 条配对轨迹。',10,MUTE,False,'center')
    finish()


def windows():
    begin('fig16_window',284,'100 网关重载下的观察窗口检验')
    raw=read(RES/'distribution.csv')
    text(14,20,'(a)   仍未恢复的源占比（%）',12,INK,True)
    text(329,20,'(b)   截止时刻对平均用时的影响',12,INK,True)
    line(310,10,310,246)
    xx,yy=axes(39,289,50,211,[0,20,40,60,80,100,120],[0,20,40,60,80,100],0,120,0,100,str)
    line(xx(40),45,xx(40),211,GRAY,1,(3,2))
    text(xx(40),39,'原观察窗',9.8,MUTE,False,'center')
    for k,col in [('long16',ORANGE),('long32',TEAL)]:
        data=[r for r in raw if r['case']==k and r['gateways']=='100' and r['method']=='ours']
        pts=[(xx(0),yy(100))]
        for r in data:
            x=xx(1+int(r['slots']));y=yy(100-float(r['recovered_pct']))
            pts.extend([(x,pts[-1][1]),(x,y)])
        for p,q in zip(pts,pts[1:]):line(*p,*q,col,1.55)
        a=100-float(next(r for r in data if r['slots']=='39')['recovered_pct'])
        point(xx(40),yy(a),3,col)
        text(xx(40)+9,yy(a)-6,f'{a:.2f}%',10,col,True,'left',True)
    text(165,247,'二次故障后经过的时隙数',10.6,MUTE,False,'center')
    text(341,46,'接收机会',10.2,MUTE)
    text(464,46,'40 时隙',10.2,MUTE,False,'center')
    text(562,46,'120 时隙',10.2,MUTE,False,'center')
    line(334,57,600,57,GRID,1)
    for j,(short,long,col,num) in enumerate([('shared16','long16',ORANGE,16),('shared32','long32',TEAL,32)]):
        y=81+j*84
        point(350,y-4,4,col)
        text(363,y,f'{num} 个',11.1,col,True)
        small=float(sweep[100,'stable'][short])
        large=float(val[long,100,'ours']['stable'])
        for v,x in [(small,464),(large,562)]:
            text(x,y,f'{v:.3f}',11,INK,True,'center',True)
            rect(x-36,y+12,72,7,'#E5EBEF')
            rect(x-36,y+12,72*v/32,7,col)
        text(342,y+40,f'延长观察后增加 {large-small:.3f} 个时隙',10.5,MUTE)
        line(334,y+53,600,y+53,GRID,.7)
    text(310,273,'协同 DQN 在两种观察窗内使用同一批流量，未恢复的源按各自窗口上限计。',10,MUTE,False,'center')
    finish()


def cohort():
    a={(int(r['gateways']),r['metric']):r for r in read(RES/'fixed_load/summary.csv')
        if r['case']=='shared32' and r['method']=='ours'}
    begin('fig15_active_sources',306,'固定接收资源下并发量对原有源的影响')
    for x,col,lab,symbol in [(108,TEAL,'仅 14 个源发送',0),(308,BLUE,'全体源发送，仍跟踪这 14 个源',1)]:
        line(x,17,x+21,17,col,1.8)
        point(x+10.5,17,3,col,symbol)
        text(x+29,21,lab,10.7,INK)
    line(311,41,311,269)
    counts=[36,64,88,100]
    for j,(key,title,yt,low,high) in enumerate([
         ('stable','(a)   平均稳定恢复用时（时隙）',[5,7,9,11,13],5,14),
         ('loss_pct','(b)   丢包率（%）',[15,20,25,30,35,40,45,50],15,51)]):
        off=j*311
        text(off+155,49,title,12,INK,True,'center')
        xx,yy=axes(off+40,off+283,66,235,counts,yt,36,100,low,high,str)
        for k,col,form in [('same14_under_full',BLUE,1),('only14',TEAL,0)]:
            pts=[(xx(n),yy(float(a[n,key][k]))) for n in counts]
            trace(pts,col,form,(),1.95)
            for n,(x,y) in zip(counts,pts):
                if n==36 and k=='same14_under_full':continue
                lab=f"{float(a[n,key][k]):.3f}" if j==0 else f"{float(a[n,key][k]):.2f}"
                text(x+(19 if n==36 else 0),y+(14.5 if k=='only14' else -7.3),
                        lab,9.45,col,True,'center',True)
        text(off+162,270,'网关总数',10.5,MUTE,False,'center')
    text(310,294,'全体源发送时，各档依次有 14、25、35、40 个活跃源。每个规模比较同一批轨迹中的 14 个源。',10,MUTE,False,'center')
    finish()


if __name__=='__main__':scale();resources();cohort();windows()
