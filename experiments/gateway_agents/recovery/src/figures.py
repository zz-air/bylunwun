"""Publication figures from the locked CSVs. Optional dependency ReportLab & pdftoppm.
On other OSs set CN_REGULAR and CN_BOLD to CJK TrueType files, index 0 by default.
"""
import csv,os,math,subprocess,shutil,statistics
from pathlib import Path
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

BASE=Path(__file__).resolve().parents[1]
FIG=BASE/'figures'
FIG.mkdir(exist_ok=True)
for name,key,f in [('CN','CN_REGULAR','STHeiti Light.ttc'),('Bold','CN_BOLD','STHeiti Medium.ttc')]:
    path=os.getenv(key,'/System/Library/Fonts/'+f)
    pdfmetrics.registerFont(TTFont(name,path,subfontIndex=int(os.getenv(key+'_INDEX','0' if key in os.environ else '1'))))
INK,MUTE,TEAL,BLUE,ORANGE,GRAY,GRID,WHITE='#142D41','#475F72','#007463','#385FA0','#B64B24','#667889','#CBD7DE','#FFFFFF'
PALE='#E5F3EF'
W=620


def read(path):
    with (BASE/path).open(encoding='utf-8') as f:return list(csv.DictReader(f))

summary={(r['scene'],r['method']):r for r in read('results/summary.csv')}
pairs={(r['ref'],r['metric']):r for r in read('results/paired.csv') if r['scene']=='double'}
supp={(r['scene'],r['method']):r for r in read('followup/summary.csv')}
series=read('results/training.csv')
labels={'dqn':'普通 DQN','drama':'DRAMA 适配','zoo':'ZooRoute 适配','ours':'协同 DQN','no_event':'仅周期通报','fixed':'固定备用'}
colors={'dqn':GRAY,'drama':BLUE,'zoo':ORANGE,'ours':TEAL,'no_event':ORANGE,'fixed':GRAY}


def begin(stem,h,title):
    global c,H,output
    H=h;output=FIG/stem
    c=Canvas(str(output)+'.pdf',pagesize=(W,H),invariant=1,pageCompression=1)
    c.setTitle(title);c.setAuthor('网关协同故障恢复实验')
    c.setLineCap(1);c.setLineJoin(1)


def finish():
    c.showPage();c.save()
    app=os.getenv('PDFTOPPM') or shutil.which('pdftoppm')
    if app:
        subprocess.run([app,'-png','-singlefile','-r','225',str(output)+'.pdf',str(output)],check=True)


def text(x,y,s,size=11,color=INK,b=False,a='left',num=False,lim=None):
    font=('Helvetica-Bold' if b else 'Helvetica') if num else ('Bold' if b else 'CN')
    w=pdfmetrics.stringWidth(str(s),font,size)
    x-={'left':0,'center':w/2,'right':w}[a]
    if x<-1 or x+w>W+1 or (lim and w>lim):
        raise ValueError((str(s),round(x,2),round(w,2),lim))
    c.setFont(font,size);c.setFillColor(HexColor(color));c.drawString(x,H-y,str(s))


def line(x,y,u,v,col=GRID,w=.8,dash=()):
    c.setStrokeColor(HexColor(col));c.setLineWidth(w);c.setDash(dash)
    c.line(x,H-y,u,H-v);c.setDash([])


def rect(x,y,w,h,col):
    c.setFillColor(HexColor(col));c.rect(x,H-y-h,w,h,stroke=0,fill=1)


def point(x,y,r,col,shape=0):
    c.setFillColor(HexColor(col))
    if shape==1:rect(x-r,y-r,r*2,r*2,col)
    elif shape==2:
        p=c.beginPath();p.moveTo(x,H-y+r*1.3);p.lineTo(x+r,H-y-r);p.lineTo(x-r,H-y-r);p.close()
        c.drawPath(p,fill=1,stroke=0)
    else:c.circle(x,H-y,r,stroke=0,fill=1)


def arrow(x,y,xx,yy,col,w=1.7,dash=()):
    ang=math.atan2(yy-y,xx-x)
    line(x,y,xx,yy,col,w,dash)
    for a in [ang-.5,ang+.5]:
        line(xx,yy,xx-7*math.cos(a),yy-7*math.sin(a),col,w)


def legend(keys,xx,y):
    for j,(k,x) in enumerate(zip(keys,xx)):
        line(x,y-4,x+22,y-4,colors[k],2.1)
        point(x+11,y-4,3.2,colors[k],j%3)
        text(x+29,y,labels[k],11)


def topology():
    begin('fig01_topology',276,'四网关通信与故障注入')
    text(13,21,'(a)  区域网关与候选路径',13,INK,True)
    text(333,21,'(b)  一条联动指令的时序',13,INK,True)
    line(311,11,311,259)
    p={'A':(42,133),'B':(268,133),'C':(155,57),'D':(155,209)}
    def edge(a,b,col,dashed=False):
        x,y=p[a];u,v=p[b];d=math.hypot(u-x,v-y)
        dx=(u-x)/d*20;dy=(v-y)/d*20
        arrow(x+dx,y+dy,u-dx,v-dy,col,1.7,(4,4) if dashed else ())
    edge('A','B',ORANGE,True);edge('A','C',BLUE);edge('C','B',BLUE)
    edge('A','D',TEAL);edge('D','B',TEAL)
    for k,(x,y) in p.items():
        point(x,y,16,INK)
        text(x,y+4.8,k,14,WHITE,True,'center',True)
    for x,y in [(155,133),(211,95)]:
        point(x,y,8,WHITE);line(x-5,y-5,x+5,y+5,ORANGE,2.2);line(x-5,y+5,x+5,y-5,ORANGE,2.2)
    text(155,117,'首次中断',11,ORANGE,True,'center')
    text(236,70,'二次中断示例',10.5,ORANGE,True,'center')
    text(42,165,'发送端',10.5,MUTE,False,'center');text(268,165,'接收端',10.5,MUTE,False,'center')
    text(155,251,'C 或 D 等概率发生二次中断',10.8,MUTE,False,'center')
    for j,(time,who,msg) in enumerate([('u - 1','C / D','通报当前本地状态'),('u','A','收到通报，选择中继'),('u + 1','中继','根据此时状态决定能否转发'),('u + 2','B','成功时收到指令'),('u + 4','A','收到回执或判定超时')]):
        y=54+j*42
        if j<4:line(389,y-4,389,y+38,GRID,1.6)
        text(374,y,time,11.3,INK,True,'right',True)
        point(389,y-4,4,TEAL if j!=4 else BLUE)
        text(402,y,who,10.9,INK,True)
        text(447,y,msg,11.2,INK,lim=163)
    text(332,251,'每跳 1 个时隙，未收到的状态不可用于决策。',10.5,MUTE)
    finish()


def curves():
    begin('fig02_learning',285,'独立验证集上的训练过程')
    keys=['dqn','drama','ours']
    legend(keys,[137,264,409],22)
    for j,(metric,vals,label) in enumerate([('val_stable',[6,6.5,7,7.5,8,8.5],'(a)  平均稳定恢复时间（时隙）'),('val_loss_pct',[14,16,18,20,22,24,26],'(b)  丢包率（%）')]):
        left=37+308*j;right=294+308*j
        text(left,51,label,12.2,INK,True)
        x=lambda b:left+(right-left)*b/40
        y=lambda v:222-(v-vals[0])/(vals[-1]-vals[0])*154
        for v in vals:
            line(left,y(v),right,y(v))
            text(left-6,y(v)+3.5,str(v),10.5,MUTE,False,'right',True)
        for b in range(0,41,8):
            text(x(b),239,b,10.5,MUTE,False,'center',True)
        text((left+right)/2,263,'训练批次（每批 64 条轨迹）',11,MUTE,False,'center')
        for n,k in enumerate(keys):
            prev=None
            for b in (1,*range(4,41,4)):
                values=[float(r[metric]) for r in series if r['method']==k and int(r['block'])==b]
                m=statistics.mean(values);pos=x(b),y(m)
                if prev:line(*prev,*pos,colors[k],1.9)
                point(*pos,2.7,colors[k],n)
                prev=pos
    finish()


def main_plot():
    begin('fig03_main',298,'主场景的恢复分布和种子配对差')
    text(12,20,'(a)  截至各时隙已稳定恢复的比例',12.6,INK,True)
    text(349,20,'(b)  配对用时差（时隙）',12.6,INK,True)
    keys=['dqn','drama','zoo','ours']
    data={(r['method'],int(r['t'])):float(r['recover_pct']) for r in read('results/distribution.csv') if r['scene']=='double'}
    x=lambda t:44+272*(t-3)/17
    y=lambda v:228-1.78*v
    for tick in range(0,101,20):
        line(44,y(tick),316,y(tick))
        text(36,y(tick)+3,str(tick)+'%',10,MUTE,False,'right',True)
    for t in [4,6,8,10,12,14,16,18,20]:text(x(t),244,t,10.3,MUTE,False,'center',True)
    for j,key in enumerate(keys):
        prev=(x(3),y(0))
        for t in range(4,21):
            pos=x(t),y(data[key,t])
            line(*prev,x(t),prev[1],colors[key],1.35,(3,2) if key=='drama' else ())
            line(x(t),prev[1],*pos,colors[key],1.35)
            if t in (4,5,6,8,10,14,18):point(*pos,2.3,colors[key],j%3)
            prev=pos
    text(178,261,'二次故障后经过的时隙',10.6,MUTE,False,'center')
    line(334,12,334,265)
    data={(int(r['seed']),r['method']):float(r['stable']) for r in read('results/by_seed.csv') if r['scene']=='double'}
    text(349,38,'协同 DQN 减去 DRAMA 适配版',10.5,MUTE)
    delta=[data[i,'ours']-data[i,'drama'] for i in range(4401,4411)]
    lo=math.floor(min(delta)/.02)*.02-.02
    z=lambda v:390+207*(v-lo)/(0-lo)
    for v in range(int(round(lo*100)),1,2):
        line(z(v/100),52,z(v/100),229)
        text(z(v/100),243,f'{v/100:.2f}' if v else '0',9.3,MUTE,False,'center',True)
    for j,v in enumerate(delta):
        yy=60+j*17.8
        text(381,yy+3.2,j+4401,9.7,MUTE,False,'right',True)
        line(z(v),yy,z(0),yy,TEAL,1.8);point(z(v),yy,3,TEAL)
    text(480,261,'负值表示协同 DQN 更快',10.6,MUTE,False,'center')
    legend(keys,[44,169,326,487],287)
    finish()


def ablate():
    begin('fig04_ablation',298,'移除各模块后的恢复用时变化')
    text(14,21,'替换或移除的部分',12,INK,True)
    text(192,21,'相对完整方案的用时变化（时隙）',12,INK,True)
    text(602,21,'均值与 95% 区间',11,INK,True,'right')
    table=[('no_event','周期通报替代事件通报'),('same_rule','当前状态规则替代 DQN 与查表'),('no_history','移除历史状态估计'),('no_table','原始状态替代查表压缩'),('no_mask','移除临时撤销限制'),('table_rule','查表后直接按概率排序'),('no_streak','移除连续投递奖励项')]
    x=lambda v:202+255*v
    for tick in [0,.2,.4,.6,.8]:
        line(x(tick),34,x(tick),243,MUTE if tick==0 else GRID)
        text(x(tick),260,f'{tick:.1f}',10,MUTE,False,'center',True)
    for i,(key,label) in enumerate(table):
        y=49+30*i
        row=pairs[key,'stable']
        m,ll,hh=[-float(row[f]) for f in ('difference','ci_high','ci_low')]
        text(14,y+3.5,label,10.9,INK,lim=178)
        col=ORANGE if ll>0 else GRAY
        line(x(m),y,x(0),y,col,1.35)
        line(x(ll),y,x(hh),y,col,2.2)
        for v in (ll,hh):line(x(v),y-4,x(v),y+4,col,1.2)
        point(x(m),y,3,col)
        lab=f'{m:+.4f}  [{ll:+.4f}, {hh:+.4f}]'
        text(602,y+3.7,lab,10.7,col,False,'right',True,173)
    text(14,285,'正值表示移除后恢复变慢。灰色表示配对区间跨过零。区间按训练种子计算，属于辅助分析。',10.6,MUTE)
    finish()


def stress():
    begin('fig05_stress',345,'改变故障类型和通报可靠性后的平均恢复用时')
    keys=['fixed','dqn','zoo','drama','ours']
    scenarios=['double','single','sustained','silent','loss15','loss30','slow','fast']
    text(14,20,'平均稳定恢复用时（时隙）',12.6,INK,True)
    text(604,20,'每行内用时最短的组以深色标出',10.5,MUTE,False,'right')
    xs=[164,260,356,452,548]
    for x,k in zip(xs,keys):
        text(x,50,labels[k],10.6,INK,True,'center')
    line(13,60,607,60,INK,1.2)
    for i,(s,lab) in enumerate(zip(scenarios,['连续故障','仅直连中断','持续二次中断','整机离线','通报丢失 15%','通报丢失 30%','两侧慢变','两侧快变'])):
        y=76+i*30
        text(14,y+4,lab,11.5)
        z=[float(summary[s,k]['stable']) for k in keys]
        for x,v in zip(xs,z):
            win=v==min(z)
            rect(x-46,y-13.5,92,27,TEAL if win else ('#FBE9DF' if v-min(z)>.75 else '#F0F4F6'))
            text(x,y+4,f'{v:.3f}',11.5,WHITE if win else INK,win,'center',True)
    line(13,302,607,302,INK,1)
    text(14,326,'橙色表示比本行最短用时多 0.75 个时隙以上。仅直连中断从第一次故障计时，其他各行从第二次计时。',10.4,MUTE)
    finish()


def follow():
    begin('fig06_receipt',257,'探索性补充实验的回报策略比较')
    styles=[('ours','原方案',GRAY),('receipt','只回报',BLUE),('miss1','一次缺失即切换',ORANGE),('miss2','连续两次缺失再切换',TEAL)]
    for x,(k,lab,col) in zip([25,145,265,433],styles):
        point(x,22,4.5,col)
        text(x+10,26,lab,11,INK)
    for j,(scene,lab) in enumerate([('silent','整机离线'),('loss15','通报丢失 15%'),('loss30','通报丢失 30%')]):
        left=34+200*j
        text(left+77,57,lab,12.5,INK,True,'center')
        x=lambda v:left+(v-6.4)*74
        for tick in [6.5,7,7.5,8,8.5]:
            line(x(tick),72,x(tick),195)
            text(x(tick),210,f'{tick:.1f}',10,MUTE,False,'center',True)
        for i,(k,_,col) in enumerate(styles):
            y=87+30*i
            m=float(supp[scene,k]['stable'])
            line(left,y,x(m)-(44 if m>=8.1 else 0),y,col,1.7)
            if m>=8.1:
                rect(x(m)-43,y-6,36,13,WHITE)
            point(x(m),y,4.3,col)
            text(x(m)+9 if m<8.1 else x(m)-9,y+3.6,f'{m:.3f}',10.7,col,True,'left' if m<8.1 else 'right',True)
    text(W/2,241,'稳定恢复用时（时隙），越靠左越快。每种场景独立于主实验，共 10,240 条配对轨迹。',10.9,MUTE,False,'center')
    finish()


def examples():
    begin('fig07_cases',306,'两次相反的协作结果')
    data=read('results/cases.csv')
    text(15,21,'格内字母表示 A 选择的中继',11.6,INK,True)
    for x,col,t in [(290,PALE,'投递成功'),(401,'#F8E3D9','投递失败'),(507,TEAL,'首次连续三条')]:
        rect(x,10,12,12,col);text(x+17,20,t,10.3,MUTE)
    for j,(ex,txt) in enumerate([('earlier','协同 DQN 更早恢复'),('later','DRAMA 适配版更早恢复')]):
        r=[v for v in data if v['example']==ex and 0<=int(v['relative'])<=16]
        top=50+119*j
        text(15,top,'('+('a' if not j else 'b')+')  '+txt,12,INK,True)
        text(604,top,'种子 '+r[0]['seed']+'，轨迹 '+r[0]['trial']+'，'+r[0]['victim']+' 至 B 中断 '+r[0]['duration']+' 个时隙',10.5,MUTE,False,'right')
        text(15,top+21,'相对发出时隙',10.3,MUTE)
        for t in range(17):
            text(121+t*25,top+21,t,10,MUTE,False,'center',True)
        for i,k in enumerate(['ours','drama']):
            y=top+39+26*i
            tt=int(r[0][k+'_stable'])
            text(15,y+4,labels[k],10.9)
            for t,item in enumerate(r):
                x=121+t*25
                ok=bool(item[k+'_arrival'])
                special=tt-4<=t<=tt-2
                rect(x-11.8,y-11,23.6,22,TEAL if special else PALE if ok else '#F8E3D9')
                text(x,y+3.5,item[k+'_via'],10.5,WHITE if special else TEAL if ok else ORANGE,True,'center',True)
            text(605,y+4,f'{tt} 时隙',11.3,INK,True,'right')
        line(15,top+86,605,top+86)
    text(15,285,'二次中断发生时记为 0。每条成功指令在发出后 2 个时隙到达 B，第三条的到达时刻即为恢复用时。',10.3,MUTE)
    finish()


if __name__=='__main__':
    for fn in (topology,curves,main_plot,ablate,stress,follow,examples):fn()
