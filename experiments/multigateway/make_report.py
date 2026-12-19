"""Typeset the archived figures from the CSVs with ReportLab (optional, macOS fonts)."""
import csv
from pathlib import Path
from math import atan2, sin, cos
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

HERE = Path(__file__).resolve().parent
DATA = HERE / "results" / "validation"
TARGET = HERE / "多网关协同恢复预实验.pdf"
W, H = A4
M, R = 39, W - 39
INK, SUB, MUTED = "#112E43", "#345266", "#516B7C"
TEAL, PALE, GREEN = "#007568", "#E2F5F0", "#07584E"
ORANGE, BLUE, GRID = "#B54E22", "#356CA4", "#D2DFE3"
FOG, PAPER = "#F1F5F7", "#FFFFFF"

def rows(name):
    with (DATA / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))

table = {(r["scenario"], r["method"]): r for r in rows("summary.csv")}
pairs = {(r["reference"], r["metric"]): r for r in rows("paired.csv")
         if r["scenario"] == "stress"}
trials = [r for r in rows("episodes.csv") if r["scenario"] == "stress"]

def val(key, col, scene="stress"):
    return float(table[scene, key][col])

def fmt(key, col, digits=2, scene="stress"):
    return f"{val(key, col, scene):.{digits}f}"

E, S, P = "event_soft", "silent_fit_guard", "periodic_soft"
B, D = "event_guard", "event_reserve"
fonts = Path("/System/Library/Fonts")
for font, name, idx in (("CN","STHeiti Light.ttc",1), ("Bold","STHeiti Medium.ttc",1),
                        ("Num","Supplemental/Arial.ttf",0), ("Strong","Supplemental/Arial Bold.ttf",0)):
    pdfmetrics.registerFont(TTFont(font, str(fonts / name), subfontIndex=idx))

c = canvas.Canvas(str(TARGET), pagesize=A4, invariant=1, pageCompression=1)
c.setTitle("多网关协同故障恢复预实验")
c.setAuthor("智能照明网络 · 独立仿真")
c.setSubject("四智能体接管反馈与故障恢复的配对测试")
c.setLineCap(1)

def txt(x, y, s, size=10, ink=INK, font="CN", align="left", limit=None):
    s = str(s)
    length = pdfmetrics.stringWidth(s, font, size)
    if limit and length > limit + .01:
        raise ValueError((s, length, limit))
    left = x - {"left":0, "center":length/2, "right":length}[align]
    if left < M - 2 or left + length > R + 2:
        raise ValueError((s, left, left + length))
    c.setFont(font, size)
    c.setFillColor(HexColor(ink))
    c.drawString(left, H-y, s)

def rule(x, y, x2, y2, color=GRID, weight=.75):
    c.setStrokeColor(HexColor(color))
    c.setLineWidth(weight)
    c.line(x, H-y, x2, H-y2)

def rect(x, y, w, h, color, rad=0):
    c.setFillColor(HexColor(color))
    c.roundRect(x, H-y-h, w, h, rad, stroke=0, fill=1)

def dot(x, y, radius, color):
    c.setFillColor(HexColor(color))
    c.circle(x, H-y, radius, fill=1, stroke=0)

def arrow(x, y, xx, yy, color, width=1.5):
    angle = atan2(yy-y,xx-x)
    rule(x,y,xx,yy,color,width)
    for v in (angle+.49,angle-.49):
        rule(xx,yy,xx-6*cos(v),yy-6*sin(v),color,width)

def page(n, label):
    rect(M, 32, 5, 13, TEAL, 1.3)
    txt(M+13, 43, "智能照明网络    /    独立仿真", 9.5, TEAL, "Bold")
    txt(R,43,label,9.5,SUB,"Bold","right")
    rule(M,56,R,56)
    rule(M,794,R,794)
    txt(M,813,"四网关协同恢复预实验     ·     最终验证集     /     2026 年 12 月",8.7,MUTED)
    txt(R,813,f"{n:02d}   /   03",9,INK,"Strong","right")

def section(y, text, sub=""):
    txt(M,y,text,14,INK,"Bold")
    if sub:
        txt(R,y,sub,8.8,MUTED,"CN","right")

def data_table(y, heads, right, entries, step=25, emphasis=(), font=9.4):
    rect(M,y,R-M,24,INK,2)
    txt(M+9,y+16,heads[0],9,PAPER,"Bold")
    for x,h in zip(right,heads[1:]):
        txt(x,y+16,h,9,PAPER,"Bold","right")
    y += 24
    for i, (key, label, values) in enumerate(entries):
        high = key in emphasis
        if high or i % 2 == 1:
            rect(M,y,R-M,step,PALE if high else FOG)
        color = GREEN if high else INK
        txt(M+9,y+step*.65,label,font,color,"Bold" if high else "CN",limit=right[0]-M-39)
        for x,value in zip(right,values):
            txt(x,y+step*.65,value,font+.1,color,"Strong" if high else "Num","right")
        y += step
    rule(M,y,R,y)
    return y

def curve():
    x0,x1,y0,y1=76,R-10,338,455
    fx=lambda t:x0+(t-10)/22*(x1-x0)
    fy=lambda p:y1-(p-25)/75*(y1-y0)
    for p in [25,50,75,100]:
        rule(x0,fy(p),x1,fy(p),GRID,.65)
        txt(x0-9,fy(p)+3,str(p)+"%",8.4,MUTED,"Num","right")
    for t in [10,12,16,20,24,28,32]:
        txt(fx(t),y1+15,t,8.8,INK if t==16 else MUTED,"Strong" if t==16 else "Num","center")
    c.setDash(2,3)
    rule(fx(16),y0-3,fx(16),y1,INK,.85)
    c.setDash()
    for key, hue, weight in [("split",ORANGE,1.75),(S, BLUE,1.9),(E, TEAL,2.3)]:
        data=[r for r in trials if r["method"]==key]
        def rate(t):
            return 100*sum(r["confirm_slot"]!="" and int(r["confirm_slot"])<=t for r in data)/len(data)
        for t in range(10,32):
            rule(fx(t),fy(rate(t)),fx(t+1),fy(rate(t)),hue,weight)
            rule(fx(t+1),fy(rate(t)),fx(t+1),fy(rate(t+1)),hue,weight)
        dot(fx(16),fy(rate(16)),3.2,hue)
    txt(M,490,"横轴为故障发生后经过的时隙。曲线截取第 10 至 32 个时隙，未确认的试验仍计入分母。",9.2,SUB)

def page_one():
    page(1,"01    /    实验结论")
    txt(M,94,"多网关协同能加快故障恢复吗？",24,INK,"Bold")
    txt(M,121,"高负载下，与专用无通信组相比，协同组平均提前 1.65 个时隙确认恢复，故障区按时率略有下降。",10.55,SUB)
    rect(M,144,R-M,98,FOG,5)
    for i,(key,title,unit) in enumerate((("capped_slots","平均恢复确认时间"," 时隙"),
                                        ("by16_pct","16 时隙内确认比例","%"),
                                        ("on_time_pct","全网按时送达率","%"))):
        x=M+15+i*171
        if i:
            rule(x-13,160,x-13,226,GRID)
        txt(x,166,title,9.5,SUB,"Bold")
        v=fmt(E,key)
        txt(x,201,v,27,TEAL,"Strong")
        end=x+pdfmetrics.stringWidth(v,"Strong",27)
        txt(end+3,201,unit,12,TEAL,"Bold")
        txt(x,224,"无通信组  "+fmt(S,key)+unit,9.2,SUB)
    txt(M,263,"对照组单独训练，在自己的上行中断时也会转交数据。两组使用相同的 640 条高负载轨迹。",9.6,SUB)
    section(296,"故障后有多少次试验已经确认恢复？","高负载切换场景   /   640 次配对故障")
    for x,k,hue in [(M+2,"按需通报、部分让路",TEAL),(M+155,"专用无通信策略",BLUE),(M+291,"固定双向分流",ORANGE)]:
        rule(x,315,x+15,315,hue,2.4)
        txt(x+21,318,k,9.1,SUB)
    curve()
    section(527,"同一批故障下的策略对比","时间单位为时隙，控制载荷为全网平均值")
    labels=[("split","固定双向分流"),("rule","邻居压力规则"),(S,"专用无通信策略"),
            (P,"周期通报、部分让路"),(E,"按需通报、部分让路"),("full_soft","每时隙通报、部分让路")]
    table_rows=[]
    for k,name in labels:
        table_rows.append((k,name,[fmt(k,"capped_slots"),fmt(k,"by16_pct")+"%",fmt(k,"on_time_pct")+"%",
                     fmt(k,"affected_pct")+"%",fmt(k,"loss_pct",3)+"%",fmt(k,"bytes_per_slot",0)]))
    data_table(543,["策略","确认时间","16 时隙内","全网按时","故障区按时","丢包率","B / 时隙"],
               [207,274,341,415,480,R-10],table_rows,25,[E])
    txt(M,742,"592 次在 16 个时隙内确认，无通信组为 531 次。两组的确认时间中位数均为 10 个时隙。",10,INK,"Bold")
    txt(M,765,"按需通报组有 437 次在整个统计期内两项平均按时率都达到 90%。首次达标后仍可能再次出现拥塞。",9.55,SUB)
    c.showPage()

def page_two():
    page(2,"02    /    智能体交互")
    txt(M,94,"告警、接管与部分让路",23,INK,"Bold")
    txt(M,120,"每个网关根据本地队列和邻居上一时隙及更早的消息行动。上行失效后，网关本身仍能通信和转发。",10.2,SUB)
    rect(M,142,233,211,FOG,5)
    centers=[(155,181),(232,247),(155,310),(78,247)]
    for a,b,col in [(0,1,ORANGE),(0,3,ORANGE),(1,2,TEAL),(3,2,TEAL)]:
        x,y=centers[a]
        xx,yy=centers[b]
        arrow(x+.255*(xx-x),y+.255*(yy-y),x+.745*(xx-x),y+.745*(yy-y),col,1.8)
    for name,(x,y),hue in zip("ABCD",centers,(ORANGE,TEAL,INK,TEAL)):
        dot(x,y,16.5,hue)
        txt(x,y+5,name,14,PAPER,"Strong","center")
    for x,y,s,hue in [(155,157,"上行中断",ORANGE),(155,343,"部分让路",INK),
                      (155,222,"发出告警",ORANGE),(155,273,"反馈接管状态",TEAL),
                      (78,218,"接管",GREEN),(232,218,"接管",GREEN)]:
        txt(x,y,s,9.2,hue,"Bold","center")
    steps=[("A   先转出故障区的包","本地检测到出口中断后，A 每时隙转出至多 6 包。","它根据邻居状态选择方向，并在有额度时发出告警。"),
           ("B、D   告知邻居正在接管","收到告警后，两个邻居停止往 A 转交数据。","它们在下一次状态通报中附带一个接管标志位。"),
           ("C   保留少量转发能力","C 收到标志后，每时隙向每个接管方最多转交 3 包。","这样可以减轻接管方的压力，也让 C 有机会分流。")]
    for i,(h,a,b) in enumerate(steps):
        y=158+i*74
        txt(291,y,h,11,INK,"Bold")
        txt(291,y+20,a,9.35,SUB,limit=R-291)
        txt(291,y+36,b,9.35,SUB,limit=R-291)
    section(389,"一次故障中的消息顺序","固定样本   /   训练种子 19400，测试样本 0")
    y=414
    rule(M+46,y-4,M+46,y+4*25-4,GRID,1.5)
    for t,detail,col in [(54,"A 上行中断。A 向 B 转交 4 包，同时向 B、D 发送故障标志。",ORANGE),
                         (55,"B 和 D 得知故障。D 的通报带有接管标志，B 暂未发送。",TEAL),
                         (56,"C 收到 D 的接管标志。B 发出自己的接管标志。",TEAL),
                         (57,"C 已收到 B、D 双方的接管标志，两个方向都受每时隙 3 包的限制。",INK),
                         (58,"C 向 D 转交 3 包。此时 A 的上行仍未修复。",INK)]:
        txt(M+26,y,t,10.8,col,"Strong","right")
        dot(M+46,y-3.5,3.7,col)
        txt(M+63,y,detail,10,SUB)
        y+=25
    txt(M,542,"按故障网关为 A 重新编号，邻居平均用 "+fmt(E,"notice_slots")+" 个时隙获知故障，C 平均用 "+fmt(E,"both_help_slots")+" 个时隙收到双方的接管标志。",9.5,SUB)
    section(581,"C 应该让出多少转发能力？","均采用按需通报   /   16 B 每时隙")
    entries=[]
    for k,n in [(B,"不限制 C 的转发"),(D,"完全让路，每侧 0 包"),(E,"部分让路，每侧至多 3 包")]:
        entries.append((k,n,[fmt(k,"capped_slots"),fmt(k,"affected_pct")+"%",fmt(k,"others_pct")+"%",
                              fmt(k,"loss_pct",3)+"%",fmt(k,"joint90_pct")+"%"]))
    data_table(597,["接管方式","确认时间","故障区按时","其余区按时","丢包率","整段达标"],
               [234,312,390,469,R-10],entries,25,[E])
    txt(M,717,"完全让路的故障区按时率最高，部分让路的全网丢包率最低。两者的平均确认时间仅差 0.06 个时隙。",9.6,INK,"Bold")
    txt(M,741,"整段达标指故障区与全网在有效统计期内的平均按时率都达到 90%。它衡量试验占比，不要求每个窗口达标。",9.05,SUB)
    txt(M,763,"上图箭头表示从 A 到 C 的控制消息路径。数据可以双向转交一次，转交和控制消息都要到下一时隙才可用。",9.2,MUTED)
    c.showPage()

def page_three():
    page(3,"03    /    实验设计与限制")
    txt(M,94,"如何判定业务已经恢复",23,INK,"Bold")
    txt(M,119,"判据同时约束故障区和全网。这样可以识别故障区已经恢复、其他区域却因接管而拥塞的情况。",10.3,SUB)
    for i in range(10):
        x=M+i*52
        hue=TEAL if i<4 else BLUE if i<8 else SUB
        rect(x,143,48,29,hue,2)
        txt(x+24,162,i+1,11,PAPER,"Strong","center")
    for x,s,col in [(M+102,"第 1 批 · 连续 4 个生成时隙",TEAL),
                    (M+310,"第 2 批 · 连续 4 个生成时隙",BLUE),(M+466,"等候最后期限",SUB)]:
        txt(x,190,s,9.15,col,"Bold","center")
    txt(M,215,"按时送达指包在生成后的 3 个时隙内完成服务，生成时隙计为第 1 个。两批中每批的两项按时率都须达到 90%。",9.35,SUB)
    txt(M,234,"从故障开始逐时隙滑动这组窗口，最早在第 10 个时隙确认。上行中断持续 64 个时隙，未确认者按 64 计入均值。",9.35,SUB)
    txt(M,253,"只统计前 62 个故障时隙生成的包，避免把链路修好后的送达算进恢复。丢包率另追踪全部 64 个时隙所生包的最终去向。",9,SUB)
    section(291,"高负载切换场景中的恢复时间差距更大","平均确认时隙   /   每格 640 次")
    names=[("balanced","均衡","18"),("hotspot","固定热点","18"),("switch","热点切换","18"),("stress","高负载切换","22")]
    entries=[(k,title,[load,"24",*[fmt(key,"capped_slots",2,k) for key in [S,P,E]]]) for k,title,load in names]
    data_table(308,["场景","平均到达量","剩余容量","专用无通信","周期＋部分让路","按需＋部分让路"],
               [188,266,355,450,R-10],entries,22,["stress"])
    txt(M,441,"到达量与容量单位均为包每时隙。每区 25 个独立业务源，4 个网关各有 8 包上行容量。故障区和起始时隙随机抽取。",9.15,SUB)
    txt(M,460,"热点在故障网关的邻区，切换时每 16 个时隙交换。训练只含均衡与固定热点，测试使用与训练分离的轨迹。",9.4,SUB)
    section(497,"哪些差异值得继续验证？","高负载场景   /   配对差值及近似 95% 区间")
    comparisons=[(S,"专用无通信策略"),(P,"同等消息量的周期通报"),(B,"按需通报、不限制 C"),(D,"按需通报、完全让路")]
    for j,(key,title) in enumerate(comparisons):
        y=526+24*j
        p=pairs[key,"capped_slots"]
        low,high,d=(float(p[m]) for m in ("lo","hi","delta"))
        txt(M,y,title,9.7,SUB)
        mapx=lambda v:346+v*47
        if j==0:
            rule(mapx(0),y-13,mapx(0),y+77,MUTED,.8)
            txt(mapx(0),y-16,"0",7.5,MUTED,"Num","center")
        hue=TEAL if high<0 else MUTED
        rule(mapx(low),y-3.3,mapx(high),y-3.3,hue,1.6)
        for x in [mapx(low),mapx(high)]:
            rule(x,y-6.3,x,y-.3,hue,1.1)
        dot(mapx(d),y-3.3,3.2,hue)
        txt(R-4,y,f"{d:+.3f}   [{low:+.3f}, {high:+.3f}]",9.45,hue,"Strong","right")
    txt(M,624,"差值为按需通报加部分让路减去各对照，负数表示更早确认。由 10 个配对种子组估算，每组 64 次，未校正多重比较。",9.1,SUB)
    txt(M,643,"周期组的区间上界很接近零。门槛降至 85% 时，相对无通信组的差值区间也跨过零，结论依赖恢复定义。",9.35,SUB)
    rect(M,664,R-M,109,FOG,4)
    txt(M+13,685,"论文中可以怎样表述",11.3,INK,"Bold")
    txt(M+13,705,"在四网关、单上行故障和高负载切换条件下，协同策略缩短了首次恢复确认时间。专用无通信组的",9.45,SUB)
    txt(M+13,722,"故障区按时率仍高出约 0.96 个百分点。下一步应考察恢复后的持续服务、消息丢失与故障检测延迟。",9.45,SUB)
    txt(M+13,744,"策略采用共享参数的多智能体强化学习和人工接管规则。消息无丢失，未模拟无线竞争和整机断电。",9.35,SUB)
    txt(M+13,760,"结果来自独立时隙仿真，不代表星闪硬件实测。完整参数、原始记录和复现方法见项目说明。",9.35,SUB)
    c.showPage()

if __name__ == "__main__":
    page_one()
    page_two()
    page_three()
    c.save()
    print(TARGET)
