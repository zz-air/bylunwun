# 第 5.10 节　固定接收资源下的网关规模实验

[第五章全文](../../第五章_跨区域网关协同故障恢复实验.md) · [规模曲线](../../figures/fig13_shared_backhaul.png) · [分配方式](../../figures/fig14_capacity.png) · [固定 14 个源的对照](../../figures/fig15_active_sources.png) · [长短观察窗口](../../figures/fig16_window.png)

## 如何理解 36 和 64 个网关的结果

小论文第 V-B 节图 8～11 用学习步数描述训练，图 13～16 则用照明节点数比较总时延和丢包率。这里沿用后一种比较思路。横轴为区域网关总数，指标为二次故障后连续三个序号全部送达所需的时间和截止前未送达比例。全程使用仿真时隙计时。单跳传输占一个时隙，同一时隙可容纳多个并发转发。接收机会数表示每时隙的并发容量。

| 对照条件 | 36 个网关 | 64 个网关 | 如何解释 |
|---|---:|---:|---|
| 不限制并发接收，活跃源随规模增加 | 5.896 | 5.779 | 该批轨迹上 64 个网关每个未中断出口分摊的源更少 |
| 32 个接收机会，均只激活 14 个源 | 7.382 | 6.428 | 固定业务量，中继增加，候选重叠减少 |
| 32 个接收机会，激活 14 和 25 个源 | 7.382 | 9.005 | 中继独立申请接收机会时，同时发送的业务增加 |
| 同上，仍只统计名单中前 14 个源 | 7.382 | 8.992 | 同一批 64 网关轨迹下，原有源的用时增加 2.564 个时隙 |

各行均为协同 DQN 在同一轮新轨迹上的受限平均稳定恢复用时。第 5.9 节的初次扩容与本轮的非受限对照使用不同的测试轨迹。第 5.10 节另有统一分配 32 个机会的试验，采用每个种子的前一半样本，36 和 64 个网关分别为 5.902 和 5.788 个时隙。接收资源的分配方式会影响规模趋势。

## 如何复核正文的计时示例

取 `results/raw/shared32_g64_5101.npz` 中 `ours` 的第一条轨迹、第一个源。下列代码在本目录运行，输出前七条故障后指令的到达时隙。时隙 25 和 27 生成的指令丢失，时隙 28、29、30 生成的指令分别在 31、31、32 到达 B，因此稳定恢复用时为 8 个时隙。

```python
import numpy as np
from shared_access import unpack
from validate_fixed import scores
from study_fixed import GROUPS

with np.load("results/raw/shared32_g64_5101.npz", allow_pickle=False) as data:
    k = GROUPS["shared32"][2].index("ours")
    _, delay = unpack(data["packets"][k])
    arrival = [u + int(delay[0, 0, u]) if delay[0, 0, u] else None
               for u in range(24, 31)]
    assert arrival == [27, None, 29, None, 31, 31, 32]
    t3, _ = scores(data["packets"], data["activity"])
    assert t3[k, 0, 0] == 8 and np.isclose(t3[k, 0].mean(), 8.64)
    print(arrival, t3[k, 0, 0], t3[k, 0].mean())
```

## 仿真与配对规则

- [原定接收实验](实验设计.md)、[固定接收实验配置](results/protocol.json)、[重训说明](重新训练说明.md)、[重训配置](results/retrained/protocol.json)、[固定业务量对照](定负荷对照.md)、[固定业务量配置](results/fixed_load/protocol.json)分别记录各阶段的目的和配置。后两项是看过首轮结果后增加的检验。配置包含相关实现和初始模型的 SHA-256 摘要。
- 测试模型种子为 5101～5110。每批 64 条，批号从 0 开始，环境种子为 47000000 加模型种子乘 100 再加批号。跨规模按模型种子做差，同一规模内共享候选、故障、负载、接入抽样、优先级和资源申请随机量。统计区间使用 10 个种子均值及自由度为 9 的双侧 95% t 区间，属于探索性分析。
- 直连在时隙 0 中断，时隙 24 二次中断部分中继出口，持续 4～12 个时隙。发送时隙为 0～63，评价时隙 24～61 生成的 38 条指令。到达须早于时隙 64。稳定恢复指故障后产生的连续三条指令均已送达。每源未恢复记 40，先按轨迹内源取平均，再按轨迹和种子平均。长窗试验将直连中断和发送期限一起延长至 144，未恢复记 120。
- 接收机会独立申请时，每个有包、出口正常且空闲的中继随机选一个机会。同一机会接纳优先级最高的中继，其余中继继续执行等待、过期和溢出规则。机会数不随网关数改变。候选选择先于当次申请。16、32、64 三档由同一随机数分别取余得到。统一分配从所有申请者中按同一优先级选出至多 32 个，未模拟集中调度开销。
- 协同 DQN、独立 DQN、DRAMA 和 ZooRoute 网关适配版、DRAMA 加轮转避让、负载规则加轮转避让的字段分别为 `ours`、`dqn`、`drama`、`zoo`、`drama_plus`、`load_plus`。各处理条件的实际方法顺序见对应配置。模型均只在 36 个网关上训练。

| 条件字段 | 接收方式 | 每种子每规模轨迹数 | 说明 |
|---|---|---:|---|
| shared32 | 独立申请 32 个机会 | 256 | 全部六种方法 |
| dedicated | 各出口均可同时转发 | 256 | 复现第 5.9 节的接收方式，采用本轮新轨迹 |
| shared16、shared64 | 独立申请 16 或 64 个机会 | 128 | 与主条件前两批配对 |
| pooled32 | 统一分配 32 个机会 | 128 | 同容量下避免对同一机会重复申请 |
| no_second | 独立申请 32 个机会 | 128 | 保持直连故障，关闭二次中断 |
| long16、long32 | 维持 16 或 32 个机会 | 128 | 36、64、100 个网关，延长观察至 120 时隙 |

[逐规模汇总](results/summary.csv)包含各档用时与丢包率。[逐种子结果](results/by_seed.csv)和[配对比较](results/paired.csv)提供全精度数据。`stable`、`first`、`last` 为稳定恢复、首包、最后一个源的平均用时。`p95` 汇总源级记录，`capped_pct` 统计达到窗口上限的比例。`loss_pct` 包括未投递和超时送达，`drop_pct` 只统计未投递。`deny_pct` 以申请次数为分母，`expired_shared_pct` 以评价窗口内全部指令为分母。

## 复核与独立重放

在解压后的 `recovery/concurrent/backhaul` 目录运行。完整仿真只需 Python 和 NumPy，已在 Python 3.12.16、NumPy 2.3.5 下复核。需保留上级目录内的代码和模型，读取 NPZ 时均关闭 pickle。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r ../../requirements.txt
python test_shared.py
python paper_tables.py
python diagnostics.py --check
python validate_fixed.py --jobs 3
python study_fixed.py replay --jobs 3
python fixed_load.py replay --jobs 3
python retrain.py replay --jobs 3
```

前 3 项检查失效时序、申请仲裁、短窗与长窗的一致性、正文表格和诊断结果。`validate_fixed.py` 采用独立排序重建每条指令的服务与过期过程，核对 450,293,760 个源时隙决策、1,590 行逐种子统计和 159 项汇总，重写两张丢包原因表。重放依次核对 420 个固定权重记录、80 个固定业务量记录，以及 40 个重训模型和 30 个重训测试记录。重训的浮点误差可能随处理器或数值库而变化。

## 从现有权重重新生成

以下命令使用上级目录保存的 36 网关初始模型，在新目录中重建所有数据。需要从零开始拟合上级模型时可另见[多源实验的复现方法](../README.md)。本轮固定权重测试会核对上级目录 `results/models` 中的模型摘要。

```bash
python study_fixed.py run --out replication --jobs 4
python estimate.py --out replication
python validate_fixed.py --out replication --jobs 3
python occupancy.py --out replication
python contrasts.py --out replication
python fixed_load.py run --out replication --jobs 3
python retrain.py run --out replication --jobs 3
python diagnostics.py --out replication
python diagnostics.py --out replication --check
```

首次运行建立新的配置。固定权重试验意外中断时可用 `python study_fixed.py resume --out replication --jobs 4` 续跑。可选的 `python plot_pressure.py` 从随包 `results` 读取数据并重画四幅图，使用与上级目录一致的 ReportLab、中文字体和 pdftoppm 环境。

## 原始数据和补充文件

- 每个 `raw/*.npz` 中的 `packets` 依次按方法、轨迹、源、两个发送时隙排列。低四位为偶数时隙，高四位为随后奇数时隙。对每个四位值取模 5 得到局部候选位置，整除 5 得到 0、1、2，分别代表未送达、2 时隙送达、3 时隙送达。调用 `shared_access.unpack` 可直接还原。`activity` 依次按方法、轨迹、发送时隙、统计量排列，最后一维为申请中继数、实际服务数和等待位占用数。索引 u 对应时隙 u+1 的服务，末行用于冲刷最后的等待包。
- [网关数量增量](results/growth.csv)用较大规模减去较小规模。[两种接收方式下增量的差](results/change_by_receiver.csv)用独立申请 32 个机会的增量减去非受限接收的增量。[相同资源及负载条件下的配对比较](results/comparisons.csv)保留各条件可共同使用的样本。[资源对照](results/capacity_sweep.csv)仅取共同的 128 条。
- [丢包构成](results/loss_breakdown.csv)按最终结果分类，八类合计为 100%。[申请和服务](results/occupancy.csv)按每个服务时隙的申请数计算期望并和实际服务数对比。[恢复分布](results/distribution.csv)和[长短窗口对照](results/matched_windows.csv)包含截断和高分位结果。后者逐源检查短窗值等于长窗值与 40 的较小值。
- [固定负荷](results/fixed_load/summary.csv)中 `only14` 为只让 14 个源发送，`same14_under_full` 为全部源发送时这 14 个源的平均表现，`full` 为全部源的平均表现，`added_traffic` 用第二项减第一项。[候选重叠](results/overlap.csv)按环形拓扑计算。设每个中继出现在 $n_j$ 个源列表，全体源数为 $S$，随机选一个源与候选的组合，另有 $\sum_j n_j(n_j-1)/(5S)$ 个源也把该中继列为候选。均匀选择 14 个活跃源时将该期望乘以 $13/(S-1)$。
- [二次故障代价](results/outage_cost.csv)给出有、无二次故障的均值差，再用协同 DQN 的均值差减去各对照的均值差。[重训比较](results/retrained/summary.csv)中 `change` 为重训减原模型，`ours_minus` 为重训后的协同 DQN 减重训后的对照。

