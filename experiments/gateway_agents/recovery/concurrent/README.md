# 11～100 个区域网关的并发故障恢复实验

[第五章全文](../第五章_跨区域网关协同故障恢复实验.md)的第 5.7～5.9 节对应本目录中可同时接收所有中继转发的实验。第 5.10 节另见[固定接收资源下的网关规模实验](backhaul/README.md)，包括相同活跃源的对照和 40 个模型的重训。先看[规模依据和预定比较](并发仿真实验设计.md)、[原始统计表](results/summary.csv)、[配对区间](results/paired.csv)、[补充检验说明](补充验证.md)。本目录主体可独立运行，原四网关实验只用于跨实验的选择一致率对照。所有流量、设备状态和故障均为合成数据。统计用时以时隙为单位。

本研究只做仿真。目录内的 `实验设计.md` 是初次试验时由配置校验值锁定的历史记录，保留用于复现。当前实验范围以[并发仿真实验设计](并发仿真实验设计.md)和第五章为准。

## 如何读不限制并行接收时的结果

- 正式主场景为 14 个源、21 个有等待位的中继、1 个接收端。4 个随机中继至接收端的出口同时中断。10 个训练种子各跑 1,024 条轨迹。在每条轨迹中先平均各源的恢复时间。主方法用普通 DQN 排序，按共同的轮转顺序避开同期被占的中继。
- 协同 DQN 为 5.9098 个时隙，独立 DRAMA 适配版为 6.7701，ZooRoute 适配版为 15.9144。对两项对照的平均用时降幅分别为 12.71% 和 62.87%。源级 P95 分别为 12、14 和 40。探测法在每个出口只允许一个等待包的场景下容易集中选择相同出口。
- 按相同避让重新训练 DRAMA 得到 5.8981，负载规则加避让得到 5.8707。主要收益来自源网关之间的避让机制。事件通报将平均广播数由 1,344 降至 429.76。
- 所有规模的模型只在 36 网关环形邻域训练。100 网关的 40 个源同时发送时，协同 DQN 为 5.9626，独立 DRAMA 适配版为 6.7930，最后一个源的平均恢复用时为 15.5102。另行测试的平面网格和取消二次故障的配对试验列在 [sensitivity](results/sensitivity/summary.csv)。

## 直接复核

在本目录执行。Python 3.12.16 和 NumPy 2.3.5 已验证。设置 BLAS 单线程，进程数可用 `--jobs` 调整。核验脚本不依赖网络、硬件平台或 GPU。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r ../requirements.txt
python test_concurrent.py
python verify.py --out results --jobs 3
python geographic.py verify --out results --jobs 3
python chapter_tables.py
python run_study.py replay --out results --jobs 3
python refit.py --out results --jobs 4 --all
```

前四个 Python 脚本检查边界条件、排队与统计、补充实验、正文表格。`verify.py` 以物理出口和预先给定的优先级对包排序，复算全部服务时隙，并按原因写出 `packet_counts.csv` 和 `packet_breakdown.csv`。重放逐一加载权重，核对全部正式选路、到达时延、通报计数和环境标识。重新训练默认只检验第一个种子，加 `--all` 可检验全部 110 个模型。数值库或处理器不同可能导致浮点差异。

## 从新目录重做实验

```bash
python select_controls.py --out replication --jobs 4
python run_study.py run --out replication --jobs 4
python summarize.py --out replication
python verify.py --out replication --jobs 3
python paired_load.py --out replication
python geographic.py run --out replication --jobs 3
python geographic.py verify --out replication --jobs 3
```

`run` 建立新配置，不覆盖已存在的配置。如果训练或测试中断，用 `python run_study.py resume --out replication --jobs 4` 继续。原始配置及核心脚本 SHA-256 见 [protocol.json](results/protocol.json)。第一步比较开发种子 821～823 的适配参数，按平均恢复用时选择。正式训练种子为 5101～5110。训练环境的种子是训练种子乘 1000 加批号。验证环境基数为 13400000，正式环境为 24500000 加训练种子乘 100 再加批号。每批 64 条轨迹。另行补充的网格和无二次故障试验使用基数 33900000。

## 方法对照

| 方法字段 | 说明 |
|---|---|
| ours、dqn | 带轮转避让的普通 DQN、重新训练的独立 DQN |
| drama、drama_plus | 验证选出的图模型适配版、加入避让并重新训练 |
| graph_full、graph_td | 图模型辅助损失权重为 1、仅时间差分损失 |
| zoo、zoo_full、zoo_plus | 探测及候选路径维持、健康时长上限放宽到 96、加入避让 |
| no_queue、no_history、fixed | 去除队列输入、去除历史特征、固定源优先级。各自重新训练 |
| event、periodic | 状态变化及周期刷新、固定每 4 时隙刷新。各自重新训练 |
| home | 各自优先选择接入概率最高且未撤销的路径 |
| history、history_plus | 历史概率排序，分别独立选择和加入避让 |
| load、load_plus | 使用最近忙闲、等待位和接入概率的负载规则，分别独立选择和加入避让 |
| reassign、attach | 推理时直接去掉协同 DQN 的避让、直接给独立 DRAMA 加避让，均不重训 |

主场景共 21 项，另外 13 组正式测试各保留 9 项。各方法有相同的物理出口和故障条件。学习对照在本地星形候选图上重新实现，不能据此声称超过原论文的全网络系统。

## 文件与数据口径

- [开发验证](results/selection.csv)、[训练过程](results/training.csv)、[各训练种子](results/by_seed.csv)、[源级配对](results/paired_sources.csv)、[恢复分布](results/distribution.csv)和[案例](results/cases.csv)均为直接导出的 CSV。案例按种子 5101 的原始顺序，分别寻找第一条至少快 3 时隙、至少慢 3 时隙和同用时的源记录。
- [丢包构成](results/packet_breakdown.csv)按所有纳入评价的包计算百分比。[同批次负载比较](results/load_pairs.csv)在所有档位只取相同的前两批环境。[二次故障额外用时](results/sensitivity/penalty.csv)在同一外生过程下计算开关二次中断的差值。[四网关与并发决策一致率](results/agreement.csv)用 `python agreement.py` 从两轮原始记录重算。
- `stable`、`first`、`last` 是各源稳定恢复用时的均值、首包用时的均值和最晚一个源的用时。`p95` 汇总所有源的稳定恢复用时。`by8_pct` 要求所有源都在 8 时隙内恢复。`excess_pct` 为重复选择同一出口的额外请求比例。`reports` 是 64 个时隙可见的广播发送次数。`paired.csv` 的差值为协同 DQN 减去对照，主指标缩短比例以对照均值为分母。两项正式对照采用 97.5% 配对区间，其他区间为探索性 95% 区间。
- `traffic.py` 生成时隙环境并实施排队。`cooperation.py` 运行各源的本地协议。`qnet.py` 实现普通 DQN 与注意力对照，使用 NumPy 显式反向传播。`run_study.py` 负责训练和评估。`geographic.py` 从保存的模型开展补充检验。`plots.py` 从 CSV 生成图 5-8 至 5-12，复用上级目录的中文绘图设置。
- 每个 `results/raw/*.npz` 按方法、轨迹、源、发送时隙排列。`packed & 63` 得到物理中继编号，`packed >> 6` 得到实际到达时延，0 表示未送达，2 表示直接转发，3 表示等待一次。时隙 64 起到达的包在原始记录中保留，计算指标时排除。`meta` 各列为优先级初始偏移、故障持续长度、失效出口编号。主场景与其他场景的方法次序分别为 `protocol.json` 中的 `main_names` 和 `extra_names`。补充数据另存 `links` 和 `positions`，后者按源、中继和接收端排列。
- 全部正式实验共有 26,880 条环境轨迹。跨策略重放合计 334,233,600 个源时隙决策，不能将该数量当作独立样本数。
