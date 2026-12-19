# 智慧路灯跨区域网关协同故障恢复

本章仅采用离散时隙仿真，所有网关共用同一仿真时钟。单跳传输占一个时隙。稳定恢复用时从故障注入起算，至接收端首次收齐同一源在故障后生成的连续三个序号。

先看[第五章实验正文](第五章_跨区域网关协同故障恢复实验.md)。保留同级的 figures 目录即可在支持本地图片和 LaTeX 公式的 Markdown 编辑器中阅读。另附[四网关基础仿真计划](实验计划.md)、[Word 版](跨区域网关协同故障恢复实验计划.docx)和 [BibTeX 文献库](references.bib)。

## 固定接收资源时的规模实验

先看[图 5-13 的六档规模曲线](figures/fig13_shared_backhaul.png)和[图 5-15 的固定业务量对照](figures/fig15_active_sources.png)。第 5.10 节的主条件是 B 每时隙提供 32 个接收机会，各中继独立申请。32 为仿真假设。每档 10 个训练种子，各 256 条新轨迹。

| 网关数 | 活跃源 | DRAMA 适配版用时 | 协同 DQN 用时 | 协同 DQN 丢包率 | 较 DRAMA 缩短 |
|---:|---:|---:|---:|---:|---:|
| 11 | 4 | 6.904 | 6.083 | 17.73% | 11.89% |
| 25 | 10 | 8.047 | 6.899 | 23.90% | 14.26% |
| 36 | 14 | 8.455 | 7.382 | 26.23% | 12.70% |
| 64 | 25 | 10.100 | 9.005 | 34.97% | 10.84% |
| 88 | 35 | 12.390 | 11.293 | 42.79% | 8.85% |
| 100 | 40 | 13.542 | 12.513 | 46.10% | 7.60% |

36 扩到 64 个网关时，若活跃源随之从 14 增至 25，协同 DQN 的稳定恢复用时增加 1.623 个时隙。若始终只有 14 个源发送，则由 7.382 降至 6.428。在同一批 64 网关场景中，同时加入 11 个源使原有 14 个源多用 2.564 个时隙。这个对照将增加中继的收益和增加并发业务的代价分开。

[设计和复现方法](concurrent/backhaul/README.md)包含故障时序与数据格式。[规模增量](concurrent/backhaul/results/growth.csv)、[接收方式对照](concurrent/backhaul/results/change_by_receiver.csv)、[固定 14 个源](concurrent/backhaul/results/fixed_load/summary.csv)、[二次故障额外用时](concurrent/backhaul/results/outage_cost.csv)、[观察窗口](concurrent/backhaul/results/matched_windows.csv)和[重训检验](concurrent/backhaul/results/retrained/summary.csv)可直接查看。

## 不限制接收端并发时的模型迁移对照

第 5.7～5.9 节保留首轮并发实验。各中继独立服务，B 可同时接收所有中继的转发。

[规模选择与对应文献](concurrent/并发仿真实验设计.md)列出同类研究的实验规模、实际路灯项目的网关数和本实验的角色划分。[多网关复现说明](concurrent/README.md)给出所有脚本与指标。[逐规模汇总](concurrent/results/summary.csv)、[配对区间](concurrent/results/paired.csv)、[同一批轨迹的并发源数比较](concurrent/results/load_pairs.csv)与[额外故障用时](concurrent/results/sensitivity/penalty.csv)均可直接查阅。

| 环形邻域下的网关总数 | 活跃源数 | DRAMA 适配版（时隙） | 协同 DQN（时隙） | 平均缩短 |
|---:|---:|---:|---:|---:|
| 11 | 4 | 6.4846 | 5.7547 | 11.26% |
| 25 | 10 | 6.9033 | 5.8827 | 14.78% |
| 36 | 14 | 6.7701 | 5.9098 | 12.71% |
| 64 | 25 | 6.6169 | 5.8078 | 12.23% |
| 88 | 35 | 6.7355 | 5.9388 | 11.83% |
| 100 | 40 | 6.7930 | 5.9626 | 12.23% |

模型仅在 36 个网关的环形候选邻域训练。主场景每条轨迹有 14 个源同时发送，争用 21 个中继出口，对端为 B。与 DRAMA 适配版相比，协同 DQN 的平均稳定恢复用时缩短 12.71%。当 DRAMA 和简单负载规则也使用轮转避让时，平均用时分别为 5.8981 和 5.8707。数据支持协同避让的作用，未体现普通 DQN 的独立优势。全部数据来自离散时隙仿真。

第 5.9 节另有 36 和 100 个网关的平面网格以及开关二次中断的成对检验，均在主分析完成后追加。[补充方案](concurrent/补充验证.md)及[结果表](concurrent/results/sensitivity/summary.csv)单独保留。

## 四网关基础实验

主场景是 A 到 B 的直连中断，24 时隙后随机一条中继至 B 的链路再中断 4～12 个时隙。数据均为独立仿真。前沿方法是按四网关环境重新实现的适配版。均值差异见 [配对结果](results/paired.csv)，边界条件见[分场景汇总](results/summary.csv)。DQN 相比同信息的历史概率排序未体现明确的独立增益。

### 如何复核四网关结果

在本目录运行。测试环境为 Python 3.12.16、NumPy 2.3.5，CPU。建议先在虚拟环境安装依赖。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/test_recovery.py
python src/audit.py --retrain
python src/study.py replay --out results --jobs 4
```

第一项检查时序和网络梯度。第二项独立核对正式与补充实验的逐包数据及正文表格，并重训种子 4401 的三个模型。最后一项逐一加载 100 个模型，比较所有正式场景的实际决策、投递、消息计数与保存记录。不同数值库可能导致重新训练出现浮点差异。

### 重新训练四网关模型

新结果写入 replication，不覆盖随包数据。完整重跑只依赖 NumPy，无需旧工程、硬件、网络服务或 GPU。

```bash
python src/study.py run --out replication/main --jobs 4
python src/analyze.py --out replication/main
python src/supplement.py --weights replication/main --out replication/extra --jobs 4
```

### 四网关文件索引

- [正式配置](results/protocol.json)记录场景、训练种子、代码摘要及主指标。10 个训练种子为 4401～4410。训练环境种子取训练种子乘 1000 加批号。测试环境种子取 75000000 加训练种子乘 100 再加批号。开发阶段使用另行生成的轨迹及种子 751～754。配置摘要固定后执行正式测试，期末权重用于评估。
- [逐种子结果](results/by_seed.csv)、[训练过程](results/training.csv)、[恢复分布](results/distribution.csv)、[路径暴露](results/exposure.csv)、[案例](results/cases.csv)分别给出统计、验证曲线、累计恢复率、受影响轨迹分组与逐时隙复盘。表内 stable 和 first 对应稳定恢复和首次送达用时，单位为时隙。loss_pct 为评价窗口内丢包率，whole_loss_pct 为直连中断全窗口丢包率。updates 为状态报告数，ctrl_hops 含端到端回执，signal_bytes 仅含状态载荷。
- [补充实验](followup/summary.csv)用另一组轨迹检验网关静默，沿用主实验权重。其种子基数为 86000000。补充数据单独保存，不参与主结论的筛选。
- results/models 保存 NumPy 权重和适用的经验表。两组 raw 目录内每个 NPZ 对应一个场景和一个种子，方法顺序见各自 protocol.json 的 methods。via 与 ok 用小端位序压缩，依次按方法、轨迹、字节排列，用 numpy.unpackbits(array, axis=-1, bitorder='little') 解为每条 64 位序列。via 中 0 表示 C，1 表示 D。ok 中 1 表示成功。reports 为通报条数，主实验另含 payload 及 meta，后者各列依次为首次故障时刻、二次故障中继、持续长度、C 是否快变、初始偏好。
- src/world.py 是时隙仿真器，calibration.py 实现频率表，networks.py 是普通 DQN 和注意力网络，policies.py 给出协议、对照和消融。正式与补充代码均以本地数据独立运行。每次读取权重均关闭 pickle。
- figures 内有 16 幅 PNG 和配套矢量 PDF，前 7 幅为四网关实验图。重新绘图另需 ReportLab 4.4.10 与 pdftoppm，在本目录分别运行 python src/figures.py、python concurrent/plots.py 和 python concurrent/backhaul/plot_pressure.py。非 macOS 环境需通过 CN_REGULAR 和 CN_BOLD 指定中文 TrueType 字体文件。图和结果已经生成，无需安装这些工具即可阅读。
