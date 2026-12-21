# MotionClean

**v0.1.0 源码预发行版** · [五类过滤算法和使用说明](docs/releases/v0.1.0.md) · 运行 `python -m motionclean.five_report` 生成候选索引。下文保留历史实验入口。

按原始帧筛选人体动作，保留可回放、可撤销的证据。项目按 [Motion-Curation-v3](Motion-Curation-v3/Motion-Curation-v3.md) 实现。[原始包](Motion-Curation-v3/) 和起始版本 `9ce3d2f` 保持原样，[初始工程清单](evidence/baseline/inventory.json) 和 [实验表](evidence/baseline/experiments.csv) 记录了当时可用的入口。

A 判断记录质量。B 单独判断交互、地形和给定假设下的平地支撑。A 通过的完整母集始终保留，B 的失败不改变 A。所有导出均为**候选索引**，默认训练集不变。原始数据、合成注入、下游回放、盲审结果分开管理。

## 毫米级误差、碎片化与策略扰动

[同幅度偏差的实验方法](docs/run-noise.md) · [复算步骤](docs/tolerance-replay.md#7-相同位移的排列方向与误差位置)

在同一批原片位置比较慢起伏、快起伏和打乱顺序，区分人体记录误差、机器人目标变化和估计状态漂移。完整数值与交互页面在本地生成。固定策略仅用于后验对照，决策程序不读取回放结果。

## 文档版与当前版的质量过滤

[离线逐帧对照](evidence/lafan/run-tolerance/index.html) · [两版过滤的优劣与反例](docs/document-comparison.md) · [跑步容差与下游跟踪](docs/run-tolerance.md) · [从原片独立复算](docs/tolerance-replay.md)

在 LAFAN1 的 **77 条录制、496,672 帧**中，文档版 Rawclean 复现与当前 fusion 共同保留 486,166 帧，仅文档版留 44 帧，仅当前版留 9,563 帧，共同排除 899 帧。单处隐藏删帧，文档版拦下 93/453，当前版拦下 280/453。连续三帧完全重复时，文档版更敏感。建议用 fusion 保留原始质量母集，同时保留旧版的短时重复和脚部异常线索。

更大的差异来自后续场景判定。固定相同质量输入和切边，去掉片长限制后，文档 HOI v4 复现比 R2 平地多留 111,486 帧。对 7,734 个已定位的楼梯、登台与跨越过渡帧，文档原生导出保留 1,144 帧，R2 保留 12 帧。参考区间包括动作边缘，不等于错误标签。

四条 Run 的逐段复核试验从上轮候选接回 276 个完整缺口，满两秒时长 **369.83 → 464.63 秒**，其中持续至少 2 m/s 的时长 **14.53 → 38.47 秒**。384 个受力挑战中新增完整放过 5 例。保留额外离地复查可得 431.60 秒，在这批挑战中无新增完整放过。固定机器人策略仅作后验对照。两种方案均未写入默认训练索引。

## 上轮四条 Run 的完整步态周期试验

[离线逐帧复核](evidence/lafan/gait-review.html) · [时长与逐项消融](docs/run-series.md) · [快跑断口](docs/run-speed.md) · [楼梯、登台与浮空反例](docs/run-support.md) · [复算](docs/run-replay.md)

在 28,960 个源帧中，连续满两秒的**复核候选**从 CJH 的 333.93 秒增加到 369.83 秒，片段总数从 1,680 减少到 1,155，原始保留率从 81.60% 降至 78.42%。其中全程至少 2 m/s 且连续满两秒的有 6 段、14.53 秒。若对每处新接回同时要求一整个周期和其中每次非空换脚在六套模型下都通过，长片只剩 310.60 秒。实验分支不改动默认清洗和训练。

[当前区间表](evidence/lafan/run-gait-final/clips.csv)与[严格接回表](evidence/lafan/run-gait-final/cycle_all.csv)均用零基原片区间，按 `scope=mixed`、`long=1` 取相应长片。可从[最初的 1,902 段](docs/run.md)追到[接触和相位](docs/run-phase.md)、[联合起落](docs/run-joint.md)和[首轮八组周期对照](docs/run-gait.md)。

## 完整换脚缺口的折中实验

[四版对照](evidence/lafan/index.html#bridge) · [实验结果与风险](docs/heel-bridge.md) · [逐条指标](evidence/lafan/bridge/by_take.csv) · [逐缺口证据](evidence/lafan/bridge/episodes.csv) · [分预算复核清单](evidence/lafan/bridge-budget/selections.csv) · [假接触反例](evidence/lafan/index.html#clearance)

77 条全量重算，共用空接触单向复核和仅合力条件。原始触点、严格虚拟跟、普通虚拟跟、折中方案的逐帧保留率分别为 **68.33%、68.63%、69.03%、68.79%**。折中版比严格版多保留 763 帧，少 600 个片段，严格满两秒的时长多 341.50 秒。步行保留 93.17%，从 779 段降到 567 段。

73 处楼梯与登台过渡没有新增放行。脚跟标定偏 3° 后，折中方案在 36 例已知几何离地挑战中新增 11 个假接触。**保留为复核实验**，不替换下方的默认 R2 索引。默认 R2 没有叠加单向复核，两张表的基线不同。

## LAFAN1 全量与局部地面更新

[离线对照页](evidence/lafan/index.html) · [保留率与楼梯回查](docs/lafan.md) · [虚拟脚跟、力矩与漏放反例](docs/wrench.md) · [服务器复算](docs/lafan-replay.md) · [原包回放回执](evidence/lafan/source_replay.json) · [复核清单](evidence/lafan/review/queue.csv)

在 62 的现有 LAFAN1 压缩包上完成 77 条、496,672 帧的外部审计。原始质量母集保留 **99.81%**。局部估高 R2 将平地候选从 **61.94% 提至 69.17%**，12 条步行从 **71.66% 提至 92.60%**。整条无候选的录制从 14 条降至 0。首批 5,907 个过渡帧中仍保留 12 个边界帧，追加 1,827 帧全部排除。浅台阶和缓坡有漏放反例，详见[判定限制](docs/lafan.md#真实限制在浅台阶和缓坡)。

- 62 的 `/data1/wang_hu/MotionClean/runs/lafan/local-r2/views.jsonl` 是完整清洗索引。片段身份和保留量均与训练窗口分开。局部估高是新扫描的默认配置，`--terrain-mode global` 可回放旧假设。[变更前版本](https://github.com/xjtu-wang/MotionClean/tree/v3-global-terrain)和旧数据回执保持原样。
- 214 组消融中，普通虚拟跟使保留率达到 69.82%，段数从 14,584 降至 13,190。再强加估计力矩则为 64.14%、22,782 段。近地未接触也能通过这些检验，两项只做诊断。
- 直接在浏览器打开 `evidence/lafan/index.html` 可切换动作族、触点、力学和复核条件。仓库仅同步表格、证据和代码，LAFAN1 在 62 和本地已有的同摘要压缩包上只读复算，原数据不入库。

## HOLD 与旧版方法对照

[离线交互对照](evidence/validation/index.html) · [实验报告](docs/experiments.md) · [复现与撤回](docs/reproduction.md) · [执行状态](evidence/validation/experiments.csv) · [38 张汇总表及指纹](evidence/validation/tables/) · [从原片重算的回执](evidence/validation/source_replay.json)

在本地用浏览器打开 `evidence/validation/index.html`，可对照故障强度、切换分组和方法、拖动报警帧核算窗口代价。页面只含汇总值，无需服务器或原始数据。

- 62 已完成 276 条 HOLD 原始人体录制的校验与重放，合计 2,026,927 帧、4.805 小时。融合版保留 17,298.469 秒质量母集和 11,589.226 秒可采样平地中心。真实支撑依赖和质量准确率缺独立标签。
- 在原 v3 的 [修改前快照](https://github.com/xjtu-wang/MotionClean/tree/v3-pre-legacy)上吸收旧文档规则。Rawclean 和 HOI v4 是按说明实现的可用子集。开发与校准共 222 条，比较 47 种 A 和 18 种 B 配置。隐性丢帧的改善、漂移漏检、滑脚与高速动作的代价均见报告。
- [A 规则开关](evidence/validation/quality_effects.csv)、[B 规则开关](evidence/validation/scene_effects.csv)和[固定开发配置后的预算表现](evidence/validation/budget_transfer.csv)直接给出收益与代价。另做[阈值复核](evidence/validation/thresholds/)，本批 A2 的分组阈值均落在相同下限。
- 建议用 `fusion` 做证据复核，保留 `pairedA1` 作同版本轻量参照。没有启用新的训练数据。本批 HOLD 的 Kuopio 测力包不可用，机器人与策略仅做适配和预检。上方 LAFAN1 的 G1 回放是独立实验。
- **人审入口**位于 62 的 `/data1/wang_hu/MotionClean/runs/hold-v3/desk/index.html`，同目录 `cases.csv` 为 130 条索引。独立初审只取相邻 `release/MotionClean-blind.zip` 内的 24 例。开发包为 `release/MotionClean-development.zip`。两个包不可混发。

## 运行位置

| 位置 | 责任 |
|---|---|
| 本地 `/home/wang/Dataclean` | 唯一开发仓，Git 提交和推送，合成测试 |
| [xjtu-wang/MotionClean](https://github.com/xjtu-wang/MotionClean) | 私有云端代码同步 |
| 62 的 `/data1/wang_hu/MotionClean` | 已提交源码的校验副本，依赖环境、真实扫描、实验与精审 |
| 62 的 `/data1/wang_hu/dataset` | 上游数据及其下载缓存，HOLD 的 Git 元数据仅用于校验来源 |

本地执行 `python scripts/deploy.py` 将当前提交同步到服务器，逐文件核验 SHA-256。脚本不发送未跟踪文件，不在远端工程创建 Git 仓，不覆盖意外的远端改动。已从提交移除的旧文件保留在服务器 `.work/retired`。GitHub 通过本地 `git push origin main` 同步。原始 BVH、测力、身份表、视频包、传感器和人工裁决不上传。

## 离线验证

两端均从工程根目录执行。使用已有的 `.venv` 和 [uv.lock](uv.lock) 锁定的依赖。需要 Python 3.10–3.13、FFmpeg 的 libx264 和 ffprobe。以下命令无需网络。新建环境可在已有依赖缓存下使用 `uv sync --frozen --offline`。

```bash
mkdir -p .work/tmp
export TMPDIR="$PWD/.work/tmp" UV_CACHE_DIR="$PWD/.work/uv"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PATH="$PWD/.venv/bin:$PATH"
(cd Motion-Curation-v3 && python verify_offline.py)
python -m pytest -q
python scripts/audit_choices.py --check
python scripts/build_results.py --check
python scripts/check_lafan.py
python scripts/check_bridge.py
python scripts/bridge_budget.py --check
python scripts/build_lafan.py --check
python -m motionclean.study synthetic Motion-Curation-v3 runs/my-demo --workers 2
```

双击 `runs/my-demo/desk/index.html` 可离线审阅随包夹具。第 145 帧是已知的 27 cm 位移。原速 30 fps 抽帧会错过此帧，慢放保留每个源帧。独立 PNG 可查看 143–147 帧。此例有已知答案，不能用于真实盲测。可选浏览器测试需要本机已有的 Node 和 Chrome，执行 `node scripts/check_results.mjs` 检查交互对照页，执行 `node scripts/check_desk.mjs runs/my-demo/desk` 检查复核页。测试只使用合成裁决。

## 真实数据

在 62 的工程根执行 `python scripts/check_archive.py runs/hold-v3 runs/comparison` 可只读比对本轮发布清单和汇总结果。加 `--verify-zips` 核验两个压缩包，无需解压。范围见[复现与撤回](docs/reproduction.md)。

详见 [来源、作者、许可和加工说明](SOURCES.md)。HOLD 只取原比例、非镜像的人体 BVH，文件必须和固定提交中的 Git LFS 指针大小、SHA-256 及头部相符。每个文件按自己的 Frame Time 解码。名义时间不冒充硬件时钟。保留根位移、足尖和未滤波的 FK，按声明的通道顺序处理世界根、人体子树和道具子树。镜像、缩放和 G1 数据均不在样本池内。

仅在 62 的工程根运行以下检查和实验。沿用上一节的环境。每次用新目录名，输出存在时停止覆盖。下列步骤只读取已经校验的服务器数据。

```bash
H=/data1/wang_hu/dataset/hold
R=runs/hold-replay
mkdir -p runs/acquisition
python scripts/hold_objects.py "$H" --output runs/acquisition/hold-recheck.json
python Motion-Curation-v3/prepare_open_data.py check hold --root /data1/wang_hu/dataset
python -m motionclean.study hold "$H" "$R" --workers 6
```

上面的 `study` 为基础流程。要在 62 新建完整 Rawclean、HOI v4 和融合版对照，使用以下独立入口。保留 `--show` 先逐条查看命令，去掉即可执行。每次指定新的输出位置。

```bash
python -m motionclean.matrix runs/repeat-hold runs/repeat-comparison --root "$H" --workers 6 --show
```

基础流程按顺序建立冻结清单、基线和候选版本、对照试验、下游计划、报告及匿名片段。开发样本与冻结测试按原始录制分组，按弱动作族和强度分层，预览过的录制只进开发集。类别名和道具名用于抽样和统计，不能当作时序真值。校准只用校准组。测试集不用于规则选择。合成回归与真实动作分目录记录。

需要补齐数据时，新增下载入口只允许在 62 的指定目录使用服务器本机的 Mihomo HTTP 代理。下面的 `PROXY` 指向服务器回环地址，可替换成该机实际可用的端口。两个来源可各自重试，脚本不进行本机中转。HOLD 使用已有上游指针检出。Kuopio 仅请求首包及两份元数据。保留未完成的分片，验证通过才改为正式文件名。

```bash
PROXY=http://127.0.0.1:5555
python scripts/hold_objects.py "$H" --workers 5 --fetch-via "$PROXY" --output runs/acquisition/hold-next.json
K=/data1/wang_hu/dataset/kuopio
python scripts/fetch_kuopio.py "$K" --fetch-via "$PROXY" --workers 2
```

## 可复现实验与撤回

统一入口的等效分步命令如下。统一入口和分步命令选一套即可，二者不能复用同一个已写入的目录。

```bash
R=runs/hold-steps
python -m motionclean inventory "$R" --root "$H" --source hold --workers 6
python -m motionclean scan "$R" --root "$H" --tag baseline --min-sole-up -1 --workers 6
python -m motionclean scan "$R" --root "$H" --tag v3 --previous baseline --workers 6
python -m motionclean verify "$R" --tag v3
python -m motionclean.policy "$R" v3 "$R/plans"
python -m motionclean.ablate "$R" --tag v3 --root "$H" --out "$R/experiments" --workers 6
python -m motionclean.report "$R" v3 "$R/experiments" "$R/plans" "$R/report" --previous baseline
python -m motionclean.sample_review "$R" v3 --root "$H" --out "$R/review" --workers 6
```

基线版本允许全部足底法向参与地形高度投票，v3 在 HOLD 上要求估计足底局部 Z 轴与世界竖直的点积至少为 cos(45°)。这项开发假设来自 [H1 低姿态反例](evidence/development/counterexample.md)，只影响证据和候选视图。使用同一输入和阈值比较保留量。已有版本始终可读。

```bash
python -m motionclean scan "$R" --root "$H" --tag mu035 --previous v3 --mu 0.35 --workers 6
python -m motionclean verify "$R" --tag baseline
```

单独调整摩擦时复用原始特征、接触和质心导数，仅重求有关力学项并重建索引。改变确定损坏帧、切点、接触或平面拟合条件时重新分段计算。计算门控的预估成本时按模块追溯最近实算版本。撤回候选版本时先核验旧版，再把读取路径指回 `$R/scans/baseline/views.jsonl`。不要改名替换、合并旧结果或变更训练器默认值。原件变动、跨组泄漏或边界校验失败时不得使用对应清单。未来若存在已约定的预算，须再核对漏放、误删、复核开销、长尾覆盖和下游回退。

### 查找结果

| 相对运行目录的文件 | 内容 |
|---|---|
| `protocol.json`、`freeze.json`、`inventory.jsonl`、`coverage.jsonl`、`split.jsonl` | 输入、校验码、原始录制、名义帧率、单位、坐标、分组和分母 |
| `cache/*.a.npz` | 原始位置摘要、局部旋转差分、预测残差和连续线索 |
| `scans/v3/params.json`、`calibration.json`、`checksums.json` | 提交版本、参数、校准组和快照哈希 |
| `scans/v3/quality_intervals.jsonl`、`quality_events.jsonl`、`quality_hints.jsonl`、`quality_boundaries.jsonl` | 质量区间、异常事件、提示及独立的坏帧、断边与复核（边界文件见新版扫描） |
| `scans/v3/scene_intervals.jsonl`、`records/*.json`、`cache/*.b.npz` | 支撑、地形、交互、资产来源、接触、连续残差及求解状态 |
| `scans/v3/views.jsonl`、`errors.jsonl`、`results.jsonl` | 可逆清单、阶段失败、逐条记录状态 |
| `experiments/` | A 受控扰动与预算曲线、B 模块消融与反例、抽检和敏感性缓存 |
| `report/` | 逐族保留量和配对增减、按录制聚类的区间、D 与 V 重叠、资源成本和权限 |
| `plans/` | 机器人缺口、命令、分组清单、失败分母和各组训练计划 |
| `review/development/`、`review/blind/` | 首轮匿名画面和帧表。盲审目录不含预测或映射密钥 |
| `desk/`、`release/` | 非独立开发精审、离线压缩包、校验清单与交付回执 |

`evaluation_only/` 仅供评测端。请单独发放盲审压缩包，避免接触开发记录、人工注入点或源文件对照表。开发集和盲审包的 ID、原始 take 和裁决命名空间分别校验。浏览器不向网络发出数据请求。

### 索引语义

所有源帧从 0 开始，区间为左闭右开。新版 `index_version=2` 的清洗索引保留完整片段，包括单帧。源时钟缺口、切边以及平地高度变更都不会被跨越。每段的 `translation_z_m` 和 `inverse_z_m` 是互逆的常量。不同视图可以重叠，时长只在同一视图、同一原始录制内取并集。

需要研究采样代价时另行执行下列命令。输出到新目录，输入索引与片段状态保持不变。

```bash
python -m motionclean.training "$R/scans/v3/views.jsonl" "$R/starts-strict" --mode strict
python -m motionclean.training "$R/scans/v3/views.jsonl" "$R/starts-return" --mode return
```

`strict` 将历史 0.25 秒、未来 0.50 秒和求导保护 0.12 秒分别按名义帧间隔向上取整。中心为空也保留原区间。`return` 按片内重置回填与截尾，末尾留两步，极短片退回片首。另有 `past`、`clamp` 和 `two_steps`，[五种诊断](docs/lafan.md#训练窗口已独立)均不跨片。历史 HOLD 冻结表仍保留旧版严格中心指标。

- `minimum` 保存格式可读部分，`quality_pool` 保存 A 通过的完整母集。
- `b_only` 保持 B 独立，必要时对含异常的原始输入另算，失败进入预检和分母。
- `flat_candidate` 需要 A 通过、单平面、几何可解释且没有活动的交互标记。实际负载、接触和策略兼容性仍待确认。未见道具轨迹时，交互保持未知。
- `hoi_candidate` 和 `terrain_candidate` 保留交互或过渡及前后连续上下文。`core` 标识命中范围。二者可共存，均不直接进入训练。
- `review` 索引可疑证据和分歧。所有清单为 `review` 权限，没有获准训练的样本。

### 证据边界

A 可选 `rawclean`、`raw_adaptive` 与 `fusion`。跨部位投票、疑似插值、局部振荡、跟趾异常和重复记录分别保留原因。脉冲隔离坏帧，永久台阶仅断边，所有滤波与拟合遵守分段。A0 只查输入完整性。A1 加局部旋转、同步位移、残差、冻结追赶和肢段邻近。A2、A3 分别增加校准或漂移，A4 合并，A4sim 另记自相似。欧拉角先转换旋转，使用四元数最短弧。无网格时邻近不能证实穿透。高脚、低脚和低根点只写提示。

每种故障从同一未注入窗口另取一份副本，位置、时长、幅值和随机种子可追溯。脉冲按峰值时间匹配，持续故障按时间 IoU 匹配，先最大化一对一匹配数。默认 50 ms 和 0.5，另报 25 ms 和 0.65、100 ms 和 0.35。永久台阶按断点计，另记后续受影响范围。未注入部分只能作为正常时长的近似。保护窗损失与不加保护的损失分别保留。校准组结果含拟合内诊断，冻结测试不参与选择。

B 比较 S、G、G+D、G+V、G+D+V、文档中的 HOI v4 可复现子集、G+v4 和融合版。S 的双足静态投影只用于比较。G 在连续片段上提议足、手、膝接触和支撑表面。D 在无力矩、同法向时用精确圆锥投影，异向合力迭代补充锥面方向，已知力矩时校验多面体约束下的非负解与最优性，另有圆锥误差对照。短窗 QP 在同相内软约束力的变化。HOLD 的分段质量是诊断先验，缺少可信个体惯量，只计算按体重归一化的力残差，力矩留空。默认按源帧固定相位约 12 Hz，接触切换与落地加密，分族小样本逐源帧比较平滑、容差和摩擦的八种组合。受控回归另有已知惯量与替代支撑。LAFAN1 增加了估计个体分段惯量的[独立消融](docs/wrench.md)，没有实测惯量。相关定义见 [Caron 多接触动力学](https://scaron.info/ntu-2016/)。

V 使用道具刚体轨迹、估计包围盒和相对运动，缺少独立相机视频。交互与外力依赖各自判断。D、V 的全量缓存用于离线模拟全开、争议触发和禁用，另对未触发区域按两秒块以 10% 概率抽检。触发方案成本包含上下文的线性估计，不当作线上实测。未获得反事实真值时 R、F 和平地污染率均为空。U 包括复核和未评估，各自时长单列。尚未约定上线预算，各模块维持记录或复核权限。

## 人工精审与独立评测

本轮交付在原 106 条开发记录上增加 24 条基线分歧与随机一致样本。下文说明基础流程。交付版 `review-paired` 对应 `fusion`，精确的二次复核与导入命令见[交付步骤](docs/reproduction.md#视觉审查与最终交付)。

开发队列以约六秒的互斥时间段为抽样单元，保留各阶段分母、随机种子和条件入样概率。先从每段均匀选择一个参考时点，在无质量报警且符合平地候选的对照中抽 15 条，另取 5 条随机未进候选的对照。再从剩余时段中抽取严重报警 30、临界 25、分歧 20 和长尾 10，不足时调配。普通行走与携物移动、下蹲与疑似坐下、抬脚与高度过渡优先复用已选上下文，缺项才从未用时段补充。上述样本用于排错。另在冻结测试中独立均匀抽取 24 个原始时间点，可重复抽到同一 take，保留分母和有放回抽样概率。

```bash
python scripts/inspect_sheet.py "$R/review/development" 0 --count 6 --out "$R/first.png"
python scripts/inspect_sheet.py "$R/review/development" 0 --track detail --out "$R/detail.png"
```

第一遍仅看原始 FK，独立填写三项初判、可见事实、最强替代解释与最小反证。前后文可重叠。固定相机的概览、逐源帧慢放及五张邻帧共享原始时钟，每段内部三视角共用比例尺。连续原片足够长时另附最长 24 秒的概览。切换窗口时检查标尺变化。非独立自审的 CSV 字段见 [夹具样例](evidence/development/fixture_observation.csv)。真实运行时必须对应本次匿名 ID，不能把夹具记录用于真实批次。

```bash
python -m motionclean.review build "$R" v3 --root "$H" --previous baseline \
  --folder "$R/review" --notes evidence/development/hold_observations.csv --out "$R/desk" --workers 6
python -m motionclean.delivery "$R" "$R/review" "$R/desk" "$R/release" --workers 6
```

第二遍在观察锁定后生成接触、道具假设、根轨迹、足部世界高度和力学残差。交付前核验五张关键帧、解码数、源时钟、标签隔离和压缩包校验。进入解压后的目录可运行 `sha256sum -c SHA256SUMS`，随后打开 `index.html`。开发包提供优先级队列和 `cases.csv`，独立盲审包无推断数据。J/K 前后切换片段，方向键切换五张关键帧。不要把浏览器草稿当成已提交裁决，离开前导出 JSON。按中间原帧裁决，无法确认时可保留未知。人类结果另存新版本。

```bash
python -m motionclean.review adjudicate "$R/desk" "$R/reader-1.json" "$R/human-v1" --compare "$R/reader-2.json"
python -m motionclean.assess "$R" v3 "$R/review" "$R/blind-reader.json" "$R/blind-results-v1"
```

第二位审阅者可选。比较只统计重叠记录的一致性。独立评测要求包号、映射和扫描快照匹配。骨架判断只用于描述性比较。若另有已核验的反事实参考，可按 [评测契约](motionclean/assess.py) 传入 `--references`，同帧同源并说明证据来源。接触或座面外观本身不能证明移除外力后必然失败。无论哪种裁决，程序均不自动启用训练清单。

## 可选实测与下游接口

Kuopio 只处理已通过 Zenodo 整包校验的 01 至 17 号受试者 mocap C3D。身份与体重表、静站校准和传感器放在私有目录。排除表内无效试次。下列命令按顺序用不同进程执行。预测器只有标记轨迹，结果锁定后才匹配传感器。

```bash
K=/data1/wang_hu/dataset/kuopio
Q=runs/kuopio-example
python -m motionclean.kuopio unpack "$K" "$K/mocap-v1"
python -m motionclean.kuopio separate "$K/mocap-v1" "$Q"
python -m motionclean.kuopio predict "$Q/motion" "$Q/predicted"
python -m motionclean.kuopio match "$Q/predicted" "$Q/scores.jsonl" --sensors "$Q/sensors"
```

标记与模拟量的频率、首样时间、数量和单位必须一致。先查静站、离地、力轴和体重范围，再统计有效覆盖内的接触时序、压力中心和地面反力。缺失覆盖或测力不足时留空，绝不与 HOLD 直接按帧配对。回归测试生成的 C3D 仅验证读写与计算。

### 机器人

[robot_eval.py](motionclean/robot_eval.py) 接收源轨迹、同一目标约定的关键点以及由实际机器人求得的 FK。输入为不含 pickle 的 NPZ，位置用米，时间用秒，四元数用 xyzw。以下为接口示例，要求提供自己的真实输入。

```bash
python -m motionclean.robot_eval source.npz target.npz robot.npz robot-config.json result.json \
  --cut-target cut-target.npz --cut-robot cut-robot.npz --cut-config cut-config.json --guard-frames 12 \
  --replay triplet.mp4 --diagnosis observations.json
```

- 源文件含 `source_sha256, frame, time, xyz`，可附 `expected_target`。配置字段见 `RobotConfig`，固定机器人、求解器参数、初始化、缩放及源校验值。
- 目标和机器人共用唯一关键点名 `names`，各自提供单调的 `time` 及 `xyz[T,K,3]`，`kind` 分别为 `target` 和 `robot_fk`。可提供 `quat`。回放还需要三条流各自的 `names, parents, root`。
- 目标可给出 `stance, floor_z`，机器人可给出 `contact, sole_z, q, qmin, qmax, qd, vmax, tau, taumax, collision_depth`。不插值填补缺失结果。分别报告配对数、中位数、P95、最坏时间和有效分母。
- 原始与切窗配置分别提供，目标与 FK 的名称、参考约定和相同时间的有限点必须配对。上例可选参数用于比较共同内区与边界，生成同步回放，并按外部提供的 `source_ok, target_ok, robot_ok, boundary_only, policy_ok` 证据排查归因。没有实际输入时，计划中的机器人指标为 null，不用人体骨架代填。

### 策略

[downstream.json](configs/downstream.json) 的空字段代表缺失依赖。[policy.py](motionclean/policy.py) 只生成预检、数据池与命令。默认比较 minimum、A、B、AB 四组，每组设原始可用量、等时长随机和同类型同强度匹配三种口径，使用 11、29、47 三个配对种子。等预算按源中心三秒块抽取，每组误差保留在一个原始帧的量级。报告匹配时丢失的类别，避免把删除长尾解释为收益。

可选 `robot_decisions` 指向独立的原始帧区间表。每行提供 `take, sha256, start, end, robot_sha256, parameters_sha256, initialization, target_convention, scale, decision`，裁决枚举为 `viable, failed, unknown`。仅用可行区间与 AB 求交并重新收缩窗口，另设 AB_robot 对照。禁止跨机器人配置或覆盖 A。正式评测须固定测试清单、机器人、预算和参数。SR、MPKPE、早停等按同一 take 和种子配对，`paired_cluster` 分开给出两类变异。不能把训练 reward、力学回归或命令生成当作策略成绩。
