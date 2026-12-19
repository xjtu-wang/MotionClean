# 在同一工程内复现和审阅

> 本页记录 [全局估高版本](https://github.com/xjtu-wang/MotionClean/tree/v3-global-terrain)的 HOLD 冻结实验与历史训练窗口口径。当前新扫描默认局部估高，完整索引和训练适配分开。LAFAN1 的 [R2 结果](lafan.md)、[力矩消融](wrench.md)与[复算步骤](lafan-replay.md)另列。回放历史 HOLD 结果请使用本页的版本和回执。

[实验结果与取舍](experiments.md) · [命令入口](../motionclean/matrix.py) · [原始规范](../Motion-Curation-v3/Motion-Curation-v3.md) · [证据目录](../evidence/validation/)

## 查阅离线结果

在本地用浏览器打开[离线交互对照](../evidence/validation/index.html)。页面内嵌开发和校准组的汇总结果，浏览器不请求外部文件。切换故障和规则可比较时间命中、危险窗口与额外损失。预算复核页保留开发组选择，显示同样配置在校准组的代价，可按约 60 / 120 Hz 复查阈值作用。利用第 150 帧示例拖动预测位置，可核对窗口保护的左右边界。页面的核验栏另列全量源帧回放及精审包指纹。独立初审只使用盲审包，不向初审者分发结果页。

本地工程根执行 `.venv/bin/python scripts/audit_choices.py --check` 重算预算转移和 A、B 差值表，执行 `.venv/bin/python scripts/build_results.py --check` 校验汇总表 SHA-256、回放来源和页面内容。去掉 `--check` 重新生成页面。可选的 `node scripts/check_results.mjs` 使用已安装的 Chrome，禁止外网请求，遍历 3,240 个方法与故障选择、150 个预算组合并检查小屏布局。可通过 `CHROME` 指定本机可执行文件。测试截图和临时目录存入 `.work/result-browser/`。

## 已完成的运行

本轮实际使用的完整 HOLD 原件、扫描缓存和两份精审包都在 62。下文在服务器上从 `/data1/wang_hu/MotionClean` 执行。无需重新下载。原片、身份表、私有映射、完整动作索引和视频压缩包不在 Git 中。仓库仅保留代码、文档、离线示范、去身份的开发自审记录和汇总证据。代码在本地 `/home/wang/Dataclean` 用 Git 管理。云端同步和服务器发布分别由本地 `git push origin main` 与 `.venv/bin/python scripts/deploy.py` 完成，二者均取已提交版本。

```bash
cd /data1/wang_hu/MotionClean
export PATH="$PWD/.venv/bin:$PATH"
mkdir -p .work/tmp
export TMPDIR="$PWD/.work/tmp"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
H=/data1/wang_hu/dataset/hold
R=runs/hold-v3
C=runs/comparison
for tag in baseline v3 pairedA1 fusion fusion035 fusion_cold
do
  python -m motionclean verify "$R" --tag "$tag"
done
```

| 入口 | 读法 |
|---|---|
| `$R/protocol.json`、`freeze.json`、`inventory.jsonl`、`split.jsonl` | 先核源提交、SHA、坐标、名义频率、母片、组别及分母。只有校准组用于拟合 |
| `$R/scans/fusion/records/`、`cache/` | 按原始 ID 关联 A、B、道具资产、时间、接触、拟合、动态分数与求解状态。失败见 `errors.jsonl` |
| `$R/scans/fusion/quality_intervals.jsonl` | 配套 `quality_events.jsonl`、`quality_hints.jsonl`、`quality_boundaries.jsonl` 分开保存报警、提示、坏帧、断边与复核 |
| `$R/scans/fusion/scene_intervals.jsonl`、`views.jsonl` | 交互、支撑、地形、可逆候选与原始半开区间，包含场景事件核心、前后文和常量高度变换 |
| `$R/experiments-fusion-costed/`、`report-fusion-costed/` | 对照、门控、逐族时长、计分、缓存和处理成本。较早 `report-fusion` 的热缓存部署开销估计已经修正 |
| `$R/plans-fusion/` | 固定种子和数据池的检查、命令与失败分母。不会调用训练器 |
| `$C/a-v3/`、`a-v3-report/` | 原片、每条独立副本的干预记录、47 臂逐事件预测、时间与中心计分、配对区间和预算曲线 |
| `$C/b-v1/`、`b-v1-report/` | 固定 A1 的共同 B 输入、历史导出、18 臂、反事实、逐臂索引、同意与分歧抽样、配对区间 |
| `$C/source-replay/` | 从原始 BVH 重新推断两套决策，逐个核验完整中心依赖窗 |
| `$C/thresholds-v1/` | A2 分组回退、固定下限、单项阈值与干预前分组消融。发布 [7 臂结果和合成对照](../evidence/validation/thresholds/)，逐条记录仅留服务器 |
| `$C/export-v3/` | 38 张汇总表及哈希，与 [Git 中的发布表](../evidence/validation/tables/)对应，不含单条录制身份 |
| `$R/desk/index.html`、`cases.csv` | 可直接打开的开发精审与风险队列。只在首轮观察锁定后查看量化证据 |
| `$R/release/` | 两个已验签的独立包与 `receipt.json`，只向独立审阅者提供盲审包 |

### 验收与撤回

本轮 `bcbffbb` 本地 425 项测试通过。服务器先在 `6d7ba5c` 通过 422 项，随后只改了文档、测试和只读核验脚本，服务器另跑两份相关测试文件共 4 项均通过。两个版本的清洗与实验代码一致。原始离线包验证通过。浏览器回归覆盖两套离线页面的交互与窄屏排版。

**已有批次可以只读核验。** 保持本节开头的 `R=runs/hold-v3`、`C=runs/comparison`，运行 `python scripts/check_archive.py "$R" "$C"`。它比对已发布的冻结清单、6 份扫描校验清单、15 组实验的清单或汇总、配对报告、38 张主表、交付回执与包大小，默认不读原片、缓存内容或压缩包正文。加 `--verify-zips` 会顺序核验两份 ZIP 的 SHA-256，无需解压。校验目标是本次固定发布，重新生成的其他批次请另建回执。小文件核验无法发现保留清单却单独改坏的缓存正文。

完整复查会逐个核对原件签名，重算 A、B 和独立 B-only，另用所有合法中心上的累计计数验证索引。只写入指定的新目录，不读取测试标签。已有 `source-replay` 是本轮回执。

```bash
python -m motionclean.replay_check "$R" "$H" "$C/source-replay-next" --workers 6
python -m motionclean.public_results "$R" "$C" "$C/export-next"
python -m pytest -q tests/test_published_evidence.py tests/test_choices.py tests/test_results_page.py
```

校验不通过时先查 `source-replay-next/records.jsonl` 和对应逻辑的原始帧号。保留所有旧版本，将读取指针从 `scans/fusion/views.jsonl` 切回已核验的 `scans/pairedA1/views.jsonl`。如需历史行为，`scans/v3` 是旧代码 `6320a01` 的冻结输出。不同清单的中心和保护窗不可拼接。权重、姿态、坐标及训练器默认值均未改动。

## 新建一次完整的比较

统一入口的 32 步参数解析和关键路径衔接已在[离线测试](../tests/test_matrix.py)中验证。各阶段的实测批次对应下表中的提交。统一入口新增后从该入口再次运行了 `contact` 至 `wrench` 三步，76 份非协议输出与前一批逐字节相同。没有在同一提交下从零再跑整套 32 步。原有扫描与对照分别占约 8.4 和 1.4 GiB，新增一份完整运行还需要临时空间与渲染时间。

使用已有环境和校验过的 HOLD 目录。下列两条命令分别打印 32 个步骤和执行同一序列。两个参数是同一工程下的不同新输出位置。已有目录不会被覆盖。命令不申请账户、不拉取数据、不安装依赖、不使用 GPU、不执行训练，也不接触盲审标签。

```bash
R=runs/repeat-hold
C=runs/repeat-comparison
python -m motionclean.matrix "$R" "$C" --root "$H" --workers 6 --show
python -m motionclean.matrix "$R" "$C" --root "$H" --workers 6
```

若已经完成某一阶段，`--start` 与 `--stop` 指定包含起止项的连续区间。例如使用新的空输出，已有 `prepare` 的清单可从 `--start pairedA1` 接续。单个阶段可从 `--show` 复制命令并改用新名字排错。不要把中断产生的半份文件当作已完成的快照。生产批次由各模块按序执行，后来补入的入口将命令收在一起。下面列出关键分工。

| 步骤 | 实现与版本 | 目的 |
|---|---|---|
| prepare | `study hold`，原始快照 `6320a01` | 原片 SHA、分组、校准、参考清单、抽检与匿名首轮素材 |
| pairedA1、fusion、fusion035 | `scan`，`014ca07` | 新版 A1 与 G+D+V，融合版，摩擦 0.35 敏感性。检查无漂移后才重用几何 |
| fusion_cold | `scan`，`3896555` | 不给 previous，重算六份清单。A 读原片，B 重新求解 |
| plans、diagnostics、report | `policy`、`ablate`、`report`，成本校正 `0a8cba5` | 三个配对种子，门控与两档摩擦、容差、平滑尺度 |
| thresholds | `calibration_audit`，`8c7f995` | 先比对封存的 A1、A2，再验证共同阈值是否能复现分组收益 |
| quality、quality-score、matching | `benchmark_a` 与 `score_a`，`3053984`，`matching_audit`，`321ac9c` | 28 种注入、47 配置、窗口成本与三档事件容差 |
| quality-controls、tempo、interpolation | `ac98f74`、`bd1923a`、`3896555` | 正常负例、同位置降采样与噪声、编码和边界反证 |
| scene、scene-score、counterfactual | `benchmark_b`、`score_b`、`counterfactual`，`2a54aef` | 同一 A 输入下的 B 检测与导出，J1 开发反事实。旧对照 `before.json` 由 `ea84a37` 生成 |
| coverage、risk | `76a1b82`、`d291c7e` | 开发集网格、完整段搜索、丢失的动作与窗口 |
| contact、contact-review、wrench | `eca741b`、`ce24cbb`、`0aa9135` | 已知与推断接触、条件核验机会、已知力矩圆锥几何 |
| assets、gaps、fast | `3896555`、`e48c63f`、`946e43d` | 隐藏与远物体、局部缺测、快速动作的窗口阻断 |
| replay、draw | `bc984a4`、`89784ad` | 原片重放和扩充开发抽样，保持盲审索引及密钥不变 |

用当前代码新建的 `baseline`、`v3` 会包含其后的边界和数值修正。要逐字节核对历史输出，使用 `runs/hold-v3` 保存的快照、[固定版本表](../evidence/validation/tables/provenance.json)与 Git 标签。新运行的版本号、墙钟耗时、压缩元数据和抽样结果可能不同。原始附件和私有链接不需要参与复算。校准只从本次输入冻结的组中产生。

### 核心命令示例

以下按既有冻结清单读取，输出到示例新目录。前半段适合只比较新的检测器，后半段适合只对旧预测重新计分。

```bash
R=runs/hold-v3
C=runs/comparison
python -m motionclean scan "$R" --root "$H" --tag raw-check --mode rawclean --variant G --workers 6
python -m motionclean scan "$R" --root "$H" --tag adaptive-check --mode raw_adaptive --variant G --workers 6
python -m motionclean scan "$R" --root "$H" --tag mu-check --mode fusion --variant fusion \
  --previous fusion --mu 0.35 --workers 6
python -m motionclean.score_a "$C/a-v3" "$C/a-rescore"
python -m motionclean.score_b "$C/b-v1" "$C/b-rescore"
python -m motionclean.matching_audit "$C/a-v3" "$C/match-rescore"
python -m motionclean.calibration_audit "$R" "$H" "$C/a-v3" "$C/thresholds-repeat" --workers 6
```

文件名/运动学的 `HOI_sem`、`HOI_kin`、`HOI_v4` 仅在 `benchmark_b` 中使用。它们给出文档筛选器的否决标记，不能直接生成反事实支撑真值。`--mode fusion` 仅选择 A，`--variant fusion` 仅选择 B。A 也可分别选 `A0` 至 `A4`、`A4sim`、`rawclean` 和 `raw_adaptive`。默认命令仍保留 A1 与 G+D+V。

## 视觉审查与最终交付

### 取用本轮包

开发人审打开 `runs/hold-v3/desk/index.html`。密封初审只分发 `runs/hold-v3/release/MotionClean-blind.zip`，不得同时附上 `evaluation_only/`、本报告、算法清单和自审观察。两个 ZIP 的 SHA-256 可在 `receipt.json` 或 [provenance.json](../evidence/validation/tables/provenance.json)核验。解压至不同位置并在各自目录执行 `sha256sum -c SHA256SUMS`，打开 `index.html`。精审页可离线使用。J/K 切换片段，方向键切换五张相邻帧。裁决针对中间原始帧，质量、交互、平地三项分开记录。关闭之前使用导出按钮存 JSON，保留原稿。

### 复核本次已冻结首轮观察

以下命令仅适用于本轮已锁定的匿名编号、源帧和映射。`review-paired` 的算法快照对应 `fusion`，旧的 `review` 对应 `v3`。新一轮抽样必须用同批观察，不能拿下面的 CSV 套到不同样本。制作新包前先在无叠图的 `review-paired/development` 上观察，按 [首轮 CSV](../evidence/development/paired_observations.csv) 记录。另以 [更正 CSV](../evidence/development/hold_resolutions.csv) 记录第二遍反证。

```bash
R=runs/hold-v3
python -m motionclean.review build "$R" fusion --root "$H" --previous v3 \
  --folder "$R/review-paired" --notes evidence/development/paired_observations.csv \
  --out "$R/replay-first-pass" --workers 6
python -m motionclean.review_checks "$R" "$H" "$R/replay-first-pass" "$R/replay-checks" --workers 6
python -m motionclean.reconsider "$R/replay-first-pass" evidence/development/hold_resolutions.csv \
  "$R/replay-desk" --measurements "$R/replay-checks"
python -m motionclean.delivery "$R" "$R/review-paired" "$R/replay-desk" "$R/replay-release" --workers 6
```

对应的原始目录为 `paired-first-pass`、`recheck`、`desk`、`release`。第一遍记录没有独立性保证。浏览器初始隐藏算法面板，开发审阅者可主动展开。拟合盒面、估计接触和质心都属于推断。视频中的投影交叉不证明人体网格穿透。

### 收到独立裁决后

在评测端另建输出，两个读者可各交一份原始 JSON。只有独立的同源反事实参考才可用 `assess --references` 补齐 R、F 和污染率。均匀时间抽样计量是抽样点数，不能当作连续真值秒数。人员部分填写、同一条记录多次抽中、无法判定和缺标签均保留在分母中。

```bash
R=runs/hold-v3
python -m motionclean.review adjudicate "$R/desk" "$R/reader-1.json" "$R/human-v1" --compare "$R/reader-2.json"
python -m motionclean.assess "$R" fusion "$R/review-paired" "$R/blind-reader.json" "$R/blind-results-v1"
```

补传感器、重映射和策略结果的输入约定见 [README](../README.md#可选实测与下游接口)。HOLD 的记录不可直接与 Kuopio 测力样本按帧号配对。
