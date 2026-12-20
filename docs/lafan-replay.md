# LAFAN1 的结果位置与复算步骤

[完整周期与最终索引](run-series.md) · [复算与校验](run-replay.md) · [全量对比](lafan.md) · [完整缺口折中](heel-bridge.md) · [接触和力矩消融](wrench.md) · [离线结果页](../evidence/lafan/index.html) · [来源和许可](../SOURCES.md)

## 使用已完成的结果

本地仓库为 `/home/wang/Dataclean`。浏览器打开 `evidence/lafan/index.html` 可离线切换动作族、样本、足点、调度、约束和复核条件。本批扫描使用 62 上现有的原始压缩包。[后续质量对照](tolerance-replay.md)也在本地现有的同摘要压缩包上复算。服务器工程根为 `/data1/wang_hu/MotionClean`，不建第二个 Git 仓库，实际结果均在 `runs/lafan` 下。上游 ZIP 以只读方式逐成员处理，没有新增数据下载。

| 相对于 `runs/lafan` | 内容与实际生成版本 |
|---|---|
| `global-r1/` | `9417e85` 在 `v3-global-terrain` 上的逐帧基准。早于新版索引，只保存判定和源信息 |
| `local-r1/` | `80cff39` 第一版局部拟合，因踏台和往返坡反例未采用 |
| `local-r2/` | `d21fa4e` 冻结 R2，是当前清洗对照的入口 |
| `starts-strict-r1/`、`starts-return-r1/` | 独立适配器的 `starts.jsonl` 和 `summary.json`，与 R2 索引的 SHA-256 对应 |
| `probes-r1/`、`report-r1/` | `6d9fc16` 重建原始几何与接触，`dd7d0fa` 配对计分，[26 张汇总表](../evidence/lafan/results/) |
| `wrench-r1/`、`wrench-report-r1/` | `2f9af03` 重建 214 种判定，`4edd4bd` [分组和风险表](../evidence/lafan/wrench/) |
| `wrench-controls-r1/` | `31c4ece` [183 条合成轨迹、解析倒摆和 HOLD 跟点对照](../evidence/lafan/controls/) |
| `transfer-r1/` | `ff32fb5` [换脚冲量、完整原片离地干预](../evidence/lafan/transfer/) |
| `check-empty-r1/`、`guard-empty-r1/` | `b199d1c` 与 `d45f080` 两次全量附加扫描，分别为替换空接触检查与保留原冲突 |
| `empty-audit-r1/` | `05b9db9` [空接触交叉核对](../evidence/lafan/empty/) |
| `shallow-r2/` | `2864258` [浅台阶、缓坡和坐标漂移](../evidence/lafan/shallow/)。早期 `shallow-r1` 在对照策略不一致时停止，没有进入统计 |
| `queue-r1/` | `6a63796` [复核优先级与可恢复上限](../evidence/lafan/review/)，没有人工结论 |
| `bridge-r1/` | `7063c60` 整段接回，重算 A、B、三种触点和分半标定，在 `masks/`、`episodes/` 保存诊断 |
| `bridge-report-r1/` | `c158a8a` [逐条配对、连续时长、楼梯和起点](../evidence/lafan/bridge/) |
| `bridge-checks-r1/` | `51e881b` [高度消融、近邻标定与 609 个合成对照](../evidence/lafan/bridge-checks/) |
| `bridge-stress-r1/` | `55f00f5` [每个新增缺口独立离地干预，并复算原步行探针](../evidence/lafan/bridge-stress/) |

`local-r2/takes.jsonl` 保存每个成员的身份、时钟、帧数、源散列。`masks/<take>.npz` 是源帧对齐的证据和判定，`boundaries/<take>.json` 是 A 的坏帧、断边、复核和区间。`indexes/<take>.jsonl` 是按录制分开的可逆索引，合并版为 `views.jsonl`。使用 `view=quality_pool` 取得完整质量母集，`view=flat_candidate` 取得平地候选。`minimum` 和 `b_only` 是独立对照，`hoi_candidate`、`terrain_candidate` 和 `review` 可能有上下文重叠。不要把多种视图相加。

### 只读示例

在 62 的工程内按原始编号查 `walk3_subject1` 的首个平地片段，再核查 `obstacles6_subject1` 在双足异高区间是否入选。`translation_z_m` 和逆操作均在转换后的米制、Z 向上世界坐标系使用。所有数组下标都是该包从零开始的源帧号。

```bash
cd /data1/wang_hu/MotionClean
export PATH="$PWD/.venv/bin:$PATH" TMPDIR="$PWD/.work/tmp"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python - <<'PY'
from pathlib import Path
from motionclean.core import rows
from motionclean.inventory import load_arrays
base = Path("runs/lafan/local-r2")
x = next(r for r in rows(base / "indexes/walk3_subject1.jsonl") if r["view"] == "flat_candidate")
print(x["source_span"], x["translation_z_m"], x["inverse_z_m"], x["authority"])
d = load_arrays(base / "masks/obstacles6_subject1.npz")
for start, end in [(2033, 2079), (2711, 2722)]:
    print(start, end, int(d["a_pass"][start:end].sum()), int(d["fusion"][start:end].sum()))
PY
```

## 查验已有结果

本地 `.venv/bin/python scripts/check_lafan.py` 检查 66 张表、各自清单、定位区间散列、分组守恒和配对差分。`.venv/bin/python scripts/check_bridge.py` 另核 24 张折中方案对照表，复查整段接回、两秒覆盖、合成案例与逐次干预的分母。`.venv/bin/python scripts/bridge_budget.py --check` 根据相邻片段长度独立重建[复核预算表和选点表](../evidence/lafan/bridge-budget/)。`.venv/bin/python scripts/build_lafan.py --check` 核对离线页面与汇总表的一致性。可用本机已有的 Chrome 执行 `node scripts/check_lafan.mjs` 做交互和窄屏回归。原 HOLD 的 38 张表和盲审包由 [另一组检查](reproduction.md)管理。

在 62 工程根运行下列命令，沿用上面的环境。第一项复核已发布的 1,101 个文件，展开压缩的判定向量、重建三组清洗索引、逐行核对两份训练适配输出。第二项还会从原 ZIP 在内存重算四次扫描和全部脚跟、力矩判定，用精确数组比较检查时序、缺测位置、切点和每个样本。复算过程中保持部署版本不变。第三项查验 `bridge-r1` 与三组报告的校验和，从原包重读趾点，按原切边和换面关系逐帧重建各父方案、接回区间和训练起点计数。第四项将各组预算选择放回各自严格跟掩码的内存副本，重新逐段核对满两秒的时长和片段数量。四项均不写新数据集或覆盖旧结果。

```bash
L=/data1/wang_hu/dataset/lafan/lafan1.zip
python scripts/check_lafan.py --runs runs/lafan
python scripts/check_lafan.py --runs runs/lafan --archive "$L" --workers 2
python scripts/check_bridge.py --runs runs/lafan --archive "$L"
python scripts/bridge_budget.py --check --runs runs/lafan
```

[整段接回的独立复核](../evidence/lafan/bridge_check.json)在 62 使用 `56ddf74` 完成。另核验了 184 项文件、1,490,016 个父方案逐帧判定、1,636 处候选及 600 处接回。每条录制的四个主方案和限长版均复算了原始时长、片段边界及两种训练起点，共 385 组。九帧非零干预均未越过原断边，其中 32 处超出原折中连续片段。

复核预算脚本在 `74131a3` 上对 67 条有新增缺口的录制回放了 18 组独立选择和合计 2,185 个入选位置。同一位置会出现在不同的预算中。所有回放的新增帧、减少段数和满两秒覆盖增量均与[汇总](../evidence/lafan/bridge-budget/budgets.csv)一致，所有清单都保留未审状态。另以 40 组小样本逐一枚举所有组合，核对每档预算的最优解和随机期望。

[原包回放回执](../evidence/lafan/source_replay.json)记录了在 62 上用 `9914e27` 独立回放的结果。两个工作进程耗时 288.30 秒。77 条全部通过，逐值比对了 18,942 个扫描数组、231 份边界、123,335 行视图和 16,478 组掩码，共 106,287,808 个配置与源帧的判定。重复对照只验证实现和记录的一致性，不提供新的接触或场景真值。

固定输入的 SHA-256 为 `ea918082b500a5d158e9d3aa39039df04cd42e25f5c02fe8f7e88e8e9365a977`。[读取器](../motionclean/lafan.py)核对每份 BVH 的 `Hips OFFSET` 是否重复首帧平移，确认后仅在内存去掉重复项，完整保留位置通道。由 Y 向上、厘米转为 Z 向上、米制，`Spine2` 映射为 `Spine3`，`Toe` 及末端映射为 `ToeBase` 及末端。源文件名、原始帧序、名义时钟均保留。重复成员、帧数或约定不符会停止相应检查。

### 在新目录重算数值

下列命令在同一个工程中按依赖顺序运行。沿用上面的环境和 `L`，使用新的输出目录。`H`、`R` 只为 14 条箱台检查和 54 条步行跟点检查读取已冻结的非测试输入。不需要重做 HOLD、下载文件或调用训练器。各步骤使用专用新目录，已有结果不会覆盖。若只做 LAFAN1，可在 `lafan_probes`、`wrench_controls` 两处都省去成对的 `--hold-run` 和 `--hold-root`，不再产生相应的 HOLD 数字。

```bash
set -e
H=/data1/wang_hu/dataset/hold
R=runs/hold-v3
P=runs/lafan-reproduction
mkdir "$P"

python -m motionclean.lafan_scan "$L" "$P/global-r1" --terrain-mode global --workers 2
python -m motionclean.lafan_scan "$L" "$P/local-r2" --terrain-mode local --workers 2
python -m motionclean.training "$P/local-r2/views.jsonl" "$P/starts-strict-r1" --mode strict
python -m motionclean.training "$P/local-r2/views.jsonl" "$P/starts-return-r1" --mode return

python -m motionclean.lafan_probes "$L" "$P/probes-r1" --original "$P/global-r1" --candidate "$P/local-r2" --hold-run "$R" --hold-root "$H" --workers 2
python -m motionclean.lafan_report "$P/global-r1" "$P/local-r2" "$P/probes-r1" "$P/report-r1"

python -m motionclean.lafan_wrench "$L" "$P/local-r2" "$P/probes-r1" "$P/wrench-r1" --workers 2
python -m motionclean.wrench_report "$P/local-r2" "$P/probes-r1" "$P/wrench-r1" "$P/wrench-report-r1"
python -m motionclean.wrench_controls "$P/wrench-controls-r1" --candidate "$P/local-r2" --experiment "$P/wrench-r1" --hold-run "$R" --hold-root "$H" --workers 2
python -m motionclean.transfer_probe "$L" "$P/local-r2" "$P/wrench-r1" "$P/transfer-r1" --workers 2

python -m motionclean.lafan_scan "$L" "$P/check-empty-r1" --verify-empty --workers 2
python -m motionclean.lafan_scan "$L" "$P/guard-empty-r1" --guard-empty --workers 2
python -m motionclean.empty_audit "$L" "$P/local-r2" "$P/probes-r1" "$P/wrench-r1" "$P/transfer-r1" "$P/check-empty-r1" "$P/guard-empty-r1" "$P/empty-audit-r1" --workers 2
python -m motionclean.shallow_audit "$L" "$P/local-r2" "$P/shallow-r2" --workers 2
python -m motionclean.gap_review "$P/local-r2" "$P/probes-r1" "$P/wrench-r1" "$P/guard-empty-r1" "$P/queue-r1"
python -m motionclean.heel_bridge "$L" "$P" "$P/bridge-r1" --workers 2
python -m motionclean.bridge_report "$L" "$P" "$P/bridge-report-r1"
python -m motionclean.bridge_checks "$L" "$P" "$P/bridge-checks-r1" --workers 2
python -m motionclean.bridge_stress "$L" "$P" "$P/bridge-stress-r1" --workers 2
```

最后四项在新输出目录中重建同一配对关系。参数 `"$P"` 为包含 `local-r2`、`probes-r1`、`wrench-r1`、`guard-empty-r1` 等冻结结果的父目录。接回实验还要读 `empty-audit-r1/clearance.csv` 才能核对旧的 29 个干预点。四项均只写新的对照结果，不能用于替换训练清单。

对比数值表和每条原始录制的掩码。`scripts/check_lafan.py --runs` 用于校验已发布原件，其清单还绑定运行版本、耗时与上游目录指纹。新运行的回执不会有相同哈希。旧全局版没有发布新版清洗索引，今天重跑 `--terrain-mode global` 会在相同判定上额外写出完整区间。

在 62 实测的单次挂钟时间为全局扫描 50.31 秒、R2 扫描 52.08 秒、源帧与接触核查 50.32 秒、214 组消融 112.59 秒、合成与跟点对照 35.50 秒、冲量和干预 92.61 秒。两个空接触扫描分别为 50.40、51.08 秒，交叉核查 149.80 秒，浅地形测试 26.02 秒。数字来自各次 `summary.json` 或 `receipt.json`，不含排队和交互审阅。

## 使用和回退

- 通过 `source_span`、源散列和原始帧号取片。`review` 权限不等于机器人可执行或批准训练。平地、地形与交互可共享原片，不覆盖质量母集。
- 新扫描只想对比 B 的调度时，明确选择 `--verify-empty` 或 `--guard-empty`。前者能新增候选，后者在同一足点和力学假设下保留旧冲突。两者均不等同虚拟跟实验。切换版本时先核验父清单，然后让读取方选择对应目录，保留原运行目录。
- 旧版索引仍支持校验。精确审计 HOLD 历史窗口时才使用 `training.archival_views`。新判定一律先产生完整区间，再由 `motionclean.training` 为不同训练假设做诊断。不能把候选行数、起点数或重叠视图的简单总和当作训练时长。
- 本轮没有独立测力、机器人真机或策略结果。待复核表以原始编号保存。后续核实需要独立接触证据，不能把拟合出的跟点当作同一跟点的验证标签。
