# 复算质量、场景和跑步容差

[结果页](../evidence/lafan/run-tolerance/index.html) · [文档复现范围](document-comparison.md) · [容差与回放](run-tolerance.md) · [数值文件摘要](../evidence/lafan/run-tolerance/SHA256SUMS)

**只比较两套过滤规则时，到第二节即可。** 同一套源帧索引还可用于受力干预和重映射后的策略回放。后两项各自独立，策略日志不参与决定哪些源帧通过。

## 1. 直接查表与验证

从 MotionClean 根目录运行，使用仓库的 Python 环境。离线页面可直接打开，无需网站或数据库。下面的核对读取仓库内数值记录和冻结的上轮证据，不需要动作文件、机器人或 GPU。

```bash
export PATH="$PWD/.venv/bin:$PATH"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
D=evidence/lafan/run-tolerance
(cd "$D" && sha256sum -c SHA256SUMS)
python -m scripts.document_report
python -m scripts.build_tolerance_report --check
python -m pytest -q tests/test_document_cross.py tests/test_gait_tolerance.py
```

- `scripts.document_report` 从 `measures/doc-raw.jsonl.xz` 和 `doc-feet.jsonl.xz` 重算原片四格、分组、片长、足部与参考区间等 12 张表，标准输出为四格汇总。可用 `--out` 写到新目录。
- `scripts.build_tolerance_report --check` 从 39 份压缩数值记录重建 59 张表和离线页，核对每个文件的摘要及原始清单。它会检查源片和上轮证据的对应关系、计数、随机条件配对与窗口时钟。仓库不含原 BVH、策略参数、重映射轨迹或个人标注。
- `node scripts/check_tolerance_review.mjs` 用本机 Chrome 离线检查筛选、换帧、四格、阈值与策略切换，截图保存在 `.work/tolerance-browser`。默认调用 `google-chrome-stable`，可由环境变量 `CHROME` 指定其他可执行路径。

手工对照时，先看 [doc_cross.csv](../evidence/lafan/run-tolerance/doc_cross.csv) 与 [doc_lengths.csv](../evidence/lafan/run-tolerance/doc_lengths.csv)。在原片交叉表中，`both` 表示两边都保留。在人为损坏表中，`both` 表示两边都拦截。脚部的 [doc_windows.csv](../evidence/lafan/run-tolerance/doc_windows.csv) 保留 1,000 个重叠六帧窗，`whole_R2_long=1` 的 437 个窗按源坐标去重后为 1,808 帧。勿直接把窗口数乘六。

## 2. 只从归档重算源动作

62 使用 `/data1/wang_hu/dataset/lafan/lafan1.zip`，本地验证使用已有的同摘要副本。只读打开，均未解包入库。`L` 可指向任一经过核验的同一归档。原文依据为用户提供的《原始数据集清洗与重映射》，Rawclean 和 HOI v4 的可实现子集，原文 SHA-256 为 `c4dffa3de9b57a8e935ec853d8d109899c7399585535937e94ba4c232a7c2f73`。详细限制见[复现说明](document-comparison.md#一次比较只换一层)。

```bash
set -e
L=/data1/wang_hu/dataset/lafan/lafan1.zip
printf '%s  %s\n' ea918082b500a5d158e9d3aa39039df04cd42e25f5c02fe8f7e88e8e9365a977 "$L" | sha256sum -c -
mkdir -p .work
W=$(mktemp -d .work/tolerance-replay.XXXXXXXX)
python -m scripts.document_report --out "$W/archived"
python -m scripts.document_report --archive "$L" --workers 2 --out "$W/source"
diff -qr "$W/archived" "$W/source"
```

同一独立入口下，从 ZIP 和两份归档数值记录分别重算的 12 张表逐字节相同。完整报告目录里有 5 张同名表还追加了四条 Run 的实验行，比较时用上面的独立输出。以 `(take, source_frame)` 为键，从零起算，区间左闭右开。每帧 0.033333 秒，满一秒和两秒均按实际时钟判断。删除样本后接缝映射回原片号，不能把重编号后的相同整数误作原始帧。

以下命令生成两份回放。`.work/quality-examples/index.html` 包含十段原片与干预，`bridges.html` 按 [24 组复核清单](../evidence/lafan/run-tolerance/review_groups.csv) 查看 38 处跑步断口。可在后者地址末尾添加 `#1-3` 定位第一组第三处。每次在完整录制上估计接触与足高，最后截取查看区间。这两份页面嵌入选定姿态，**只留在本地**。检查脚本会截取宽屏和手机布局。

```bash
python -m scripts.document_examples "$L"
python -m scripts.document_examples "$L" --bridges
node scripts/check_document_examples.mjs
```

## 3. 重建独立干预

以下命令续用上节的 `L`、`W` 和工程环境。新目录用于隔离实验，不覆盖既有扫描。按原始姿态拟合，人工真值只在计分时使用。`originals` 在同一副本放多处干预。要排除远端变化，优先看 `single`、`isolated` 和 `repeat`。`context` 对同一接缝交叉改变近处与远处。`fresh` 更换位置，仍取自原 77 条录制。

```bash
python -m motionclean.document_cross "$L" --workers 2 > "$W/doc-raw2.jsonl"
python -m scripts.document_observe "$L" > "$W/doc-feet1.jsonl"
for k in originals aligned controls
do
    python -m scripts.document_stress "$k" --archive "$L" --workers 2 > "$W/doc-${k}1.jsonl"
done
python -m scripts.document_foot > "$W/doc-slide1.jsonl"
python -m scripts.document_hold > "$W/doc-hold1.jsonl"
python -m scripts.document_single "$L" --workers 2 > "$W/doc-single1.jsonl"
for k in edges context
do
    python -m scripts.document_single "$L" --exercise "$k" --workers 2 > "$W/doc-${k}1.jsonl"
done
python -m scripts.document_isolation "$L" --workers 2 > "$W/doc-isolated1.jsonl"
python -m scripts.document_isolation "$L" --repeat --workers 2 > "$W/doc-repeat1.jsonl"
python -m scripts.document_tempo "$L" > "$W/doc-tempo1.jsonl"
python -m scripts.document_thresholds "$L" --workers 2 > "$W/doc-thresholds1.jsonl"
python -m scripts.document_thresholds "$L" --workers 2 --fresh > "$W/doc-fresh1.jsonl"
python -m scripts.document_chain "$L" --workers 2 > "$W/doc-chain1.jsonl"
```

`doc-chain1` 有 32 条记录。每条记录含四套 A 输入的完整下游结果。比较不同 A 时重算地形与接触。对照同一扰动时，先与各自未改动的版本比较。末端是否进入长片、是否切断整个事件、是否在干预范围以外丢帧，分别统计。

## 4. 复算完整跑步候选

这一节在 62 的 MotionClean 下执行。使用[上轮已校验的四份输入](run-replay.md) `run-gait-bank-{raw,ik,batch,single}-r1` 与 `bridge-r1`。如果需要从头重做缓存，沿用上轮输入顺序，使用另一个 `P`。上轮严格版区间取自 [cycle_all.csv](../evidence/lafan/run-gait-final/cycle_all.csv)。

```bash
P=runs/lafan
for k in raw ik batch single controls
do
    python -m motionclean.tolerance_study --archive "$L" --root "$P" --panel "$k" --workers 4 > "$W/tol2-${k}.jsonl"
done
python -m motionclean.tolerance_verify --archive "$L" --workers 4 > "$W/tol2-verify.jsonl"
python -m scripts.run_tolerance_damage --archive "$L" --workers 4 > "$W/tol2-inject.jsonl"
python -m scripts.run_tolerance_windows --archive "$L" --root "$P" --workers 4 > "$W/tracker-com.jsonl"
python -m scripts.run_tolerance_windows --archive "$L" --root "$P" --workers 4 --gaps > "$W/tol2-lp.jsonl"
python -m scripts.tolerance_inputs "$W" --plan groups > "$W/groups.json"
python -m scripts.run_tolerance_windows --archive "$L" --root "$P" --workers 4 --groups "$W/groups.json" > "$W/tol2-merged.jsonl"
```

`tracker-com` 是人体质心的独立核验，不加载策略。局部缺口检查有 3,483 条，合并后的整段检查有 632 条。区间和解上下界的定义见[局部判断与整段受力](run-tolerance.md#局部判断与整段受力分开)。[接回清单](../evidence/lafan/run-tolerance/joins.csv)与[区间表](../evidence/lafan/run-tolerance/fragments.csv)保留原坐标。`review_only` 不作训练样本授权。

## 5. 可选的 G1 后验回放

这一节只用于重做策略对照。源数据质量比较以及跑步候选计算都不依赖回放。使用 62 上已有的 GMR 和 Blink G1 环境，无需重新训练。权重是 `policy/ckpt_104000.pt`，同目录上一层的同名文件内容不同。核验采用[回放脚本](../scripts/run_tolerance_tracker.py)内固定的源片、权重与评测脚本 SHA-256，并在首次计算时比对 `run1_subject2` 的历史参考。源帧为 30 Hz，参考为 50 Hz。按相邻区间共享端点，完整四秒窗口为 121 个源姿态，重采样为 201 个参考姿态。

以下命令在 Bash 中执行。`CUDA_VISIBLE_DEVICES` 需指向一张空闲的物理卡。下方仅对回放进程临时配置依赖。`--solver extended` 使用 40 次迭代和 80 次线搜索。每个分支跑一次名义回放，再用表中指定的次数做随机化。日志的 `xi` 用于核对同一窗口组的随机条件。

```bash
G=/data1/wang_hu/mimic/retarget_paper_benchmark_20261118
B=/data1/wang_hu/blinkmimic2
C="$B/logs/run_104k/policy/ckpt_104000.pt"
H="$G/gmr_full_context"
: "${CUDA_VISIBLE_DEVICES:?select one idle device}"
run_policy_panel() {
    local name=$1 panel=$2 sec=$3 trials=$4 seed=$5 plan=$6
    shift 6
    local selection=()
    if [ "$plan" != - ]
    then
        local selection_json
        selection_json=$(python -m scripts.tolerance_inputs "$W" --plan "$plan")
        selection=(--selection "$selection_json")
    fi
    PYTHONPATH="$PWD:$G:$G/GMR-headless:$B/src" PYTHONDONTWRITEBYTECODE=1 MUJOCO_GL=egl \
        "$G/.venv-gmr/bin/python" -m scripts.run_tolerance_tracker \
        --archive "$L" --checkpoint "$C" --history "$H" \
        --solver extended --panel "$panel" --trials "$trials" \
        --seconds "$sec" --seed "$seed" --workers 4 \
        "${selection[@]}" "$@" > "$W/tracker-$name.log"
}
run_policy_panel extended clean    4   6 20261220 -
run_policy_panel eight    clean    8  10    73129 -
run_policy_panel long     clean   30  16 20261220 -
run_policy_panel human    human    4  10 20261220 -
run_policy_panel after    height   4  10 20261220 -
run_policy_panel init     init     2  10    99173 init
run_policy_panel accepted complete 4   8   721843 complete
run_policy_panel aligned  aligned  4  12    88617 aligned
run_policy_panel robot    robot    4  12    88617 complete
run_policy_panel onset    onset    4  96    77197 onset
run_policy_panel feet     aligned  4  12    88617 aligned --feet
run_policy_panel start    onset    4  96    77197 onset --feet
```

固定时长窗口使用 `--seconds`。`complete`、`aligned`、`robot` 和 `onset` 以区间清单确定实际长度。`--feet` 仅在 CPU 上检查机器人几何。`human` 在人体轨迹注入扰动，`height` 在重映射参考上注入，两者的结果不能互换。即使权重、种子和求解配置相同，重复回放仍可能有少量成败互换。用实际配对和共同完成的误差作比较。

## 6. 重建完整报告

取得以上各面板的日志后，在新的发布目录重建。旧版实验索引和本轮数值证据均不覆盖。

```bash
python -m scripts.tolerance_inputs "$W" --folder "$W/publish"
python -m scripts.build_tolerance_report --folder "$W/publish"
python -m scripts.build_tolerance_report --folder "$W/publish" --check
```

[打包脚本](../scripts/tolerance_inputs.py)核对每一份记录数。只保存源帧区间、判定掩码、几何与受力指标、策略误差和配置摘要。每个数值文件是一行一条 JSON，使用 XZ 压缩。十六个 `doc-` 文件来自文档交叉与质量干预，十个为跑步和质心核验，十三个 `g1-` 文件用于回放与几何归因。完整离线报告可复核已发生的结果。改变任一算法或姿态后，应基于对应原始输入重算。

## 7. 相同位移的排列、方向与误差位置

[各干预的含义与适用条件](run-noise.md)

第 7 节的数值结果留在本机工作区，代码仓库只提供复算程序。安装了对应数值归档时，使用第 1 节的虚拟环境即可核对。首次运行请先按下方步骤生成归档。浏览器检查额外需要 Node.js 与 Chromium。两个页面都可断网查看。

```bash
python -m scripts.build_tolerance_report --check
python -m scripts.build_noise_report --check
node scripts/check_noise_review.mjs
```

### 重新计算源动作与已知物理条件

沿用第 2 节的原始库路径 `$L`，从工程根目录运行。清洗过程不读取策略结果。下列各程序独立输出数值，重建时会核对源摘要、原有遮罩、成对的时钟、条件与条数。工作进程数可以调小。

```bash
mkdir -p .work
N=$(mktemp -d .work/noise-paired.XXXXXXXX)
python -m scripts.run_noise_source "$L" --workers 8 > "$N/source.jsonl"
python -m scripts.run_noise_source "$L" --cross --workers 8 > "$N/cross.jsonl"
python -m scripts.noise_contacts "$L" > "$N/contacts.jsonl"
python -m scripts.noise_contacts "$L" --additive > "$N/additive.jsonl"
python -m scripts.noise_controls --workers 8 > "$N/superposed.jsonl"
python -m scripts.noise_drift "$L" --workers 8 > "$N/drift.jsonl"
python -m scripts.noise_bridges "$L" --workers 16 > "$N/bridges.jsonl"
python -m scripts.noise_loads --workers 16 > "$N/loads.jsonl"
python -m scripts.noise_repair --workers 2 > "$N/repair.jsonl"
python -m scripts.noise_boundary "$L" "$N" > "$N/boundary.jsonl"
python -m scripts.noise_heldout --workers 16 > "$N/heldout.jsonl"
python -m scripts.noise_peaks "$L" --workers 16 > "$N/peaks.jsonl"
```

- `source` 按 4 条录制各算 28 种情况。`cross` 对慢、快、打乱的 3 毫米偏移交叉替换质量判定与姿态。两种干预位置在合并报告时与原始端点逐项核对。
- `contacts` 将原片 24 组接回及其 38 个断口分别求解，另重放新增的五个受力反例。`additive` 保留正常起落的受力贡献，两个实验分别保存。解的数值预算指每个坐标轴上的质心修正量。
- `superposed` 记录 146 个场景的六种观测。`drift` 另外检查同步升降、脚高差异和能产生相同观测的两种真实动作。
- `bridges` 对每个位置单独修改整条录制，分别放入四种测量偏移。重新生成第 2 节的 `--bridges` 私有回放可在未改动的姿态下方查看对应位置的四次结果及四种支撑时间假设。
- `loads` 先生成 48 组重力运动及对应的 384 个受力对照。水平转向或反转时同时调整双腿的三维姿态，验证脚踝、脚尖的三个坐标与配对重力轨迹一致，并回代验证质心差分。随后才对每份动作分别加四种测量偏移，保留原始测量作对照。总计 2,160 个副本，不涉及策略。
- `repair` 独立使用已知支撑时间，求出每份副本在位移误差加入前和加入后，逐轴质心的最小修正区间。窗口为真实离地段前后各加 0.10 秒，使用 16 面摩擦锥近似和每间隔六等分。真值和解不传回清洗模块。
- `boundary` 读取前面的 `source.jsonl` 和 `loads.jsonl`，逐帧查竖向差分冲突，只输出疑点掩码。`heldout` 用种子 410293 生成新的采样相位，重复 48 组、四种受力与正常对照，记录同一套提示。

- `peaks` 固定保守档所有既有决定，只让一项重复受力检查参与消融。比较去除、净空门槛放宽与两端均有明确支撑的条件复核。每个提议仍需局部与整段求解，保留原始切边。只以控制波形标记比较结果，不把真起落时间传入筛查。

### 仅查看人体源数据

到此可直接生成独立的三页对照。不需要策略、机器人、重映射环境或旧的配对日志。使用一个空的结果目录。两种报告共享源侧表。重新校验时也要提供 `--source-only`。

```bash
OUT="$N/source-review"
python -m scripts.build_noise_report --source-only --from-run "$N" --folder "$OUT"
python -m scripts.build_noise_report --source-only --folder "$OUT" --check
node scripts/check_noise_review.mjs "$OUT/index.html"
```

### 可选的同条件回放

沿用第 5 节的路径和设备设置。此项使用已冻结的权重。策略输入对照只读未扰动的状态历史。实际闭环回放则各自演化，用两份目标分别评分，并保存原样重复。不启动优化器。

```bash
: "${CUDA_VISIBLE_DEVICES:?select one idle device}"
PYTHONPATH="$PWD:$G:$G/GMR-headless:$B/src" PYTHONDONTWRITEBYTECODE=1 MUJOCO_GL=egl \
    "$G/.venv-gmr/bin/python" -u -m scripts.run_noise_policy \
    --archive "$L" --checkpoint "$C" --history "$H" \
    --workers 4 --trials 10 > "$N/paired.log"
```

若本地已有第 7 节的数值归档，只需重建源侧对照，可用同一实验里已归档的后验数值。只允许重放相同条件，不能在改动动作、取窗或目标后沿用旧回放。此命令在没有新日志时才使用。

```bash
python - "$N" <<'PY'
import json
import sys
from pathlib import Path
from scripts.build_noise_report import FOLDER
from scripts.tolerance_inputs import load

with (Path(sys.argv[1]) / "paired.log").open("x") as f:
    for name in ("meta", "track", "probe"):
        for row in load(FOLDER, name):
            print(name.upper(), json.dumps(row, separators=(",", ":")), file=f)
PY
```

### 加入策略后验后的汇总与自检

```bash
# 全部数值留在本地。原目录存在时请给新实验选择空目录。
OUT=evidence/lafan/run-noise
python -m scripts.build_noise_report --from-run "$N" --folder "$OUT"
python -m scripts.build_noise_report --folder "$OUT" --check
```

表格以两个分母记录结果。源运动按原片时钟保留或丢失的区间计，窗口内的两秒要求在窗口里重新切段。策略比较以同窗同一随机条件配对，分别给出共同完成的两组和全部输入共同完成的子集。数值复核只确认记录可重建。重新调用仿真时应重新计算配对差异。
