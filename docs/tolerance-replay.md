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
