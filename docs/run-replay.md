# 四条 Run 的完整步态实验怎么复算

[主结果](run-series.md) · [快跑断口](run-speed.md) · [地形与浮空](run-support.md) · [离线复核页](../evidence/lafan/gait-review.html) · [上游数据和版本](lafan-replay.md)

## 先查一个结果

在本地直接打开 `evidence/lafan/gait-review.html`。数据已嵌入，无需网络或启动服务。先选录制、时长口径和分支。点击断口可查原录制帧号、整周期与局部换脚证据、几何风险和相关原始表。切换到复核预算后，点击一行可定位整组接回里的某个断口。改变预算会重新选取组合。页面下载的是当前筛选视图，完整结果在下表。

| 文件 | 如何使用 |
|---|---|
| [summary](../evidence/lafan/run-gait-final/summary.csv) 和 [by_take](../evidence/lafan/run-gait-final/by_take.csv) | 按分支、速度条件、录制比较。`mixed` 为原始各速度，`sustained` 先按至少 2 m/s 分开再测时长 |
| [clips](../evidence/lafan/run-gait-final/clips.csv) 和 [cycle_all](../evidence/lafan/run-gait-final/cycle_all.csv) | 当前候选和严格接回的零基半开区间。取 `scope=mixed`、`long=1` 可得满两秒的原片并集。`shift_z_m` 是常量平移，`sha256` 标识源成员。不同口径间有重叠，禁止相加 |
| [joins](../evidence/lafan/run-gait-final/joins.csv) | 当前候选相对 CJH 的 449 处完整接回。整周期票数看能覆盖整个断口的周期，局部证据另列 |
| [symmetric](../evidence/lafan/run-gait-final/symmetric.csv) 和 [original_clips](../evidence/lafan/run-gait-final/original_clips.csv) | 全帧同等排除局部异议和承力缺口的代价，以及逐段撤回新增前后发生的损失 |
| [original_omissions](../evidence/lafan/run-gait-final/original_omissions.csv) | 限在旧有片段内，每次撤回一项或一组复核。与允许重接断口的 [costs](../evidence/lafan/run-gait-end/costs.csv) 分开 |
| [frontier](../evidence/lafan/run-gait-final/frontier.csv) 和 [targets](../evidence/lafan/run-gait-final/targets.csv) | 六种候选范围的复核预算上限，附具体位置与复核依据。所有预算都假设所选位置全部核验通过 |
| [obstacles](../evidence/lafan/run-gait-obstacles.json) | 从 17 条完整录制重放当前分支和严格接回。记录宽参照的全部交集，另列所有新增采样与新进入长片的参考交集 |
| [controls](../evidence/lafan/run-gait-control-summary.json) | 对真实重力和带受力扰动的指定合成目标，分别查保留、完整保留、进入满两秒片段和完整进入满两秒片段 |

所有区间只供复核。下例直接查当前候选，计数时不能拼接被断边、地形或证据分开的片段。

```bash
.venv/bin/python - <<'PY'
import csv
from collections import Counter
from pathlib import Path
folder = Path("evidence/lafan/run-gait-final")
for filename in ("clips.csv", "cycle_all.csv"):
    total = Counter()
    with (folder / filename).open() as handle:
        for r in csv.DictReader(handle):
            if r["scope"] == "mixed" and int(r["long"]):
                assert int(r["end"]) - int(r["start"]) == int(r["frames"])
                total[r["take"]] += int(r["frames"])
    print(filename, dict(total), sum(total.values()), round(sum(total.values()) * .033333, 2))
PY
```

## 校验本地交付

项目的 Python 及依赖按 [锁文件](../uv.lock)安装。下列校验在仓库根目录运行。数值计算统一设置单线程，进程级并行由具体命令控制。最后一条界面校验需要 Node 和本机 Chrome，可通过环境变量 `CHROME` 指定程序位置。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PATH="$PWD/.venv/bin:$PATH"
python -m pytest -q
python scripts/check_gait.py
python scripts/check_speed.py
python scripts/check_register.py
python scripts/check_moments.py
python scripts/check_gait_final.py
python scripts/check_foot_geometry.py
python scripts/check_gait_ambiguity.py
python scripts/build_gait_results.py --check
python scripts/build_gait_review.py --check
(cd evidence/lafan/run-gait-final && sha256sum -c SHA256SUMS)
node scripts/check_gait_review.mjs
```

[结果构建](../scripts/build_gait_results.py)读取逐条源帧记录、原始切边和消融标记。它先重建各臂，再生成长片、断口和复核优先级。需要重建派生文件时先运行 `python scripts/build_gait_results.py`，再运行 `python scripts/build_gait_review.py`。`--check` 只比对，不改写。独立核对用[另一套断口组合枚举](../scripts/check_gait_final.py)验证所有 421 个预算最优值，用[几何对照](../scripts/check_foot_geometry.py)检查相同脚姿的不同接触解释。默认本地校验不需要原始 BVH。

## 在 62 上从原始录制重放

已验证工作目录为 `/data1/wang_hu/MotionClean`。使用原有归档 `/data1/wang_hu/dataset/lafan/lafan1.zip`，SHA-256 为 `ea918082b500a5d158e9d3aa39039df04cd42e25f5c02fe8f7e88e8e9365a977`。数据由 62 读取，本地只使用数字报告。按 4 条 Run 开发，另用 17 条 obstacles 作地形风险复核。没有把全库当作本轮新实验的分母。

```bash
cd /data1/wang_hu/MotionClean
export PATH="$PWD/.venv/bin:$PATH"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
L=/data1/wang_hu/dataset/lafan/lafan1.zip
P=runs/lafan
nice -n 15 python -B scripts/check_gait.py --runs "$P" --archive "$L"
nice -n 15 python -B scripts/check_speed.py --archive "$L"
nice -n 15 python -B scripts/check_register.py --runs "$P" --archive "$L"
nice -n 15 python -B scripts/check_moments.py
nice -n 15 python -B scripts/check_gait_final.py --runs "$P" --archive "$L"
nice -n 15 python -B scripts/check_gait_obstacles.py --runs "$P" --archive "$L" --workers 2
nice -n 15 python -B scripts/check_gait_ambiguity.py --symmetric --workers 4
```

`check_gait.py` 把落盘片段和逐臂差分还原为源帧决定，核对清洗母集、切边、平面、单调性和配对指标。`--runs` 与 `--archive` 可再代入原录制。跨版本重复检查同一帧只计为多次核验。`check_gait_ambiguity.py --symmetric` 独立重建 1,104 个合成输入，重新估计接触、周期和证据，运行时只向判据传动作。输出 JSON 可与 controls 逐值核对。在这份 JSON 中，`exposed` 和 `exposed_long` 分别是目标部分或全部保留的案例数和其中触及长片的案例数。`new_long` 则按相对同口径 CJH 新进入长片的目标帧统计，对应原 `end-ik/cases.csv` 的各分支 `_exposed` 列。分母不同，不能按列名直接对齐。

## 从中间证据重建一个分支

62 上的 `runs/lafan/run-gait-bank-{raw,ik,batch,single}-r1` 保存四种固定输入，按面板分为源录制、合成、同录制多处干预、单处干预。父目录、归档和每项输入的摘要在 [check_gait.py](../scripts/check_gait.py) 与 [gait_replay.py](../motionclean/gait_replay.py) 中校验。`raw` 为 4 条 Run 与 17 条 obstacles。`ik` 有 2,662 个控制。`batch` 在 140 份副本中包含 4,200 个位置，`single` 单独重放时保留 4,200 个位置的配对。它们可以交叉验证分段变化对远端的影响，不能加起来当作独立动作数。

已有输入时无需再建大缓存。在本地仓库目录运行下面的例子，62 在内存复算 `end-raw`，只输出数值结果。接收端写入新的临时目录，已发布的报告不覆盖。`score` 产生带顺序、输入摘要和完整性记录的流，`collect` 检查后汇总。不同代码版本生成的收据会包含各自版本号。

```bash
set -o pipefail
mkdir -p .work
out=$(mktemp -d .work/gait-check.XXXXXXXX)
ssh wang_hu@172.16.77.62 '
  cd /data1/wang_hu/MotionClean || exit 1
  export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
  nice -n 15 .venv/bin/python -B -m motionclean.gait_stream score \
    /data1/wang_hu/dataset/lafan/lafan1.zip runs/lafan --panel end-raw --workers 4
' | .venv/bin/python -m motionclean.gait_stream collect "$out/end"
diff -u evidence/lafan/run-gait-end/summary.csv "$out/end/summary.csv"
```

`--panel end-ik` 可复算合成地形、重力与附加力。`end-batch` 和 `end-single` 复算原录制干预。`end` 单独生成片头片尾反例。`--workers` 范围 1 到 6。要重建中断的长流，按任务编号核对已经完成的连续前缀，使用 `--start` 与 `--stop` 指定半开范围。各段使用同一份程序、来源及工作进程数，保留每段自身的收据头，按任务编号从零起无重叠拼给 `collect`。缺少任务或收据不一致时无法发布。

### 前期实验和缓存

[原始断点](run.md)、[分相核验](run-phase.md)和[联合起落判断](run-joint.md)依次给出 CJH 前的基准。完整周期的首轮入口为 `python -m motionclean.run_gait "$L" "$P" "$dest" --workers 4`，依赖 `run-joint-r1` 等已有原始结果。其余前期模块的三个位置参数也依次为归档、上游目录和新输出目录。复刻应使用独立目录，并按依赖沿用固定名称，避免重用已存在的输出。实际使用的版本如下。

| 版本 | 模块或面板 | 62 上相对 `runs/lafan/` 的位置 |
|---|---|---|
| `4ae8e59` | `run_gait`，八组开关、1,555 个周期与局部证据 | `run-gait-r1` |
| `4053e12`、`c1d8f7a`、`7e39b60` | `gait_study --panel raw/ik/batch/single`，分次运行 | `run-gait-{guard,ik,batch}-r1` 和 `run-gait-{guard,ik,batch,single}-r2` |
| `1b6ab2c` | `gait_sequence_study --panel raw/ik/batch` | `run-gait-series-{raw,ik,batch}-r1` |
| `7c0052c` | `gait_bank --panel raw/ik/batch/single`，缓存仅在 62 | `run-gait-bank-{raw,ik,batch,single}-r1` |
| `6c304c9`、`7dce8bd` | `gait_replay --panel raw/ik/batch`，后一次带 `--extended` | `run-gait-local-{raw,ik,batch}-r1` 和 `run-gait-bounds-{raw,ik,batch}-r1` |
| `edd8a8b`、`026c085` | `gait_boundary` 和 `--extended` | `run-gait-boundary-r1` 与 `run-gait-boundary-r2` |
| `75c981d`、`304ecf4` | `gait_shock` 与 `gait_crossfit` | `run-gait-shock-r1` 和 `run-gait-crossfit-r1` |
| `fcabd8f`、`026c085` | `gait_probes` 和 `--extended` | `run-gait-probes-r1` 与 `run-gait-probes-r2` |
| `b6b5b5f` | `gait_review`，固定复核基准 | `run-gait-review-r1` |

### 只传数值的后续实验

本地目录名以 `evidence/lafan/run-gait-` 开头。后续试验以各目录的 `receipt.json` 为准，其中 `panel` 是命令的实际取值，`environment.code` 是生成版本，`parent` 记录上游证据，`checksums.json` 用于校验表格。相同代码生成的多个面板可能在不同时间封存。无需把数值结果目录误当成动作文件。

| 来源版本 | 面板前缀或完整名称 | 审查对象 |
|---|---|---|
| `1c9f012`、`46bc4cf` | `single`、`target`、`air` | 单一干预、针对性反例、共同离地和受力 |
| `7ef5193`、`90b6099` | `level`、`contrast`、`edge` | 低台、跨面、支撑边界 |
| `2db7c0b`、`57d7a53`、`89fa3b4`、`7432e58` | `sole`、`rim`、`tilt`、`pivot` | 足底宽度、侧滚、脚跟固定和姿态变化 |
| `1df01e1`、`681b02b` | `speed`、`register` | 快跑分母、原始区间、断口与条件复核顺序 |
| `4e8ba71`、`a560a12`、`7c0dc4d`、`16d3da9` | `clearance`、`joint`、`model`、`rigid` | 足底净高、先验对照和刚性下界 |
| `cb9549b`、`053111a`、`afad398` | `stance`、`reach`、`change` | 短驻足、跨步参照和切换平面 |
| `732a5b6`、`ed65830`、`3c7ad5e` | `clock`、`moments-raw`、`sensitivity-raw` | 起落时序、平动可行性、固定先验与撤触点 |
| `d7f2b52`、`f9392f9`、`d3b9867` | `anchor`、`end`、`visibility` | 双侧支撑、原生片端和缺观测的代价 |
| `bfb7b5d`、`74f8219` | `grade-raw`、`grade` | 缓坡和坐标漂移。后一组保存在 `run-gait-grade2` 和 `run-gait-grade2-check` |
| `00a3eac` | `ballistic-raw` | 将无接触视为全程离地的必要条件 |

下面的命令按本地原始收据列出完整映射。`run-gait-final` 是跨面板的派生结果，单独通过 `SHA256SUMS` 与独立重算核验。`gait-review.html` 可直接由这些数字重新生成。

```bash
.venv/bin/python - <<'PY'
import json
from pathlib import Path
for p in sorted(Path("evidence/lafan").glob("run-gait*/receipt.json")):
    d = json.loads(p.read_text())
    print(p.parent.name, d["environment"]["code"][:12], d.get("panel", "run_gait"), d.get("cases", ""))
PY
```
