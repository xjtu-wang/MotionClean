"""Frozen-policy benchmark, deliberately independent of every cleaning decision.

Run inside the existing GMR headless / Blink G1 benchmark environment on 62.
Only measurements and source indices are emitted. No motion is written to disk.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import zipfile
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

SOURCE = {
    "run1_subject2": "823dbe4f386a8c4a471999381a16cd0bc4d93a39907098442ccda886dcec9c95",
    "run1_subject5": "1eb77d39208ee93a15f5bf0235cc291c9680c93ffc524aa87007be67e9b4fcaa",
    "run2_subject1": "6a88975cfcc3b5cf24af703222389593a9a74ad752583ee999f79e52f0755dc8",
    "run2_subject4": "cecbb82267dae06e4aabfaa761f7126b8bf384b38c159d92f9677b9c687100e7",
}
CHECKPOINT = "e0779b21e58fe6cb76ea75113a55aa9b93b042c315c9276ff4d9273a55f3a27b"
EVALUATOR = "73830d721f4c0955ab4b9a08b0a3a0bc1702b9ccf4e905e0ab536512c6870795"
NATIVE = 30
HZ = 50
SEED = 20261220


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def frames(archive, take):
    from general_motion_retargeting.utils.lafan1 import load_bvh_file

    with zipfile.ZipFile(archive) as source:
        (member,) = [i for i in source.namelist() if Path(i).name == take + ".bvh"]
        blob = source.read(member)
    if hashlib.sha256(blob).hexdigest() != SOURCE[take]:
        raise ValueError("Source mismatch")
    with os.fdopen(os.memfd_create(take), "wb") as buf:
        buf.write(blob)
        buf.flush()
        return load_bvh_file(f"/proc/self/fd/{buf.fileno()}", format="lafan1")


def transform(data, joint_names, *, start="cold"):
    """One uninterrupted native-rate solver per recording, before window selection."""
    from general_motion_retargeting import GeneralMotionRetargeting

    sequence, height = data
    solver = GeneralMotionRetargeting(
        src_human="bvh_lafan1", tgt_robot="unitree_g1", actual_human_height=height, verbose=False
    )
    order = [int(solver.model.joint(x).qposadr[0]) for x in joint_names]
    if solver.model.nq != 36 or sorted(order) != list(range(7, 36)):
        raise ValueError("G1 joint order mismatch")
    if start not in {"cold", "repeat5", "position", "heading", "pelvis", "pelvis5"}:
        raise ValueError("unknown GMR initial condition")
    if start in {"position", "heading", "pelvis", "pelvis5"}:
        solver.update_targets(sequence[0])
        pos, rot = solver.scaled_human_data[solver.human_root_name]
        initial = solver.configuration.data.qpos.copy()
        if start != "heading":
            initial[:3] = pos
        if start != "position":
            initial[3:7] = rot
        solver.configuration.update(initial)
    if start in {"repeat5", "pelvis5"}:
        for _ in range(5):
            solver.retarget(sequence[0])
    native = np.stack([solver.retarget(body) for body in sequence])
    if not np.isfinite(native).all():
        raise ArithmeticError("Nonfinite retargeting")
    return native[:, [*range(7), *order]]


def resample(native, tick, frames):
    """Native 30 Hz to the evaluation clock. Keep height and orient each start along X."""
    val = np.asarray(native, float)
    q = (np.arange(frames) + tick) / HZ
    x = np.arange(len(val)) / NATIVE
    if q[0] < 0 or q[-1] > x[-1]:
        raise ValueError("Missing context at the edge")
    rot = Slerp(x, Rotation.from_quat(val[:, 3:7], scalar_first=True))(q)
    out = np.stack([np.interp(q, x, v) for v in val.T], axis=1)
    direction = rot[0].as_matrix()[:2, 0]
    yaw = Rotation.from_euler("z", -np.arctan2(direction[1], direction[0]))
    out[:, :2] = yaw.apply(out[:, :3] - out[0, :3])[:, :2]
    out[:, 3:7] = (yaw * rot).as_quat(scalar_first=True)
    out[1:, 3:7] *= np.cumprod(np.where((out[1:, 3:7] * out[:-1, 3:7]).sum(1) < 0, -1, 1))[:, None]
    return out.astype(np.float32)


def windows(native, seconds=4):
    """Equal time grid chosen before applying any gate. Neighbours share one endpoint."""
    step = seconds * NATIVE
    for idx in range(0, len(native) - step, step):
        yield idx, resample(native, idx * HZ // NATIVE, seconds * HZ + 1)


def reproduce(native, history):
    """Recompute old run1_subject2 references up to the arbitrary planar start pose."""
    diffs = []
    for prefix in (history, history / "long"):
        info = json.loads((prefix / "gmr.json").read_text())["windows"]
        for key, row in info.items():
            if not key.startswith("run1_subject2_"):
                continue
            cached = prefix / "references" / key / "gmr.npz"
            if (
                row["source_sha256"] != SOURCE["run1_subject2"]
                or digest(cached) != row["reference_sha256"]
            ):
                raise ValueError("Old reference mismatch")
            prior = np.load(cached, allow_pickle=False)["ref"].astype(float)
            # The saved native floor index and last inclusive index constrain the 50 Hz tick.
            best = np.inf
            for tick in range(
                row["native_start"] * HZ // NATIVE, row["native_start"] * HZ // NATIVE + 3
            ):
                if tick * NATIVE // HZ != row["native_start"]:
                    continue
                ref = resample(native, tick, len(prior)).astype(float)
                old = Rotation.from_quat(prior[:, 3:7], scalar_first=True)
                new = Rotation.from_quat(ref[:, 3:7], scalar_first=True)
                delta = old[0] * new[0].inv()
                aligned = delta.apply(ref[:, :3] - ref[0, :3]) + prior[0, :3]
                err = max(
                    np.max(abs(ref[:, 7:] - prior[:, 7:])),
                    np.max(abs(ref[:, 2] - prior[:, 2])),
                    np.max(abs(aligned - prior[:, :3])),
                    np.max(((delta * new).inv() * old).magnitude()),
                )
                best = min(best, err)
            diffs.append(float(best))
    if len(diffs) != 4 or max(diffs) > 2e-5:
        raise ArithmeticError(f"GMR reference parity {diffs}")
    return diffs


OFFSETS_MM = (0, -3, 3, -10, 10, -20, 20)
OFFSET_LABELS = {"clean": 0, **{f"delta{mm}": mm for mm in OFFSETS_MM if mm}}


def variants(panel):
    if panel == "origin":
        return list(OFFSET_LABELS)
    if panel == "robot":
        return ["clean", "pelvis5", "quantile", "extreme"]
    if panel == "aligned":
        return ["clean", "pelvis5", "shifted"]
    if panel == "complete":
        return ["clean", "pelvis5"]
    if panel == "init":
        return ["clean", "cold", "repeat5", "position", "heading", "pelvis", "pelvis5"]
    if panel == "bridges":
        return ["clean", "duplicate", "cold"]
    if panel == "clean":
        return ["clean"]
    if panel in {"height", "human"}:
        return [
            "clean",
            "duplicate",
            *(f"{mode}_{mm}" for mode in ("tap", "pulse", "jitter", "shelf") for mm in (3, 10, 30)),
        ]
    raise ValueError(panel)


def offsets(n, hz, variant, seed):
    """Vertical reference perturbations before resampling, with same noise draw per scale."""
    if variant in OFFSET_LABELS:
        return np.full(n, OFFSET_LABELS[variant] * 0.001)
    if variant in (
        "clean",
        "duplicate",
        "cold",
        "repeat5",
        "position",
        "heading",
        "pelvis",
        "pelvis5",
        "shifted",
        "quantile",
        "extreme",
    ):
        return np.zeros(n)
    kind, mm = variant.split("_")
    x = np.arange(n) - n // 2
    if kind == "tap":
        u = (x == 0).astype(float)
    elif kind == "pulse":
        u = np.cos(np.clip(x / (0.125 * hz), -1, 1) * np.pi * 0.5) ** 2
    elif kind == "jitter":
        u = np.random.default_rng(seed).uniform(-1, 1, n) * (np.abs(x) < 1.5 * hz)
    elif kind == "shelf":
        # A 1.5 second systematic shift, with smooth entrance and exit, not a single bad pose.
        u = np.clip((hz - abs(x)) / (0.25 * hz), 0, 1)
        u = u * u * (3 - 2 * u)
    else:
        raise ValueError(kind)
    return float(mm) / 1000 * u


def install_measurement(test, robot, solver):
    """Keep all reference failure criteria and add vertical errors to the readout."""
    import torch

    ankles = [i for i, name in enumerate(robot.tracked_bodies) if "ankle" in name]
    if not ankles:
        raise ValueError(f"Foot link indices unavailable in {robot.tracked_bodies}")

    class HeightMDP(test.BenchmarkMDP):
        def measure(self, state, frame):
            metrics, reasons = super().measure(state, frame)
            predicted = self.kin.forward(*state)[0]
            observed = (predicted[..., 2] - self.motion.body_p[frame, :, 2]).abs()
            root_z = (state[0][:, 2] - self.motion.root_p[frame, 2]).abs()
            height = torch.stack((root_z, observed[:, ankles].mean(1)), dim=1)
            return torch.cat((metrics, height * 1000), dim=1), reasons

    test.BenchmarkMDP = HeightMDP
    test.METRICS = (*test.METRICS, "root_z_mm", "ankle_z_mm")
    if solver == "extended":
        original = test.make_sim

        def more_iterations(spec):
            sim = original(spec)
            sim.mujoco.iterations = 40
            sim.mujoco.ls_iterations = 80
            return sim

        test.make_sim = more_iterations
    x = test.make_sim(robot).mujoco
    return dict(
        iterations=x.iterations,
        linesearch=x.ls_iterations,
        feet=[robot.tracked_bodies[j] for j in ankles],
    )


def complete(test, policy, cfg, robot, kin, motion, trials, condition, seed):
    """Evaluate each trajectory to its own last frame, using the same termination API.

    A lane past its end cannot generate an additional target or contribute any
    metric. The simulator may remain allocated until the last lane finishes.
    """
    import torch

    torch.manual_seed(seed)
    device = test.DEVICE
    q0 = torch.as_tensor(robot.default_joint_pos_list(), device=device, dtype=torch.float32)
    mdp = test.BenchmarkMDP(kin, motion, q0, test.XiLayout(robot, device).dim, robot.sensing)
    mdp.anchor = list(robot.tracked_bodies).index("torso_link")
    starts = motion.clip_start.repeat_interleave(trials)
    lengths = motion.clip_len.repeat_interleave(trials)
    n = len(starts)
    env = test.TrackingSim(
        test.make_sim(robot), n, robot, motion, mdp, device, eval_mode=True, randomize=condition == "dr"
    )
    env.reset(torch.arange(n, device=device), starts)
    xi = hashlib.sha256(env.xi.cpu().numpy().tobytes()).hexdigest()
    cur = env.state()
    history = env.observe()[:, None].repeat(1, cfg["hist"], 1)
    totals, _ = mdp.measure(cur, starts)
    if not torch.isfinite(totals).all():
        raise ArithmeticError("nonfinite starting state")
    good = torch.ones(n, dtype=torch.int32, device=device)
    failed = -good.clone()
    reasons = torch.zeros_like(good)
    crossed = torch.zeros(n, dtype=torch.bool, device=device)
    last = int(lengths.max())
    for i in range(1, last):
        active = (failed < 0) & (i < lengths)
        # In eval mode step_core advances even terminated lanes before it
        # queries the next target. A finished lane must never read a neighbour.
        env.f.copy_(torch.where(active, env.f, starts + lengths - 2))
        crossed |= active & (env.f != starts + i - 1)
        crossed |= (env.f < starts) | (env.f + 1 >= starts + lengths)
        goals = motion.goal(env.f, cfg["goal_frames"], cur)
        action = policy(history, torch.where(active[:, None], goals, 0.0))
        broken = ~torch.isfinite(action).all(1)
        env.step(torch.where((active & ~broken)[:, None], action, 0.0))
        why = mdp.last_reasons | (8 * broken.int())
        stop = active & (why != 0)
        failed = torch.where(stop, i, failed)
        reasons = torch.where(stop, why, reasons)
        include = active & ~stop
        totals += torch.where(include[:, None], mdp.last_metrics, 0.0)
        good += include.int()
        if i + 1 < last:
            cur = env.state()
            x = torch.where(include[:, None], env.observe(), 0.0)
            history = torch.cat([history[:, 1:], x[:, None]], dim=1)
    if crossed.any() or (good != torch.where(failed < 0, lengths, failed)).any():
        raise ArithmeticError("invalid source clock or lane length")
    return (
        (totals / good[:, None]).cpu().numpy(),
        good.tolist(),
        failed.tolist(),
        reasons.tolist(),
        None,
        xi,
    )


def tracked_ranges(pairs, n):
    if (
        not pairs
        or not all(
            isinstance(q, list)
            and len(q) == 2
            and all(type(k) is int for k in q)
            and 0 <= q[0] < q[1] <= n
            and q[1] - q[0] >= 61
            for q in pairs
        )
        or sorted(set(map(tuple, pairs))) != list(map(tuple, pairs))
    ):
        raise ValueError("invalid source ranges")
    return list(map(tuple, pairs))


def evaluate(data, args, parity, *, setup=None, phase=None):
    import torch
    from blinkmimic2.motion import MotionLib
    from smpl_retarget import paper_eval as test

    if digest(test.__file__) != EVALUATOR or digest(args.checkpoint) != CHECKPOINT:
        raise ValueError("Unexpected controller or evaluator")
    torch.backends.cuda.matmul.allow_tf32 = False
    robot = test.get_robot("mjlab_g1")
    if setup is None:
        setup = install_measurement(test, robot, args.solver)
    print("MEASURE", setup, flush=True)
    kin = test.Kinematics(robot, test.DEVICE)
    archive = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    cfg = archive["args"]
    if (cfg["robot"], cfg["goal_type"], cfg["goal_frames"], cfg["pi_ref_skip"]) != (
        "mjlab_g1",
        "g1",
        10,
        True,
    ):
        raise ValueError("Unexpected checkpoint configuration")
    net = None
    names = [f"{take}_{a}_{a + len(x['clean'])}" for take, a, x in data]
    if len(set(names)) != len(data):
        raise ValueError("Duplicate windows")
    clean_points = None
    for variant in variants(args.panel):
        values = []
        moved = []
        raw_shift = []
        response = []
        for i, (_, _, refs) in enumerate(data):
            val = refs["clean"]
            n = len(val)
            z = offsets(n, NATIVE, variant, SEED + i)
            if variant in ("quantile", "extreme"):
                z = np.full(n, refs[variant + "_m"])
            if variant == "shifted":
                z = np.full(n, refs["shift_m"])
            if args.panel in ("human", "bridges", "init", "complete", "aligned", "robot"):
                perturbed = refs["clean" if variant == "duplicate" else variant]
            else:
                perturbed = val.copy()
                perturbed[:, 2] += z
            target = resample(perturbed, 0, 1 + HZ * (n - 1) // NATIVE)
            raw_shift.append(float(abs(z).max()))
            delta = perturbed - val
            wrapped = np.abs(np.arctan2(np.sin(delta[:, 7:]), np.cos(delta[:, 7:])))
            moved.append(
                [
                    float(wrapped.mean() * 1000),
                    float(wrapped[0].mean() * 1000),
                    float(wrapped[-1].mean() * 1000),
                ]
            )
            response.append(
                [
                    float(abs(delta[:, 2]).max() * 1000),
                    float(abs(delta[:, 2]).mean() * 1000),
                    float(abs(delta[:, 7:]).mean() * 1000),
                    float(abs(delta[0, 2]) * 1000),
                ]
            )
            values.append(target)
        groups = [
            [torch.as_tensor(x[:, k], dtype=torch.float32) for x in values]
            for k in (slice(0, 3), slice(3, 7), slice(7, 36))
        ]
        motion = MotionLib.from_clips(names, *groups, kin, test.DEVICE)
        points = motion.body_p - motion.root_p[:, None, :]
        if variant == "clean":
            clean_points = points.detach().clone()
        delta_points = (points - clean_points).norm(dim=-1).mean(dim=1) * 1000
        lengths = [len(x) for x in values]
        if motion.clip_len.tolist() != lengths:
            raise ValueError("incorrect trajectory lengths")
        by_clip = np.split(delta_points.cpu().numpy(), np.cumsum(lengths[:-1]))
        fk = [[float(x.mean()), float(x[0]), float(x[-1])] for x in by_clip]
        if net is None:
            q0 = torch.as_tensor(robot.default_joint_pos_list(), device=test.DEVICE, dtype=torch.float32)
            mdp = test.MDP(kin, motion, q0, test.XiLayout(robot, test.DEVICE).dim, robot.sensing)
            net = (
                test.Policy(
                    mdp.obs_dim,
                    motion.goal_dim(cfg["goal_frames"]),
                    robot.num_joints,
                    hist=cfg["hist"],
                    enc_hidden=test.widths(cfg, "enc_hidden"),
                    dec_hidden=test.widths(cfg, "dec_hidden"),
                    **test.policy_kwargs(cfg, robot),
                )
                .to(test.DEVICE)
                .eval()
            )
            net.load_state_dict(archive["pi"], strict=True)
            test.networks.AMP_DTYPE = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(cfg.get("amp"))
        for condition in args.conditions:
            trials = 1 if condition == "nominal" else args.trials
            params = (net, cfg, robot, kin, motion, trials, condition, args.seed)
            if args.panel in ("complete", "aligned", "robot", "origin"):
                with torch.inference_mode():
                    result = complete(test, *params)
            else:
                result = test.benchmark(*params)
            errors, valid, failures, reasons, _, xi = result
            if not np.isfinite(errors).all():
                raise ArithmeticError("Nonfinite tracking metrics")
            rows = []
            for i in range(len(data)):
                ids = slice(i * trials, (i + 1) * trials)
                take, a, native = data[i]
                rows.append(
                    [
                        take,
                        a,
                        a + len(native["clean"]),
                        round(raw_shift[i] * 1000, 5),
                        failures[ids],
                        reasons[ids],
                        np.round(errors[ids].astype(float), 4).tolist(),
                    ]
                )
            summary = dict(
                condition=condition,
                method=variant if phase is None else f"{phase}_{variant}",
                seed=args.seed,
                trials=trials,
                frames=lengths
                if args.panel in ("complete", "aligned", "robot", "origin")
                else len(values[0]),
                xi=xi,
                metrics=test.METRICS,
                source=SOURCE,
                panel=args.panel if phase is None or args.panel == "origin" else "onset",
                solver=args.solver,
                setup=setup,
                response=response,
                geometry=[[*v, *map(float, f)] for v, f in zip(moved, fk, strict=True)],
                controller=CHECKPOINT,
                evaluator=EVALUATOR,
                versions=dict(torch=str(torch.__version__), numpy=np.__version__),
                targets=rows,
                parity=parity,
            )
            print("REPORT", json.dumps(summary, separators=(",", ":"), allow_nan=False), flush=True)
            print(
                "SCORE",
                condition,
                variant,
                len(data),
                trials,
                sum(f < 0 for f in failures),
                round(np.mean(errors[:, 1]), 3),
                flush=True,
            )
            gc.collect()
            torch.cuda.empty_cache()
    return setup


def select_windows(length, panel, smoke, seconds=4):
    size = seconds * NATIVE
    positions = list(range(0, length - size, size))
    if panel != "clean":
        positions = [positions[i] for i in np.rint(np.linspace(0, len(positions) - 1, 12)).astype(int)]
    if not positions or len(set(positions)) != len(positions):
        raise ValueError("Expected distinct windows")
    return positions[:3] if smoke else positions


def lift(sequence, signal):
    if len(sequence) != len(signal):
        raise ValueError("One vertical offset per frame required")
    return [
        {key: [np.asarray(pos) + [0.0, 0.0, dz], quat.copy()] for key, (pos, quat) in pose.items()}
        for pose, dz in zip(sequence, signal, strict=True)
    ]


def solve_take(job):
    index, take, args = job
    if args.workers > 1:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    from blinkmimic2.robot import get_robot

    joints = get_robot("mjlab_g1").joint_names
    poses, height = frames(args.archive, take)
    count = args.seconds * NATIVE + 1
    if args.panel in ("complete", "aligned", "robot", "origin"):
        pairs = args.selection[take]
        shifts = {}
        if args.panel == "aligned":
            for a, b, dz in pairs:
                if not np.isfinite(dz) or abs(dz) > 1.0:
                    raise ValueError("bad vertical translation")
                shifts[a, b] = dz
            pairs = [p[:2] for p in pairs]
        spans = tracked_ranges(pairs, len(poses))
        if args.smoke:
            spans = spans[:3]
        native = transform((lift(poses, np.zeros(len(poses))), height), joints)
        parity = reproduce(native, args.history) if take == "run1_subject2" else []
        samples = []
        if args.panel == "robot":
            measure, model = foot_geometry()
        for a, b in spans:
            own = transform((lift(poses[a:b], np.zeros(b - a)), height), joints, start="pelvis5")
            refs = {"clean": native[a:b].copy(), "pelvis5": own}
            if args.panel == "origin":
                refs = {"clean": own}
            if shifts:
                refs["shift_m"] = shifts[a, b]
                refs["shifted"] = transform(
                    (lift(poses[a:b], np.full(b - a, shifts[a, b])), height), joints, start="pelvis5"
                )
            if args.panel == "robot":
                reference = resample(own, 0, 1 + HZ * (b - a - 1) // NATIVE)
                low = measure(reference).min(axis=1)
                floor = dict(take=take, start=a, end=b, model=model)
                for label, amount in reference_offsets(low).items():
                    changed = own.copy()
                    changed[:, 2] += amount
                    refs[label] = changed
                    refs[label + "_m"] = amount
                    realized = resample(changed, 0, len(reference))[:, 2] - reference[:, 2]
                    np.testing.assert_allclose(realized, amount, atol=3.0e-7, rtol=0)
                    floor[label] = [
                        float(amount),
                        np.rint((low + realized) * 1.0e5).astype(int).tolist(),
                    ]
                # Keep the lines short enough for concurrent writers by
                # reporting the data from the parent process.
                refs["floor"] = floor
            samples.append((take, a, refs))
        print("CLIPS", take, len(samples), flush=True)
        return samples, parity
    if args.panel in ("bridges", "init"):
        positions = args.selection[take]
        if (
            not positions
            or positions != sorted(set(positions))
            or any(type(i) is not int or i < 0 or i + count > len(poses) for i in positions)
        ):
            raise ValueError("invalid or duplicated source interval")
        if args.smoke:
            positions = positions[:3]
    else:
        positions = select_windows(len(poses), args.panel, args.smoke, args.seconds)
    panel = variants(args.panel) if args.panel == "human" else ["clean"]
    results = [{} for _ in positions]
    parity = []
    for variant in panel:
        if variant == "duplicate":
            continue
        signal = np.zeros(len(poses))
        for i, a in enumerate(positions):
            signal[a : a + count] += offsets(count, NATIVE, variant, SEED + index * len(positions) + i)
        native = transform((lift(poses, signal), height), joints)
        if take == "run1_subject2" and variant == "clean":
            parity = reproduce(native, args.history)
        for j, a in enumerate(positions):
            results[j][variant] = native[a : a + count].copy()
        print("SOLVED", take, len(native), len(positions), variant, flush=True)
    if args.panel in ("bridges", "init"):
        for variant in variants(args.panel):
            if variant in {"clean", "duplicate"}:
                continue
            for j, a in enumerate(positions):
                # No motion outside these 61 poses. Initialization and
                # optional repeated targets use only the first pose.
                results[j][variant] = transform(
                    (lift(poses[a : a + count], np.zeros(count)), height), joints, start=variant
                )
            print("RESTART", take, variant, len(positions), flush=True)
    return [(take, a, x) for a, x in zip(positions, results, strict=True)], parity


def reference_offsets(low):
    """Constant per-clip translations for a diagnostic, never applied to source data.

    Bring the low tail towards the floor without forcing the single worst
    instant to anchor the whole clip. Cap either direction at two centimetres.
    """
    if np.ndim(low) != 1 or not len(low) or not np.isfinite(low).all():
        raise ValueError("finite foot signal required")
    p1, p5 = np.quantile(low, [0.01, 0.05])
    return dict(
        quantile=float(np.clip(max(-p5, -0.003 - p1), -0.020, 0.020)),
        extreme=float(np.clip(-0.003 - min(low), -0.020, 0.020)),
    )


def foot_geometry():
    """Analytic vertical extent of all 14 collision capsules in the G1 reference."""
    import mujoco
    from blinkmimic2.robot import get_robot

    robot = get_robot("mjlab_g1")
    model = mujoco.MjModel.from_xml_path(robot.mjcf_path)
    data = mujoco.MjData(model)
    ids = np.array(
        [model.geom(f"{s}_foot{i}_collision").id for s in ("left", "right") for i in range(1, 8)]
    )
    if not (model.geom_type[ids] == mujoco.mjtGeom.mjGEOM_CAPSULE).all():
        raise ValueError("unexpected collision geometry")
    indices = [int(model.joint(name).qposadr[0]) for name in robot.joint_names]
    if sorted(indices) != list(range(7, 36)):
        raise ValueError("unexpected joint order")
    half = model.geom_size[ids, 1]
    radius = model.geom_size[ids, 0]
    sites = model.geom_pos[ids]
    axial = Rotation.from_quat(model.geom_quat[ids], scalar_first=True).as_matrix()[:, :, 2]
    parents = model.geom_bodyid[ids]

    def measure(values):
        z = []
        for j, pose in enumerate(values):
            data.qpos[:7] = pose[:7]
            data.qpos[indices] = pose[7:]
            mujoco.mj_forward(model, data)
            d = data.geom_xpos[ids, 2] - half * np.abs(data.geom_xmat[ids, 8]) - radius
            if j == 0 or j == len(values) - 1:
                row = data.xmat[parents, 6:9]
                height = data.xpos[parents, 2] + (row * sites).sum(1)
                np.testing.assert_allclose(
                    height - half * np.abs((row * axial).sum(1)) - radius, d, rtol=0, atol=1.0e-9
                )
            z.append(d.reshape(2, 7).min(axis=1))
        return np.array(z)

    return measure, digest(robot.mjcf_path)


def report_feet(data):
    # Numeric foot-plane distances in hundredths of a millimetre.
    measure, model = foot_geometry()
    for take, a, refs in data:
        n = len(refs["clean"])
        result = dict(take=take, start=a, end=a + n, translation=refs["shift_m"], model=model)
        for k in ("clean", "pelvis5", "shifted"):
            ref = resample(refs[k], 0, 1 + HZ * (n - 1) // NATIVE)
            low = measure(ref)
            if not np.isfinite(low).all():
                raise ArithmeticError("invalid reference")
            result[k] = np.rint(low * 100000).astype(int).tolist()
        print("SOLE", json.dumps(result, separators=(",", ":"), allow_nan=False), flush=True)


def report_origins(data):
    """First reference differences only. These are measured before any policy reset."""
    measure, model = foot_geometry()
    for take, a, refs in data:
        n = len(refs["clean"])
        row = dict(take=take, start=a, end=a + n, model=model)
        for name in ("clean", "pelvis5"):
            p = resample(refs[name], 0, 1 + HZ * (n - 1) // NATIVE).astype(float)
            low = measure(p[:11]) * 1.0e3
            rot = Rotation.from_quat(p[:2, 3:7], scalar_first=True)
            dp = (p[1] - p[0]) * HZ
            row[name] = dict(
                floor_mm=low[0].tolist(),
                step_min_mm=float(low.min()),
                root_height_m=p[0, 2],
                speed_m_s=np.linalg.norm(dp[:2]),
                vertical_m_s=dp[2],
                rates_rad_s=np.linalg.norm(dp[7:]),
                angular_rad_s=np.linalg.norm((rot[1] * rot[0].inv()).as_rotvec()) * HZ,
            )
        print("RESET", json.dumps(row, separators=(",", ":"), allow_nan=False), flush=True)


def starts(selection, label):
    """Identical order and end time. Each position stays in a single retained clip."""
    jobs = {}
    for take, rows in selection.items():
        intervals = []
        for lo, a, b in rows:
            if not 0 <= lo <= a - 6 or b - a < 64:
                raise ValueError("inadequate lead-in or suffix")
            x = lo if label == "parent" else a + int(label)
            if x < lo or b - x < 61:
                raise ValueError("onset experiment exceeds its verified parent")
            intervals.append([x, b])
        jobs[take] = intervals
    return jobs


ONSET = ("-6", "-3", "-1", "0", "1", "3", "parent")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--history", type=Path, required=True)
    p.add_argument("--trials", type=int, default=6)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument(
        "--panel",
        choices=(
            "clean",
            "height",
            "human",
            "bridges",
            "init",
            "complete",
            "aligned",
            "robot",
            "onset",
            "origin",
        ),
        default="clean",
    )
    p.add_argument("--seconds", type=int, choices=(2, 4, 8, 30), default=4)
    p.add_argument(
        "--selection",
        type=json.loads,
        help="Ordered unique starts (bridges/init) or pairs [start,end) (complete).",
    )
    p.add_argument("--solver", choices=("standard", "extended"), default="standard")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--conditions", nargs="+", choices=("nominal", "dr"), default=["nominal", "dr"])
    p.add_argument("--feet", action="store_true", help="CPU collision geometry only (aligned)")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    onset = args.panel in ("onset", "origin")
    if onset:
        selection = args.selection
        if not selection or set(selection) - set(SOURCE) or args.smoke:
            p.error("specify verified [parent,start,end) triples for the onset study")
        phases = ONSET if args.panel == "onset" else ("-3", "-1", "0", "1", "3")
        if args.panel == "onset":
            args.panel = "complete"
        groups = [starts(selection, label) for label in phases]
        args.selection = {
            t: [list(pair) for pair in sorted({tuple(q) for v in groups for q in v[t]})]
            for t in selection
        }
    elif args.panel in ("complete", "aligned", "robot", "origin"):
        if not args.selection or set(args.selection) != set(SOURCE):
            p.error("provide inclusive-start exclusive-end native intervals per take")
    elif args.panel in ("bridges", "init"):
        if args.seconds != 2 or not args.selection or set(args.selection) != set(SOURCE):
            p.error("provide the two-second bridge selection for all four takes")
    elif args.seconds != 4 and args.panel != "clean":
        p.error("injection panels require the four-second schedule")
    if args.trials < 1:
        p.error("trials must be positive")
    if args.feet and args.panel == "origin":
        p.error("use onset for initial geometry")
    if args.feet and args.panel != "aligned" and not onset:
        p.error("use --feet with aligned windows or the onset study")
    if not args.feet and (
        not os.environ.get("CUDA_VISIBLE_DEVICES") or "," in os.environ["CUDA_VISIBLE_DEVICES"]
    ):
        raise ValueError("Select a single idle physical device")
    if not 1 <= args.workers <= 4:
        p.error("Use at most four CPU workers")
    jobs = [
        (i, take, args)
        for i, take in enumerate(SOURCE)
        if (not args.smoke or i == 0) and (not onset or take in args.selection)
    ]
    if args.workers > 1:
        from multiprocessing import get_context

        # Linux. All workers exit before the first CUDA operation.
        with get_context("fork").Pool(args.workers) as pool:
            samples = pool.map(solve_take, jobs)
    else:
        samples = list(map(solve_take, jobs))
    data = [item for rows, _ in samples for item in rows]
    parity = samples[0][1]
    if args.feet:
        return report_origins(data) if onset else report_feet(data)
    if args.panel == "robot":
        for _, _, refs in data:
            print(
                "FLOOR",
                json.dumps(refs.pop("floor"), separators=(",", ":"), allow_nan=False),
                flush=True,
            )
    if onset:
        ref = {(t, a, a + len(v["clean"])): v for t, a, v in data}
        settings = None
        for label, windows in zip(phases, groups, strict=True):
            chosen = [(t, a, ref[t, a, b]) for t in SOURCE if t in windows for a, b in windows[t]]
            settings = evaluate(chosen, args, parity, setup=settings, phase=label)
    else:
        evaluate(data, args, parity)


if __name__ == "__main__":
    main()
