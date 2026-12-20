"""Post-hoc sensitivity of a frozen G1 controller. No updates or saved poses.

Vary either the input to the full recording retargeter or just the robot
reference. Recompute the goal tensor and the command when observation history
is held fixed. Score each rollout against both the injected command and the
original reference, leaving the benchmark's own stopping rule unchanged.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from scripts.noise_signals import REPLAY_CASES, WINDOW, experiment, waveform
from scripts.run_tolerance_tracker import (
    CHECKPOINT,
    EVALUATOR,
    HZ,
    SEED,
    SOURCE,
    digest,
    frames,
    install_measurement,
    lift,
    reproduce,
    resample,
    transform,
)

SCRIPTS = {
    "motion": "8f9652be7afaa7680be88f719937427fe75d0cb3056bdef03856e7fbaee1702a",
    "mdp": "62a0eb4bf76bb3a52315f47b86f44a4d7985fbd655023960bfba1964463f6793",
    "env": "0dc97ca1a0264969fbee16d5530b71c97b16d3c01f0ccbaa237c69203f776ff1",
    "networks": "2aff0d99fc9e3bab7869455922a646263c63386e8f929b3f5c806342dea84b3c",
}
FRAMES = 4 * HZ + 1
METRICS = (
    "relative_mm",
    "root_mm",
    "root_z_mm",
    "ankle_z_mm",
    "original_relative_mm",
    "original_root_z_mm",
    "original_ankle_z_mm",
)
PROBES = (
    "ref_root_z_rms_mm",
    "ref_joint_rms_mrad",
    "ref_ankle_z_rms_mm",
    "goal_dz_rms_mm",
    "goal_vel_rms_mm_s",
    "command_rms_mrad",
    "command_peak_mrad",
    "estimate_obs_max",
    "estimate_goal_max",
    "track_term_delta",
)


def solve(job):
    take, args = job
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    from blinkmimic2.robot import get_robot

    robot = get_robot("mjlab_g1")
    poses, height = frames(args.archive, take)
    clips = {}
    parity = []
    for key in args.keys:
        if key == "duplicate":
            continue
        where, z = experiment(take, len(poses), key)
        native = transform((lift(poses, z), height), robot.joint_names)
        if key == "clean" and take == "run1_subject2":
            parity = reproduce(native, args.history)
        for a in where[:3] if args.smoke else where:
            clips.setdefault(a, {})[key] = native[a : a + WINDOW].copy()
        print("GMR", take, key, flush=True)
    return [(take, a, x) for a, x in clips.items()], parity


def make_targets(rows, channel, key):
    """Only vertical translation is changed in the direct-reference arm."""
    tracks = []
    for i, (_, _, values) in enumerate(rows):
        base = values["clean"]
        if channel == "source":
            y = values[key]
        elif channel in ("direct", "baseline"):
            y = base.copy()
            y[:, 2] += 0.003 if key == "constant_3" else waveform(key, i)
        else:
            raise ValueError(channel)
        tracks.append(resample(y, 0, FRAMES))
    return np.stack(tracks)


def compare_to_original(test, robot, clean):
    """Record extra diagnostics. Use the original height and tilt checks verbatim."""
    import torch

    ankles = [j for j, n in enumerate(robot.tracked_bodies) if "ankle" in n]
    if len(ankles) != 2:
        raise ValueError("Expected two ankle links")

    class DualScore(test.BenchmarkMDP):
        def measure(self, state, frame):
            standard, why = super().measure(state, frame)
            p = state[0]
            body = self.kin.forward(*state)[0]
            droot = p - clean.root_p[frame]
            offset = body - clean.body_p[frame]
            relative = (offset - droot[:, None, :]).norm(dim=-1).mean(1)
            ankle = offset[:, ankles, 2].abs().mean(1)
            shared = torch.stack((relative, droot[:, 2].abs(), ankle), dim=-1) * 1000
            return torch.cat((standard[:, [1, 4, 5, 6]], shared), -1), why

    test.BenchmarkMDP = DualScore
    return ankles


def diagnostics(test, robot, kin, mdp, original, target, net, control, ankles):
    """Two interventions at identical sampled states and nominal histories.

    The sensor probe changes only estimated world Z and its velocity, never
    the physical state, command, reset or score. The goal probe fixes history
    to the original nominal rollout, changing only future target features.
    """
    import torch

    n = len(original.names)
    L = FRAMES - 1
    K = control["k"]
    hist = control["history"]
    dev = hist.device
    f = (original.clip_start[:, None] + torch.arange(L, device=dev)).flatten()
    state = original.ref_state(f)
    xi = torch.zeros(len(f), mdp.xi_dim, device=dev)
    action = torch.zeros_like(state[4])
    movement = [s.clone() for s in state]
    movement[0][:, 2] = target.root_p[f, 2]
    movement[2][:, 2] = target.root_v[f, 2]
    obs = mdp.obs(state, action, xi, f)
    dobs = mdp.obs(movement, action, xi, f) - obs
    goal = original.goal(f, K, state)
    dgoal = original.goal(f, K, movement) - goal
    if dobs.abs().max() != 0 or dgoal.abs().max() != 0:
        raise ArithmeticError("Root Z is visible to the observation or goal; inspect controller")
    other = target.goal(f, K, state)
    diff = (other - goal).reshape(n, L, K, -1)
    alpha = torch.tensor(robot.action_scale_list(), device=dev)
    if "nominal_control" not in control:
        control["nominal_control"] = net(hist, goal)
    commands = (net(hist, other) - control["nominal_control"]) * alpha
    matched = state[4]
    dq = target.q[f] - matched
    # Default tracking component at the SAME original reference state. This
    # does not affect the policy, simulator, labels or termination rules.
    reward = test.MDP(kin, target, mdp.default_q, mdp.xi_dim, robot.sensing)

    def score(model):
        return model.reward(state, f, action, action, terms=True)[1]["track"]

    if "ref_reward" not in control:
        control["ref_reward"] = score(mdp)
    dr = score(reward) - control["ref_reward"]

    def rms(x):
        return x.reshape(n, -1).square().mean(1).sqrt() * 1000

    def maximum(x):
        return x.reshape(n, -1).abs().amax(1)

    indicators = [
        rms(target.root_p[f, 2] - original.root_p[f, 2]),
        rms(torch.atan2(torch.sin(dq), torch.cos(dq))),
        rms(target.body_p[f][:, ankles, 2] - original.body_p[f][:, ankles, 2]),
        rms(diff[:, :, :, 2]),
        rms(diff[:, :, :, 9:12]),
        rms(commands),
        maximum(commands) * 1000,
        maximum(dobs),
        maximum(dgoal),
        dr.reshape(n, -1).mean(1),
    ]
    out = torch.stack(indicators, 1)
    if not torch.isfinite(out).all():
        raise ArithmeticError("Non-finite probe")
    return out.cpu().numpy().astype(float)


def emit(tag, **values):
    print(tag, json.dumps(values, separators=(",", ":"), allow_nan=False), flush=True)


def replay(args, rows, parity):
    import torch
    from blinkmimic2 import env, networks
    from blinkmimic2 import mdp as mdp_module
    from blinkmimic2 import motion as motion_module
    from smpl_retarget import paper_eval as test

    modules = {
        x.__name__.split(".")[-1]: digest(x.__file__) for x in (env, mdp_module, motion_module, networks)
    }
    if modules != SCRIPTS or digest(test.__file__) != EVALUATOR or digest(args.checkpoint) != CHECKPOINT:
        raise ValueError("Controller, input transform, or environment has changed")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("One available device expected")
    torch.backends.cuda.matmul.allow_tf32 = False
    robot = test.get_robot("mjlab_g1")
    setup = install_measurement(test, robot, "extended")
    device = test.DEVICE
    kin = test.Kinematics(robot, device)
    archive = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    cfg = archive["args"]
    if (cfg["robot"], cfg["goal_type"], cfg["goal_frames"], cfg["pi_ref_skip"]) != (
        "mjlab_g1",
        "g1",
        10,
        True,
    ):
        raise ValueError("Unexpected input or action configuration")
    names = [take + "_" + str(a) for take, a, _ in rows]

    def library(channel, key):
        frames = make_targets(rows, channel, key)
        arrays = [[torch.as_tensor(x[:, i:j]) for x in frames] for i, j in ((0, 3), (3, 7), (7, 36))]
        return motion_module.MotionLib.from_clips(names, *arrays, kin, device)

    ref = library("baseline", "clean")
    if ref.clip_len.tolist() != [FRAMES] * len(names):
        raise ValueError("Window length mismatch")
    q0 = torch.as_tensor(robot.default_joint_pos_list(), device=device, dtype=torch.float32)
    mdp = test.MDP(kin, ref, q0, test.XiLayout(robot, device).dim, robot.sensing)
    net = (
        test.Policy(
            mdp.obs_dim,
            ref.goal_dim(cfg["goal_frames"]),
            robot.num_joints,
            hist=cfg["hist"],
            enc_hidden=test.widths(cfg, "enc_hidden"),
            dec_hidden=test.widths(cfg, "dec_hidden"),
            **test.policy_kwargs(cfg, robot),
        )
        .to(device)
        .eval()
    )
    net.load_state_dict(archive["pi"], strict=True)
    test.networks.AMP_DTYPE = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(cfg.get("amp"))
    ankles = compare_to_original(test, robot, ref)
    emit(
        "META",
        modules=modules,
        evaluator=EVALUATOR,
        controller=CHECKPOINT,
        source=SOURCE,
        seed=SEED,
        starts=[[t, a] for t, a, _ in rows],
        probe_fields=PROBES,
        metrics=METRICS,
        setup=setup,
        amp=cfg.get("amp"),
        history=cfg["hist"],
        obs_dim=mdp.obs_dim,
        goal_dim=ref.goal_dim(cfg["goal_frames"]),
        n_joints=robot.num_joints,
        sensor_stateful=robot.sensing.stateful,
        parity=parity,
        versions=dict(torch=str(torch.__version__), numpy=np.__version__),
    )
    history = []

    def capture(obs, goal):
        history.append(obs.detach().clone())
        return net(obs, goal)

    control = {"k": cfg["goal_frames"]}
    variants = [
        ("baseline", "clean"),
        ("baseline", "duplicate"),
        ("direct", "constant_3"),
        *((ch, k) for k in args.keys[2:] for ch in ("source", "direct")),
    ]
    hashes = {}
    for channel, key in variants:
        target = ref if channel == "baseline" else library(channel, key)
        torch.testing.assert_close(target.clip_start, ref.clip_start, rtol=0, atol=0)
        for condition, trials in (("nominal", 1), ("dr", args.trials)):
            first = key == "clean" and condition == "nominal"
            with torch.inference_mode():
                result = test.benchmark(
                    capture if first else net, cfg, robot, kin, target, trials, condition, SEED
                )
                if first:
                    if len(history) != FRAMES - 1 or any(i >= 0 for i in result[2]):
                        raise ValueError("Need a complete nominal history for the input control")
                    control["history"] = torch.stack(history, 1).flatten(0, 1)
                    history.clear()
            errors, valid, failed, reasons, _, xi = result
            if hashes.setdefault(condition, xi) != xi:
                raise ValueError("Episode randomization changed between conditions")
            if valid != [j if j >= 0 else FRAMES for j in failed] or not np.isfinite(errors).all():
                raise ValueError("Invalid per-trial outputs")
            if channel == "baseline":
                np.testing.assert_allclose(errors[:, [0, 2, 3]], errors[:, [4, 5, 6]], atol=1e-4, rtol=0)
            emit(
                "TRACK",
                key=key,
                channel=channel,
                condition=condition,
                xi=xi,
                trials=trials,
                failed=failed,
                reasons=reasons,
                errors=np.round(errors.astype(float), 5).tolist(),
            )
            print("SCORE", channel, key, condition, sum(i < 0 for i in failed), flush=True)
            gc.collect()
            torch.cuda.empty_cache()
        with torch.inference_mode():
            probe = diagnostics(test, robot, kin, mdp, ref, target, net, control, ankles)
        emit("PROBE", key=key, channel=channel, values=probe.tolist())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "checkpoint", "history"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--trials", type=int, default=10)
    p.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if not os.environ.get("CUDA_VISIBLE_DEVICES", "").isdigit() or args.trials < 1:
        p.error("select one idle device and at least one trial")
    args.keys = REPLAY_CASES[:3] if args.smoke else REPLAY_CASES
    jobs = [(take, args) for take in SOURCE][: 1 if args.smoke else None]
    with get_context("fork").Pool(min(len(jobs), args.workers)) as pool:
        samples = pool.map(solve, jobs)
    replay(args, [row for items, _ in samples for row in items], samples[0][1])


if __name__ == "__main__":
    main()
