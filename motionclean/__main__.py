"""MotionClean research commands. A run is write-once, with one or more named scans."""

import argparse
from pathlib import Path

from .inventory import inventory
from .pipeline import A_MODES, scan, verify_snapshot
from .quality_scan import Thresholds
from .scene_scan import B_ABLATIONS, B_VARIANTS, SceneConfig


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(required=True, dest="command")
    for key in ("inventory", "scan", "verify"):
        cmd = sub.add_parser(key)
        cmd.add_argument("run", type=Path)
        if key != "verify":
            cmd.add_argument("--root", type=Path, required=True)
            cmd.add_argument("--workers", type=int, choices=range(1, 13), default=1)
        if key == "inventory":
            cmd.add_argument("--source", choices=("hold", "synthetic"), required=True)
            cmd.add_argument("--seed", type=int, default=20261219)
            cmd.add_argument("--subset", nargs="+")
        else:
            cmd.add_argument("--tag", required=True)
        if key == "scan":
            cmd.add_argument("--previous")
            cmd.add_argument("--mode", choices=A_MODES, default="A1")
            cmd.add_argument(
                "--variant",
                choices=[v for v in B_VARIANTS + B_ABLATIONS if not v.startswith("HOI_")],
                default="G+D+V",
            )
            cmd.add_argument(
                "--verify-empty", action="store_true", help="solve every eligible no-contact frame"
            )
            cmd.add_argument(
                "--guard-empty",
                action="store_true",
                help="also retain original sparse conflicts during no-contact replay",
            )
            cmd.add_argument("--dynamics-hz", type=float, default=SceneConfig.dynamics_hz)
            cmd.add_argument("--terrain-mode", choices=["global", "local"], default="local")
            cmd.add_argument("--mu", type=float, default=0.6)
            cmd.add_argument("--smooth", type=float, default=0.075)
            cmd.add_argument("--contact-tol", type=float, default=0.045)
            cmd.add_argument(
                "--min-sole-up",
                type=float,
                default=SceneConfig.min_sole_up,
                help="minimum sole/up cosine for level voting, -1 replays the original rule",
            )
            cmd.add_argument("--semantic", type=float, default=0.40)
            cmd.add_argument("--jump", type=float, default=0.10)
    a = p.parse_args()
    if a.command == "inventory":
        result = inventory(a.source, a.root, a.run, a.seed, a.workers, a.subset)
        return int(any(m["status"] != "ready" for m in result))
    if a.command == "scan":
        cfg = SceneConfig(
            friction=a.mu,
            terrain_mode=a.terrain_mode,
            verify_empty=a.verify_empty or a.guard_empty,
            guard_empty=a.guard_empty,
            dynamics_hz=a.dynamics_hz,
            smooth_s=a.smooth,
            tolerance=a.contact_tol,
            semantic=a.semantic,
            min_sole_up=a.min_sole_up,
        )
        summary = scan(
            a.root,
            a.run,
            a.tag,
            a.workers,
            a.mode,
            cfg,
            Thresholds(jump_m=a.jump),
            a.previous,
            a.variant,
        )
        return int(summary["status"].get("passed", 0) != summary["source_takes"])
    if a.command == "verify":
        verify_snapshot(a.run / "scans" / a.tag)
        print("verified", a.tag)


if __name__ == "__main__":
    raise SystemExit(main())
