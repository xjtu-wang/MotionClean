"""Separate marker prediction and force-plate evidence, restricted to Kuopio 1.0.0."""

from __future__ import annotations

import argparse
import hashlib
import re
import shutil
import zipfile
from pathlib import Path

import numpy as np
from openpyxl import load_workbook
from scipy.spatial import ConvexHull

from .core import digest, lines, ranges, read, rows, summary, write
from .dynamics import G

FILES = {
    "readme.txt": "347ea503f7a19dd6b4f994b083cee6c3",
    "info_participants.xlsx": "013c2dc43224098bdd9ed94885146e50",
    "measurement_data_1_to_17.zip": "edab84684570169b3f0d239b2d9fa629",
}
LENGTH = {"mm": 0.001, "cm": 0.01, "m": 1.0}
PREDICTOR = {"max_speed_m_s": 0.32, "clearance_m": 0.045, "floor_quantile": 0.08}
CALIBRATION = {
    "min_force_N": 20.0,
    "static_weight_relative_error": 0.20,
    "swing_height_m": 0.12,
    "swing_unloaded_fraction": 0.85,
    "axis_cosine": 0.98,
}


def verify_files(root):
    for name, expected in FILES.items():
        path = root / name
        h = hashlib.md5(usedforsecurity=False)
        with path.open("rb") as f:
            for part in iter(lambda: f.read(1 << 20), b""):
                h.update(part)
        if h.hexdigest() != expected:
            raise ValueError("Zenodo checksum mismatch " + name)


def participants(path):
    book = load_workbook(path, read_only=True, data_only=True)
    it = iter(book.active.values)
    names = [str(h).strip().lower() for h in next(it)]
    values = {}
    for row in it:
        if row[names.index("id")] is None:
            continue
        key = int(row[names.index("id")])
        if not 1 <= key <= 17:
            continue
        mass = float(row[names.index("mass")])
        bad = row[names.index("invalid_trials")] or ""
        invalid = {
            x.strip().lower().removesuffix(".c3d") for x in re.split(r"[,;\s]+", str(bad)) if x.strip()
        }
        if key in values or not np.isfinite(mass) or mass <= 0:
            raise ValueError("invalid participant calibration")
        values[key] = (mass, invalid)
    book.close()
    return values


def unpack(root, dest):
    """Only unpack C3D files to generated IDs, never arbitrary archive paths."""
    verify_files(root)
    people = participants(root / "info_participants.xlsx")
    dest.mkdir(exist_ok=False, parents=True, mode=0o700)
    manifest = []
    rejected = []
    with zipfile.ZipFile(root / "measurement_data_1_to_17.zip") as z:
        for name in z.namelist():
            posix = Path(name.replace("\\", "/"))
            if posix.suffix.lower() != ".c3d" or posix.parent.name.lower() != "mocap":
                continue
            key = posix.parent.parent.name
            if not key.isdigit() or int(key) not in people:
                rejected.append(dict(reason="unknown_participant"))
                continue
            pid = int(key)
            mass, excluded = people[pid]
            trial = posix.stem.lower()
            uid = "K" + hashlib.sha256(name.encode()).hexdigest()[:14]
            if trial in excluded or any(trial.endswith("_" + bad) for bad in excluded):
                rejected.append(dict(id=uid, reason="Invalid_trials"))
                continue
            target = dest / (uid + ".c3d")
            with z.open(name) as src, target.open("xb") as out:
                shutil.copyfileobj(src, out)
            actor = hashlib.sha256(f"kuopio/10559504/{pid}".encode()).hexdigest()[:12]
            manifest.append(
                dict(
                    id=uid,
                    actor=actor,
                    sha256=digest(target),
                    mass_kg=mass,
                    member=name,
                    static=bool(re.search("static|stand", trial)),
                )
            )
    if not manifest:
        raise ValueError("no usable C3D files")
    lines(dest / "private.jsonl", manifest)
    lines(dest / "skips.jsonl", rejected)
    return manifest


def clocks(point_rate, analog_rate, first_point, first_analog, n, k):
    if not point_rate > 0 or not analog_rate > 0:
        raise ValueError("invalid sample rates")
    mult = analog_rate / point_rate
    if (
        not np.isclose(mult, round(mult))
        or round(mult) * n != k
        or first_analog != round(mult) * first_point
    ):
        raise ValueError("C3D point and analog time bases disagree")
    return (first_point + np.arange(n)) / point_rate, (first_analog + np.arange(k)) / analog_rate


def read_c3d(path):
    import ezc3d

    c = ezc3d.c3d(str(path), extract_forceplat_data=True)
    pts = c["data"]["points"][:3].transpose(2, 1, 0)
    residual = c["data"]["meta_points"]["residuals"][0].T
    params = c["parameters"]["POINT"]
    unit = params["UNITS"]["value"][0].strip().lower()
    if unit not in LENGTH:
        raise ValueError("unrecognised marker unit")
    pts = pts * LENGTH[unit]
    pts[residual < 0] = np.nan
    labels = [n.split(":")[-1].upper().strip() for n in params["LABELS"]["value"]]
    foot = []
    for side in ("L", "R"):
        indices = [labels.index(side + s) for s in ("HEE", "TOE") if side + s in labels]
        if len(indices) != 2:
            raise ValueError("missing heel or toe markers")
        foot.append(pts[:, indices])
    h = c["header"]
    t, ta = clocks(
        h["points"]["frame_rate"],
        h["analogs"]["frame_rate"],
        h["points"]["first_frame"],
        h["analogs"]["first_frame"],
        len(pts),
        c["data"]["analogs"].shape[-1],
    )
    markers = dict(
        time=t, feet=np.stack(foot, axis=1), source_frame=np.arange(len(t)) + h["points"]["first_frame"]
    )
    forces = []
    for plate in c["data"]["platform"]:
        pf = plate["unit_position"].strip().lower()
        if plate["unit_force"].strip().lower() != "n" or pf not in LENGTH:
            raise ValueError("unrecognised force plate units")
        forces.append(
            dict(
                corners=plate["corners"].T * LENGTH[pf],
                force=plate["force"].T,
                cop=plate["center_of_pressure"].T * LENGTH[pf],
            )
        )
    if not forces or any(len(plate["force"]) != len(ta) for plate in forces):
        raise ValueError("no aligned force measurements")
    evidence = dict(time=ta, **{key: np.stack([v[key] for v in forces]) for key in forces[0]})
    return markers, evidence


def predict_markers(time, feet):
    """No labels, mass, measured forces or plate geometry enter this prediction."""
    if (
        feet.shape != (len(time), 2, 2, 3)
        or not np.isfinite(time).all()
        or np.any(np.diff(time) <= 0)
        or len(time) < 3
    ):
        raise ValueError("invalid marker input")
    center = feet.mean(2)
    height = np.min(feet[:, :, :, 2], axis=2)
    velocity = np.linalg.norm(np.gradient(center, time, axis=0), axis=2)
    valid = np.isfinite(center).all(2) & np.isfinite(velocity)
    if not valid.any(0).all():
        raise ValueError("insufficient foot samples")
    floor = np.nanquantile(height, PREDICTOR["floor_quantile"], axis=0)
    contact = (
        (velocity < PREDICTOR["max_speed_m_s"]) & (height <= floor + PREDICTOR["clearance_m"]) & valid
    )
    return dict(
        time=time, center=center, endpoints=feet.copy(), height=height, valid=valid, contact=contact
    )


def calibrate(e, mass):
    if not np.isfinite(mass) or mass <= 0:
        raise ValueError("unknown body weight")
    c = e["corners"]
    normals = np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 1])
    length = np.linalg.norm(normals, axis=1)
    if (
        (length <= 1e-10).any()
        or not np.isfinite(c).all()
        or np.any(np.abs(normals[:, 2]) / length < CALIBRATION["axis_cosine"])
    ):
        raise ValueError("plate orientation unverified")
    total = np.sum(e["force"], axis=0)
    bw = mass * G
    vertical = np.median(total[:, 2])
    if (
        not np.isfinite(vertical)
        or abs(abs(vertical) / bw - 1) > CALIBRATION["static_weight_relative_error"]
    ):
        raise ValueError("static body weight outside tolerance")
    if (
        not np.isfinite(total).all()
        or np.median(np.linalg.norm(total[:, :2], axis=1)) > 0.12 * bw
        or np.std(total[:, 2]) > 0.10 * bw
    ):
        raise ValueError("no stable standing calibration")
    return dict(
        sign=float(np.sign(vertical)),
        body_weight_check=float(abs(vertical) / bw),
        ground_z=float(np.median(c[:, :, 2])),
        corners=c.tolist(),
        protocol=CALIBRATION,
    )


def _inside(points, corners):
    eq = ConvexHull(corners[:, :2]).equations
    return ((points[..., :2] @ eq[:, :2].T + eq[:, 2]) <= 1e-6).all(-1)


def _intersects(feet, corners):
    """Clip projected heel-to-toe segments against all platform half-spaces."""
    eq = ConvexHull(corners[:, :2]).equations
    d = feet[..., :2] @ eq[:, :2].T + eq[:, 2] - 1e-6
    a, b = d[..., 0, :], d[..., 1, :]
    step = b - a
    t = np.divide(-a, step, out=np.zeros_like(a), where=np.abs(step) > 1e-12)
    low = np.maximum(0, np.max(np.where(step < -1e-12, t, -np.inf), axis=-1))
    high = np.minimum(1, np.min(np.where(step > 1e-12, t, np.inf), axis=-1))
    return (low <= high) & ~((np.abs(step) <= 1e-12) & (a > 0)).any(-1)


def match_force(pred, e, cal):
    """Match at analog timestamps only for a covered foot, and evaluate CoP only under load."""
    ta = e["time"]
    t = pred["time"]
    if (
        not np.isfinite(ta).all()
        or not np.isfinite(t).all()
        or (np.diff(t) <= 0).any()
        or not np.allclose(cal["corners"], e["corners"], atol=0.003)
        or not np.isclose(ta[0], t[0])
        or np.any(np.diff(ta) <= 0)
        or ta[-1] >= t[-1] + np.median(np.diff(t)) * 1.01
        or ta[-1] < t[-1]
    ):
        raise ValueError("clock or force-platform geometry changed")
    ids = np.searchsorted(t, ta)
    ids = np.clip(ids, 1, len(t) - 1)
    ids -= ((ta - t[ids - 1]) <= (t[ids] - ta)).astype(int)
    output = []
    for k, corners in enumerate(e["corners"]):
        measured = e["force"][k] * cal["sign"]
        cop = e["cop"][k]
        loaded = measured[:, 2] >= CALIBRATION["min_force_N"]
        force_valid = np.isfinite(measured).all(1)
        visible = (
            pred["valid"][ids]
            & np.isfinite(pred["center"][ids]).all(2)
            & np.isfinite(pred["height"][ids])
        )
        within = _inside(pred["center"][ids], corners) & visible
        single = visible.all(1) & (within.sum(1) == 1)
        overlap = np.zeros(len(ta), bool)
        if "endpoints" in pred:
            points = pred["endpoints"][ids]
            low = pred["height"][ids] <= cal["ground_z"] + CALIBRATION["swing_height_m"]
            overlap = (_intersects(points, corners) & low & ~within).any(1)
            single &= ~overlap & np.isfinite(points).all((1, 2, 3))
        swing = single & (
            (pred["height"][ids] > cal["ground_z"] + CALIBRATION["swing_height_m"]) & within
        ).any(1)
        if (
            not (swing & force_valid).any()
            or (~loaded[swing & force_valid]).mean() < CALIBRATION["swing_unloaded_fraction"]
        ):
            output.append(
                dict(
                    plate=k,
                    status="insufficient_labels",
                    reason="no_verified_unloaded_swing",
                    analog_samples=len(ta),
                    covered_n=0,
                    cop_n=0,
                    unknown_n=len(ta),
                )
            )
            continue
        covered = single & force_valid
        use = covered & loaded & np.isfinite(cop).all(1) & _inside(cop, corners)
        guess = (pred["contact"][ids] & within).any(1)
        onset = []
        offset = []
        event_counts = {
            k: dict(reference=0, predicted=0, matched=0, missed=0, extra=0) for k in ("onset", "offset")
        }
        from scipy.optimize import linear_sum_assignment

        for a, b in ranges(covered):
            for to, out in ((1, onset), (-1, offset)):
                ref = np.flatnonzero(np.diff(loaded[a:b].astype(int)) == to) + a + 1
                est = np.flatnonzero(np.diff(guess[a:b].astype(int)) == to) + a + 1
                delta = ta[est][None, :] - ta[ref][:, None]
                cost = np.abs(delta)
                u, v = linear_sum_assignment(np.where(cost <= 0.1, cost, len(ref) + len(est) + 1))
                errors = delta[u, v][cost[u, v] <= 0.1]
                out.extend(errors.tolist())
                n = len(errors)
                row = event_counts["onset" if to == 1 else "offset"]
                for name, value in zip(row, [len(ref), len(est), n, len(ref) - n, len(est) - n]):
                    row[name] += value
        comparable = int(covered.sum())
        output.append(
            dict(
                plate=k,
                status="passed" if use.any() else "insufficient_labels",
                analog_samples=len(ta),
                covered_n=comparable,
                unknown_n=len(ta) - comparable,
                missing_marker_n=int((~visible.all(1)).sum()),
                multiple_feet_n=int((within.sum(1) > 1).sum()),
                coverage_geometry="center_with_opposite_segment_veto"
                if "endpoints" in pred
                else "center_only_proxy",
                opposite_segment_ambiguous_n=int(overlap.sum()),
                event_counts=event_counts,
                timing_match_limit_s=0.1,
                cop_n=int(use.sum()),
                contact_agreement=float((loaded[covered] == guess[covered]).mean())
                if comparable
                else None,
                measured_vertical_N=summary(measured[use, 2], ta[use]),
                measured_cop_x_m=summary(cop[use, 0], ta[use]),
                measured_cop_y_m=summary(cop[use, 1], ta[use]),
                onset_error_s=onset,
                offset_error_s=offset,
                predicted_grf_error=None,
                predicted_cop_error=None,
                angular_momentum_error=None,
            )
        )
    return output


def save_arrays(path, obj):
    with path.open("xb") as stream:
        np.savez_compressed(stream, **obj)


def separate(data, out):
    public = out / "motion"
    private = out / "sensors"
    public.mkdir(parents=True, exist_ok=False)
    private.mkdir(mode=0o700)
    write(private / "settings.json", CALIBRATION)
    records = []
    for r in rows(data / "private.jsonl"):
        try:
            path = data / (r["id"] + ".c3d")
            if digest(path) != r["sha256"]:
                raise ValueError("source changed")
            m, e = read_c3d(path)
            save_arrays(private / (r["id"] + ".npz"), e)
            if not r["static"]:
                save_arrays(public / (r["id"] + ".npz"), m)
            records.append(dict(r, status="ready"))
        except (KeyError, ValueError, RuntimeError, OSError) as exc:
            records.append(dict(r, status="failed", reason=str(exc)))
    lines(private / "manifest.jsonl", records)


def predict(motion, out):
    from .inventory import load_arrays

    out.mkdir(parents=True, exist_ok=False)
    write(out / "model.json", PREDICTOR)
    errors = []
    for p in sorted(motion.glob("K*.npz")):
        m = load_arrays(p)
        try:
            save_arrays(out / p.name, predict_markers(m["time"], m["feet"]))
        except ValueError as exc:
            errors.append(dict(id=p.stem, reason=str(exc)))
    lines(out / "failures.jsonl", errors)
    write(out / "frozen.json", {p.name: digest(p) for p in out.iterdir()})


def match(predicted, sensors, out):
    from .inventory import load_arrays

    for file, expected in read(predicted / "frozen.json").items():
        if digest(predicted / file) != expected:
            raise ValueError("changed predictions")
    if read(sensors / "settings.json") != CALIBRATION:
        raise ValueError("changed calibration protocol")
    results = []
    params = {}
    for r in sorted(rows(sensors / "manifest.jsonl"), key=lambda x: not x["static"]):
        file = r["id"] + ".npz"
        try:
            if r["status"] != "ready":
                raise ValueError(r.get("reason", "unreadable"))
            e = load_arrays(sensors / file)
            if r["static"]:
                params[r["actor"]] = calibrate(e, r["mass_kg"])
                continue
            if r["actor"] not in params:
                raise ValueError("standing calibration unavailable")
            if file not in read(predicted / "frozen.json"):
                raise ValueError("prediction missing from freeze")
            plates = match_force(load_arrays(predicted / file), e, params[r["actor"]])
            results.append(
                dict(
                    id=r["id"],
                    plates=plates,
                    status="passed"
                    if any(x["status"] == "passed" for x in plates)
                    else "insufficient_labels",
                )
            )
        except (ValueError, OSError, KeyError) as exc:
            results.append(dict(id=r["id"], status="insufficient_labels", reason=str(exc)))
    lines(out, results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["unpack", "separate", "predict", "match"])
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--sensors", type=Path)
    args = parser.parse_args()
    if args.stage == "match":
        if args.sensors is None:
            parser.error("match requires --sensors")
        match(args.source, args.sensors, args.out)
    else:
        {"unpack": unpack, "separate": separate, "predict": predict}[args.stage](args.source, args.out)
