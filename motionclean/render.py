"""Deterministic world-fixed skeleton projection, source mappings and decoded-frame checks."""

from __future__ import annotations

import json
import re
import subprocess
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .core import digest, write

PAPER = "#F0EEE6"
MUTED = "#ADBCBD"
INK = "#182327"
GRID = "#2B383B"
LEFT = "#83D9AB"
RIGHT = "#F7AA72"
ROOT = "#E5B8EA"
W, H = 1200, 544


@lru_cache(maxsize=8)
def font(size, bold=False):
    # Pillow's bundled typeface is pinned by uv.lock. System fallback varies across hosts.
    return ImageFont.load_default(size=size + int(bold))


def renderer_environment():
    return dict(
        font=font(14).getname(),
        dimensions=[W, H],
        fps=30,
        codec="libx264",
        **{
            name: subprocess.check_output([name, "-version"], text=True).splitlines()[0]
            for name in ("ffmpeg", "ffprobe")
        },
    )


def projection(yaw, pitch):
    a, b = np.deg2rad([yaw, pitch])
    return np.array(
        [[np.cos(a), -np.sin(a) * np.sin(b)], [np.sin(a), np.cos(a) * np.sin(b)], [0.0, -np.cos(b)]]
    )


def video_indices(time, slow=False, fps=30):
    time = np.asarray(time)
    if len(time) < 2 or (np.diff(time) <= 0).any():
        raise ValueError("invalid review clock")
    dt = float(np.median(np.diff(time)))
    if not np.allclose(np.diff(time), dt, rtol=1e-4, atol=1e-9):
        raise ValueError("source time gap")
    if slow and dt * fps <= 1:
        return np.arange(len(time))
    samples = np.arange(0, time[-1] - time[0] + dt - 1e-9, 1 / fps)
    return np.searchsorted(time - time[0], samples + 1e-10, side="right").clip(1, len(time)) - 1


def probe(path):
    result = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-threads",
            "1",
            "-select_streams",
            "v:0",
            "-count_frames",
            "-show_entries",
            "stream=codec_name,width,height,nb_read_frames,r_frame_rate",
            "-of",
            "json",
            str(path),
        ]
    )
    stream = json.loads(result)["streams"][0]
    if (
        stream["codec_name"] != "h264"
        or stream["r_frame_rate"] != "30/1"
        or (stream["width"], stream["height"]) != (W, H)
    ):
        raise ValueError("unexpected encoding")
    return int(stream["nb_read_frames"])


def movie(path, images, n):
    if path.exists():
        raise FileExistsError(path)
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-nostdin",
        "-n",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{W}x{H}",
        "-framerate",
        "30",
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "1",
        "-preset",
        "veryfast",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(path),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        try:
            for image in images:
                if image.size != (W, H) or image.mode != "RGB":
                    raise ValueError("rendered frame format mismatch")
                proc.stdin.write(image.tobytes())
        finally:
            proc.stdin.close()
        if proc.wait():
            raise RuntimeError("encoding failed")
    if probe(path) != n:
        raise RuntimeError("decoded frame count does not match source mapping")


@dataclass
class Panel:
    matrix: np.ndarray
    middle: np.ndarray
    offset: np.ndarray


class Camera:
    """All three projections share the same pixels per metre and a constant field of view."""

    def __init__(self, tracks, labels, view_angles=((0.0, 0.0), (90.0, 0.0), (40.0, 18.0))):
        if len(tracks) != 3 or not all(np.isfinite(x).all() for x in tracks):
            raise ValueError("non-finite render inputs")
        self.panels = []
        limits = [216.0]
        for col, (track, angles) in enumerate(zip(tracks, view_angles)):
            M = projection(*angles)
            xy = track @ M
            mid = (xy.max((0, 1)) + xy.min((0, 1))) / 2
            span = np.maximum(np.ptp(xy, axis=(0, 1)), 0.001)
            limits.extend((352.0 / span[0], 352.0 / span[1]))
            self.panels.append(Panel(M, mid, np.array([200 + 400 * col, 270.0])))
        self.scale = min(limits)
        self.base = Image.new("RGB", (W, H), INK)
        d = ImageDraw.Draw(self.base)
        for col, (panel, label) in enumerate(zip(self.panels, labels)):
            left = 400 * col
            if col:
                d.line((left, 48, left, 471), fill="#46555A")
            d.text((left + 20, 58), label, font=font(14, True), fill=MUTED)
            gap = 0.25 * self.scale
            if gap >= 7:
                for axis, (lo, hi) in enumerate(((left + 12, left + 388), (85, 461))):
                    origin = panel.offset[axis] - panel.middle[axis] * self.scale
                    for pos in np.arange(lo + (origin - lo) % gap, hi, gap):
                        line = (pos, 85, pos, 461) if axis == 0 else (left + 12, pos, left + 388, pos)
                        d.line(line, fill=GRID)
        d.line((16, 46, W - 16, 46), fill="#46555A")
        d.line((16, 475, W - 16, 475), fill="#46555A")

    def xy(self, col, track):
        panel = self.panels[col]
        return (track @ panel.matrix - panel.middle) * self.scale + panel.offset


def _paint(draw, xy, names, parents, valid, root, width=5):
    coords = xy.tolist()
    for i in valid:
        parent = parents[i]
        if i == root or parent not in valid:
            continue
        color = (
            LEFT
            if names[i].lower().startswith("left")
            else RIGHT
            if names[i].lower().startswith("right")
            else PAPER
        )
        draw.line((*coords[parent], *coords[i]), fill=color, width=width)
    for i in valid:
        x, y = coords[i]
        r = width + 1 if i == root else (1 if "_tip" in names[i] else max(2, width - 1))
        draw.ellipse(
            (x - r, y - r, x + r, y + r),
            fill=ROOT if i == root else PAPER,
            outline=INK if r > 2 else None,
        )


class ReviewRenderer:
    def __init__(self, m, a, b, case_id):
        if (
            not re.fullmatch(r"[A-Z][0-9A-F]{5,12}", case_id)
            or not 0 <= a < b <= len(m.frames)
            or not m.valid[a:b].all()
            or np.any(np.diff(m.frames[a:b]) != 1)
        ):
            raise ValueError("invalid case, noncontiguous or damaged window")
        self.case_id = case_id
        self.m = m
        self.a = a
        self.b = b
        self.names = m.names
        self.parents = [x.parent for x in m.nodes]
        self.draw_ids = {
            j
            for j in m.human
            if "Estimated" not in self.names[j] and not self.names[j].endswith("_tip2")
        }
        xyz = m.xyz[a:b, sorted(self.draw_ids)]
        self.camera = Camera([xyz] * 3, ["01   X / Z", "02   Y / Z", "03   OBLIQUE"])
        self.mapped = [self.camera.xy(i, m.xyz[a:b]) for i in range(3)]

    def render(self, j, mode="FRAME", overlay=None):
        if not self.a <= j < self.b:
            raise IndexError("frame outside camera window")
        m = self.m
        image = self.camera.base.copy()
        draw = ImageDraw.Draw(image)
        draw.text((20, 12), self.case_id, fill=PAPER, font=font(20, True))
        draw.text(
            (160, 16), f"WORLD FIXED    /    {mode}    /    {1 / m.dt:.3f} Hz", fill=MUTED, font=font(14)
        )
        draw.text((W - 20, 16), "LEFT", font=font(14, True), fill=LEFT, anchor="ra")
        draw.text((W - 90, 16), "RIGHT", font=font(14, True), fill=RIGHT, anchor="ra")
        draw.text((W - 170, 16), "ROOT", font=font(14, True), fill=ROOT, anchor="ra")
        for col in range(3):
            xy = self.mapped[col][j - self.a]
            if overlay is not None:
                trail = self.mapped[col][: j - self.a + 1, m.root]
                if len(trail) > 1:
                    draw.line([tuple(p) for p in trail], fill="#947693", width=2)
            _paint(draw, xy, self.names, self.parents, self.draw_ids, m.root, 5)
            if overlay is not None:
                ground = overlay["grounded"][j]
                for x, y in self.camera.xy(col, overlay["sites"][j, ground]):
                    draw.ellipse((x - 7, y - 7, x + 7, y + 7), outline="#FFDC60", width=3)
                for i in m.props:
                    ids = [k for k in m.subtree(i) if m.names[k].endswith("_tip")]
                    if len(ids) == 8:
                        for u in range(8):
                            for v in range(u + 1, 8):
                                if (u ^ v) in (1, 2, 4):
                                    draw.line((*xy[ids[u]], *xy[ids[v]]), fill="#DCBD65", width=2)
        draw.text(
            (20, 484),
            f"FRAME   {int(m.frames[j]):07d}       /       {m.time[j]:.4f} s",
            fill=PAPER,
            font=font(19, True),
        )
        draw.text(
            (20, 516),
            "RAW FK   /   NO GROUND ASSUMED"
            if overlay is None
            else "HYPOTHESIS   /   CONTACTS AND PROP EXTENTS   /   ROOT PATH",
            fill=MUTED,
            font=font(13),
        )
        scale = self.camera.scale
        step = 0.5 if scale >= 80 else 1.0
        draw.line((W - 24 - step * scale, 503, W - 24, 503), fill=PAPER, width=2)
        for x in (W - 24 - step * scale, W - 24):
            draw.line((x, 498, x, 508), fill=PAPER, width=2)
        draw.text((W - 24, 514), f"{step:g} m", fill=MUTED, font=font(13), anchor="ra")
        progress = (j - self.a + 1) / (self.b - self.a)
        draw.line((510, 502, 880, 502), fill="#495859", width=3)
        draw.line((510, 502, 510 + 370 * progress, 502), fill=PAPER, width=3)
        return image

    def movie(self, folder, name, lo, hi, slow=False, overlay=None):
        path = folder / (name + ".mp4")
        ids = video_indices(self.m.time[lo:hi], slow) + lo
        if slow and not np.array_equal(np.unique(ids), np.arange(lo, hi)):
            raise ValueError("missing detail frame")
        mode = name.upper()
        movie(path, (self.render(j, mode, overlay) for j in ids), len(ids))
        frames = self.m.frames[ids].tolist()
        times = self.m.time[ids].tolist()
        meta = dict(
            case_id=self.case_id,
            start=int(self.m.frames[lo]),
            end=int(self.m.frames[hi - 1]) + 1,
            source_frames=frames,
            source_time_s=times,
            source_dt=self.m.dt,
            scale_px_m=self.camera.scale,
            video_fps=30,
            speed=min(1.0, 30 * self.m.dt) if slow else 1.0,
            sha256=digest(path),
            decoded_frames=len(ids),
            all_source_frames=len(np.unique(ids)) == hi - lo,
        )
        write(folder / (name + ".json"), meta)
        return meta


def render_case(m, case, folder):
    """First pass has no scanner input or object geometry, just original FK."""
    folder.mkdir(parents=True, exist_ok=False)
    a, j, b = np.searchsorted(m.frames, [case["start"], case["peak"], case["end"]])
    if j < 2 or j + 2 >= len(m.frames) or a > j - 2 or b <= j + 2:
        raise ValueError("insufficient neighbors for the five-frame detail")
    camera = ReviewRenderer(m, a, b, case["case_id"])
    context = camera.movie(folder, "overview", a, b)
    margin = max(2, round(0.65 / m.dt))
    lo, hi = max(a, j - margin), min(b, j + margin + 1)
    # The short window has its own fixed framing. A long sprint must not shrink every key image.
    close = ReviewRenderer(m, lo, hi, case["case_id"])
    detail = close.movie(folder, "detail", lo, hi, True)
    # Provide neutral long context for approach/recovery and drift without consulting an alarm.
    extended = []
    for r, s in m.pieces():
        if not (r <= a < b <= s):
            continue
        length = min(s - r, round(24 / m.dt))
        if (length - (b - a)) * m.dt >= 2.5:
            u = max(r, min(j - length // 2, s - length))
            u = min(a, max(u, b - length))
            long = ReviewRenderer(m, u, u + length, case["case_id"])
            extended = long.movie(folder, "extended", u, u + length)["source_frames"]
        break
    keys = []
    for idx, i in enumerate(range(j - 2, j + 3)):
        path = folder / f"frame-{idx}.png"
        close.render(i).save(path, compress_level=3)
        keys.append(dict(frame=int(m.frames[i]), file=path.name, sha256=digest(path)))
    return dict(
        case_id=case["case_id"],
        start=context["start"],
        end=context["end"],
        dt=m.dt,
        views=["X/Z", "Y/Z", "oblique"],
        keys=keys,
        overview_frames=context["source_frames"],
        detail_frames=detail["source_frames"],
        extended_frames=extended,
        scale_px_m=camera.camera.scale,
        detail_scale_px_m=close.camera.scale,
        render_status="passed",
    )


def diagnostic(m, f, case, folder):
    """After review lock only. The bottom panel distinguishes measured poses from inference."""
    folder.mkdir(parents=True, exist_ok=False)
    a, j, b = np.searchsorted(m.frames, [case["start"], case["peak"], case["end"]])
    camera = ReviewRenderer(m, a, b, case["case_id"])
    margin = max(2, round(0.55 / m.dt))
    lo, hi = max(a, j - margin), min(b, j + margin + 1)
    camera.movie(folder, "hypothesis", lo, hi, True, f)
    image = Image.new("RGB", (W, H + 295), INK)
    image.paste(camera.render(j, "HYPOTHESIS", f))
    draw = ImageDraw.Draw(image)
    feet = f["kinds"] == "foot"

    def trace(series, color, top, minimum, maximum):
        valid = np.isfinite(series)
        x = np.linspace(45, 825, len(series))
        y = top + 73 * (1 - np.clip((series - minimum) / (maximum - minimum), 0, 1))
        for u, v in ranges(valid):
            if v - u > 1:
                draw.line(list(zip(x[u:v], y[u:v])), fill=color, width=2)
            else:
                draw.ellipse((x[u] - 2, y[u] - 2, x[u] + 2, y[u] + 2), fill=color)

    from .core import ranges

    vals = f["sites"][a:b, feet, 2]
    low, high = np.min(vals), np.max(vals) + 0.005
    draw.text(
        (22, H + 6), f"SOLE Z   /   {low:.3f} to {high:.3f} m   /   WORLD", font=font(14), fill=MUTED
    )
    for s, color in [("Left", LEFT), ("Right", RIGHT)]:
        which = feet & (f["sides"] == s)
        if which.any():
            trace(f["sites"][a:b, which, 2].min(1), color, H + 35, low, high)
    dyn = f["dynamic"][a:b]
    upper = max(0.25, float(np.nanmax(dyn)) if np.isfinite(dyn).any() else 0.25)
    draw.text(
        (22, H + 133),
        f"FORCE RESIDUAL   /   0 to {upper:.3f} mg   /   NO INERTIA",
        font=font(14),
        fill=MUTED,
    )
    trace(dyn, "#FFE290", H + 164, 0.0, upper)
    pos = 45 + 780 * (j - a) / max(1, b - a - 1)
    for top in (H + 35, H + 164):
        draw.line((45, top + 75, 825, top + 75), fill=MUTED)
        draw.line((pos, top, pos, top + 75), fill=MUTED)
    draw.text((875, H + 6), "ROOT RELATIVE   /   OBLIQUE", font=font(14), fill=MUTED)
    R = projection(40, 18)
    rel = (m.xyz[j] - m.xyz[j, m.root]) @ R
    xy = rel * min(115.0, 110.0 / max(0.01, np.max(np.abs(rel[sorted(camera.draw_ids)])))) + [
        1010,
        H + 148,
    ]
    _paint(draw, xy, m.names, camera.parents, camera.draw_ids, m.root, 4)
    draw.text(
        (22, H + 262),
        "Unmarked samples have no evaluated force. Contact and box overlays are hypotheses.",
        font=font(13),
        fill=MUTED,
    )
    image.save(folder / "evidence.png")


def triplet(source, target, robot, path, tolerance=0.001):
    """Render real FK only when all three streams are supplied with matching source timestamps."""
    from .robot_eval import aligned

    i, j, ok = aligned(source, target, robot, tolerance)
    if not ok.all():
        raise ValueError("split and align the replay before rendering")
    tracks = [source["xyz"], target["xyz"][i], robot["xyz"][j]]
    panels = Camera(tracks, ["HUMAN", "TARGET", "ROBOT FK"], [(40.0, 18.0)] * 3)
    ids = video_indices(source["time"], True)

    def image(k):
        im = panels.base.copy()
        d = ImageDraw.Draw(im)
        for col, (x, track) in enumerate(zip(tracks, [source, target, robot])):
            xy = panels.xy(col, x[k])
            _paint(d, xy, track["names"], track["parents"], set(range(len(xy))), int(track["root"]), 4)
        d.text(
            (20, 492),
            f"FRAME {int(source['frame'][k])}   /   {source['time'][k]:.5f} s",
            font=font(18),
            fill=PAPER,
        )
        return im

    movie(path, (image(k) for k in ids), len(ids))
    write(
        path.with_suffix(".json"),
        dict(source_frames=source["frame"][ids], target_indices=i[ids], robot_indices=j[ids]),
    )
