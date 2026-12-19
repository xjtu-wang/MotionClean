"""Show only anonymous observations: fixed-world overview samples and all five peak neighbors."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def sheet(folder, offset, count, track="overview", cases=None):
    frames = [json.loads(r) for r in (folder / "index.jsonl").read_text().splitlines()]
    if cases:
        lookup = {r["case_id"]: r for r in frames}
        frames = [lookup[key] for key in cases]
    entries = frames[offset : offset + count]
    if not entries:
        raise IndexError("outside contact sheet")
    canvas = Image.new("RGB", (1900, len(entries) * 218), "#141c20")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=15)
    for row, r in enumerate(entries):
        uid = r["case_id"]
        y = row * 218
        d = folder / uid
        if r["render_status"] != "passed":
            draw.text((10, y + 10), uid + " render_error", fill="#f8eee1", font=font)
            continue
        selected = track if r.get(track + "_frames") else "overview"
        ids = r[selected + "_frames"]
        chosen = [round((len(ids) - 1) * x) for x in (0.14, 0.48, 0.84)]
        expr = "+".join(f"eq(n,{n})" for n in chosen)
        blob = subprocess.check_output(
            [
                "ffmpeg",
                "-v",
                "error",
                "-threads",
                "1",
                "-i",
                str(d / (selected + ".mp4")),
                "-vf",
                f"select='{expr}',crop=1200:420:0:50,scale=440:154,setpts=N/(30*TB)",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-threads",
                "1",
                "-",
            ]
        )
        size = 440 * 154 * 3
        if len(blob) != 3 * size:
            raise RuntimeError("missing overview sample")
        for col, c in enumerate(chosen):
            panel = Image.frombytes("RGB", (440, 154), blob[col * size : (col + 1) * size])
            x = col * 442
            canvas.paste(panel, (x, y + 26))
            draw.text((x + 8, y + 4), f"{uid}      #{ids[c]}      {selected}", fill="#dfebe7", font=font)
        for k, item in enumerate(r["keys"]):
            image = Image.open(d / item["file"]).convert("RGB")
            crop = image.crop((800, 80, 1200, 465)).resize((114, 110), Image.Resampling.LANCZOS)
            x = 1328 + 114 * k
            canvas.paste(crop, (x, y + 44))
            draw.text((x + 20, y + 16), f"#{item['frame']}", fill="#f8dfb0", font=font)
        draw.text(
            (1338, y + 165),
            f"OBLIQUE    /    {1 / r['dt']:.3f} Hz    /    [{r['start']}, {r['end']})",
            font=font,
            fill="#c0cbd0",
        )
        draw.line((4, y + 208, 1896, y + 208), fill="#637077")
    return canvas


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("offset", type=int)
    p.add_argument("--count", type=int, default=6)
    p.add_argument("--track", choices=("overview", "detail", "extended"), default="overview")
    p.add_argument("--cases", nargs="+")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    img = sheet(args.directory, args.offset, args.count, args.track, args.cases)
    if args.out:
        with args.out.open("xb") as f:
            img.save(f, format="PNG")
    else:
        img.save(sys.stdout.buffer, format="JPEG", quality=89)
