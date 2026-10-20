"""Combine measured translation results and animated tracer maps on one canvas.

The output is a single 16:9 GIF that can be inserted as one PowerPoint slide.
The animation and CPU timing use distinct registered cases, clearly labeled
on the slide. Run after ``animate_fortran_jax_transport.py``.
"""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[2]
MEDIA = ROOT / "docs/presentation"
METRICS = ROOT / "docs/ppm-fresh-fortran-precision-20261017c-metrics.json"
SOURCE = MEDIA / "ppm-fortran-jax-transport-time.gif"
OUTPUT = MEDIA / "atom-translate-combined-result.gif"
POSTER = MEDIA / "atom-translate-combined-result.png"
FONT_ROOT = Path("/System/Library/Fonts/Supplemental")
SIZE = (1920, 1080)
NAVY = "#061d2c"
WHITE = "#eff8fc"
MUTED = "#abc5d2"
TEAL = "#72dfd6"
GOLD = "#ffc76e"


def font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont:
    name = "Arial Bold.ttf" if bold else "Arial.ttf"
    return ImageFont.truetype(FONT_ROOT / name, size=size)


def compose(source_frame: Image.Image, metrics: dict) -> Image.Image:
    canvas = Image.new("RGB", SIZE, NAVY)
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((0, 0, 640, 8), fill="#e06466")
    draw.rectangle((640, 0, 1280, 8), fill="#eff8fc")
    draw.rectangle((1280, 0, 1920, 8), fill="#4da6cc")
    draw.text((85, 39), "ATOM-TRANSLATE  /  GEOS PPM", font=font(28, bold=True), fill=TEAL)
    draw.text((85, 85), "What the agents made", font=font(67, bold=True), fill=WHITE)
    draw.text((85, 173), "GEOS xppm/yppm  ·  822 Fortran source lines → 340-line JAX file", font=font(31), fill=MUTED)
    draw.text(
        (85, 215),
        "Animated 96×64 synthetic tracer; validation and CPU timings use separate cases",
        font=font(26),
        fill=MUTED,
    )
    # Keep the original scientific maps, axes, legend and changing step/error.
    panel = source_frame.convert("RGB").crop((0, 245, 1920, 945))
    canvas.paste(panel, (0, 260))
    draw = ImageDraw.Draw(canvas)
    draw.line((85, 966, 1835, 966), fill="#557589", width=2)
    blocks = [
        (85, f"{metrics['heldout']['cases']:,} / {metrics['heldout']['cases']:,}", "held-out comparisons · separate suite", WHITE),
        (705, f"{metrics['minimum_primary_speedup']:.2f}× minimum", "revised JAX / Fortran · large CPU tiles", TEAL),
        (1390, f"{metrics['wall_seconds_including_inspection'] / 60:.1f} min", "recorded workflow incl. inspection", GOLD),
    ]
    for x, value, label, color in blocks:
        draw.text((x, 981), value, font=font(42, bold=True), fill=color)
        draw.text((x, 1035), label, font=font(21), fill=MUTED)
    return canvas


def main() -> None:
    metrics = json.loads(METRICS.read_text())
    assert metrics["heldout"]["failed_cases"] == 0
    frames = []
    durations = []
    with Image.open(SOURCE) as gif:
        for index in range(gif.n_frames):
            gif.seek(index)
            frames.append(compose(gif.copy(), metrics))
            durations.append(gif.info.get("duration", 220))
    frames[12].save(POSTER)
    palette = frames[-1].quantize(colors=256, method=Image.Quantize.MEDIANCUT)
    indexed = [frame.quantize(palette=palette, dither=Image.Dither.NONE) for frame in frames]
    indexed[0].save(
        OUTPUT,
        save_all=True,
        append_images=indexed[1:],
        duration=durations,
        loop=0,
        optimize=True,
        disposal=2,
    )
    print(f"{OUTPUT} ({len(indexed)} frames, {sum(durations) / 1000:.2f} s)")


if __name__ == "__main__":
    main()
