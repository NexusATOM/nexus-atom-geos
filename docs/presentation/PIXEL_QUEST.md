# GEOS translation quest: persistent pixel crew

The [interactive quest](../ppm-fresh-fortran-precision-20261017c-mission-quest.html)
is an original, top-down pixel-art replay of the recorded GEOS PPM-to-JAX
workflow. All ten roles stay visible throughout: six GEOS specialist agents,
the mission operator, the stateful orchestrator, the numerical test bench, and
the CPU timing gate. Each agent has **Agent** in its nameplate. The orchestrator
and test benches are consoles with explicit non-agent labels. Active agents
walk to an evidence exchange; inactive agents remain at their stations. For
handoffs involving tools, the evidence packet moves to or from the console.

The quest uses game-like chapters and checkpoints to make the sequence easy to
follow. The numerical and performance badges unlock only when the recorded
checks have occurred. The 1.526× minimum ratio applies to the registered
larger CPU cases of this standalone PPM exercise; it is not a full-GEOS or GPU
claim. Evidence Curator Agent's lesson remains staged for human review.
Walking, stations, and packets illustrate logical handoffs, not physical
meetings or wall-clock timing. The characters are original and use no game or
NASA insignia assets.

For PowerPoint, insert [the 16:9 H.264 MP4](mission-quest.mp4) with **Insert →
Video → This Device**. Use [the poster](mission-quest-poster.png) as a cover or
still slide. The HTML supports manual step selection in a browser. The video
is silent and captioned for a live explanation.

Follow the animation with [the editable result slide](atom-translate-result-slide-with-metrics.pptx)
([PNG preview](atom-translate-result-slide-with-metrics.png)). It shows the actual JAX
component, its 1,368/1,368 held-out pass, and the measured before/after CPU
ratios for four 512×128 cases. The bars are medians of four paired timing
blocks; the 1.526× callout is the minimum of all registered large-tile
case/block ratios. Smaller tiles were slower than Fortran, and the slide does
not claim a full-model or GPU speedup. Values come from
[`ppm-fresh-fortran-precision-20261017c-metrics.json`](../ppm-fresh-fortran-precision-20261017c-metrics.json).
The recorded workflow took 449.6 seconds (7 minutes 30 seconds) including
inspection and evaluation. The `xppm` and `yppm` subroutines span 822 physical
Fortran source lines (324–709 and 712–1147, respectively); the final JAX
candidate contains 340 physical lines including comments and blanks. These are
source and artifact sizes, not a line-for-line translation rate. The run was
an outcome-informed follow-up with a precision instruction learned from a
prior failed trial, not an independent first attempt.

For a visual view of the translated numerical output, use the [Fortran/JAX
tile comparison](ppm-fortran-jax-tile-comparison.png) (or its vector
[SVG](ppm-fortran-jax-tile-comparison.svg)). It shows the same registered
512×128 synthetic `xppm` tile computed by independently compiled Fortran and
the final JAX candidate, plus the absolute cell-by-cell difference on a
logarithmic color scale. The third panel masks exact matches in dark blue and
marks the maximum difference with a white ring. These are model-tile indices,
not geographic coordinates; the figure must not be described as an Earth map
or full-GEOS science validation. Its exact case, method, and numerical values
are saved in the [figure metadata](ppm-fortran-jax-tile-comparison.json).
Regenerate the figure from source with:

```sh
PYTHONPATH=src python examples/ppm/plot_fortran_jax_difference.py
```

The static comparison contains one numerical case; it has no time axis. For a
genuine time sequence of maps, use the [animated Fortran/JAX tracer
comparison](ppm-fortran-jax-transport-time.gif). This separate demonstration
starts both implementations from the same synthetic 96×64 tracer, then applies
24 periodic split transport steps. The Fortran path calls the compiled
`xppm`/`yppm` routines; the JAX path calls the translated routines. Each path
advances its own state, and the third map displays their absolute difference
at each step. The largest state difference over the sequence is
`3.5762786865234375e-7`. The [animation metadata](ppm-fortran-jax-transport-time.json)
records the per-step differences and mass drift. This is a periodic passive
tracer exercise with synthetic data, not a full GEOS integration or an Earth
map. The animation uses step numbers because no physical time interval is
specified. It can be inserted into one PowerPoint slide as a GIF. Regenerate
it with:

```sh
PYTHONPATH=src python examples/ppm/animate_fortran_jax_transport.py
```

For a single presentation slide, use the [combined PowerPoint slide](atom-translate-combined-result.pptx)
or its [animated GIF](atom-translate-combined-result.gif), with a
[still preview](atom-translate-combined-result.png). It keeps the animation,
held-out comparison count, recorded workflow duration, and minimum revised
JAX/Fortran CPU ratio on the same 16:9 canvas. The slide explicitly separates
the 96×64 synthetic transport animation from the independent validation suite
and 512×128 CPU timing cases. The PowerPoint file contains the original
25-frame GIF as embedded media, not a flattened poster; some preview viewers
may display only its first frame. Rebuild the combined media after regenerating
the tracer GIF with:

```sh
python examples/ppm/combine_result_slide.py
```

Regenerate the viewer from the verified handoff export:

```sh
python examples/ppm/mission_quest.py \
  --handoffs docs/ppm-fresh-fortran-precision-20261017c-handoffs.json \
  --html docs/ppm-fresh-fortran-precision-20261017c-mission-quest.html
```

Capture the slide media with Playwright Chromium and an H.264-enabled FFmpeg:

```sh
node examples/ppm/capture_mission_quest.cjs \
  docs/ppm-fresh-fortran-precision-20261017c-mission-quest.html \
  docs/presentation
ffmpeg -y -i docs/presentation/mission-quest.webm \
  -c:v libx264 -pix_fmt yuv420p -movflags +faststart \
  docs/presentation/mission-quest.mp4
```

Set `CHROME_PATH` if Playwright's bundled Chromium is unavailable. The capture
checks that all ten roles remain visible and that every step reaches a visible
evidence exchange. The WebM is an intermediate; commit the MP4 and PNG for
the presentation.

For a YouTube upload, render directly from the HTML at 2560×1440 instead of
re-encoding the small slide MP4. The separate exporter captures lossless PNG
frames at 24 fps and encodes one H.264 MP4; this avoids the lossy WebM step and
preserves small text more clearly. It needs Playwright, Chrome/Chromium, and a
full FFmpeg build with `libx264`:

```sh
FFMPEG_PATH="$(command -v ffmpeg)" \
CHROME_PATH="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" \
node examples/ppm/capture_mission_quest_youtube.cjs \
  docs/ppm-fresh-fortran-precision-20261017c-mission-quest.html \
  docs/presentation/mission-quest-youtube-1440p.mp4
```

The original slide MP4 is 1920×1080 and about 0.53 Mb/s; the YouTube export
is rendered from the source graphics, not enlarged from that file. Video
bitrate alone is a poor quality measure for this largely static animation, so
the exporter uses constant-quality encoding (`CRF 16`). After upload, select
1440p in YouTube's player once high-resolution processing finishes.
