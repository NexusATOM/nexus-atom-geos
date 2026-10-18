# GEOS translation mission-control exhibit

For the human-character, five-chapter version, see
[The Translation Mission](MISSION_STORY.md). The original map-based exhibit
below remains available as a separate presentation option.
For the original pixel-art version that keeps the full cast visible, see
[the persistent pixel-crew quest](PIXEL_QUEST.md).

The [interactive view](../ppm-fresh-fortran-precision-20261017c-mission-control.html)
replays the 14 recorded handoffs in the source-to-JAX GEOS PPM experiment. Each
role appears as a mission-crew character. For each recorded handoff, the
participants walk to a shared meeting point, exchange a visible evidence
packet, and return to their stations. The one event with two reviewers brings
all three participants together. This is an illustration of the recorded
logical communication, not a claim that the software used physical or
synchronous meetings. Select an agent on the map or a handoff in the log to see
the recorded executor, GEOS agent method, and evidence pointer. The
**Presentation view** link opens a 16:9 layout.
The view uses local HTML, CSS, SVG, and JavaScript and makes no network or model
requests. Its Earth imagery and dark scientific palette take visual direction
from the [NASA Earth Modeling Nexus page](https://science.nasa.gov/earth-science/earth-modeling-nexus/).
No official NASA insignia is reproduced.

For PowerPoint, insert [the MP4](mission-control.mp4) with **Insert → Video →
This Device**. It is a silent, 1920×1080 H.264 replay that works without a live
browser. Use [the PNG](mission-control-poster.png) as a still image or video
poster. The interactive HTML can be opened separately during a live presentation;
PowerPoint does not execute the embedded HTML as a native interactive slide.
Keep the MP4 and HTML with the deck if colleagues need both modes.

The view distinguishes the state-machine orchestrator, GEOS agents, and
independent numerical/performance tools. It shows the measured 1.526× minimum
ratio on selected larger CPU tiles, not a full-GEOS or GPU speedup. The
EvidenceCuratorAgent's precision lesson is **staged for review**; no future
translation improvement has been demonstrated from using it.

To regenerate the interactive file after updating the verified handoff JSON:

```sh
python examples/ppm/mission_control.py \
  --handoffs docs/ppm-fresh-fortran-precision-20261017c-handoffs.json \
  --html docs/ppm-fresh-fortran-precision-20261017c-mission-control.html
```

The slide media are reproducible with Playwright Chromium and an H.264-enabled
FFmpeg build. From this repository's root:

```sh
node examples/ppm/capture_mission_control.cjs \
  docs/ppm-fresh-fortran-precision-20261017c-mission-control.html \
  docs/presentation
ffmpeg -y -i docs/presentation/mission-control.webm \
  -c:v libx264 -pix_fmt yuv420p -movflags +faststart \
  docs/presentation/mission-control.mp4
```

The capture helper accepts `CHROME_PATH` for a locally installed Chrome binary.
The WebM file is an intermediate; the MP4 and PNG are the presentation assets.
