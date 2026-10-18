# The Translation Mission: cinematic GEOS agent replay

The [interactive story](../ppm-fresh-fortran-precision-20261017c-mission-story.html)
turns the recorded 14 GEOS PPM-to-JAX handoffs into a five-chapter, human-scale
mission scene. Repository, Validation, Adversarial, Performance, Acceleration,
and Evidence Curator characters are explicitly titled **Agent**. The stateful
orchestrator and independent numerical/performance tools have different
appearances and labels. Agents walk to a shared exchange table and pass an
evidence dossier. The three-participant review handoff brings both reviewers
to Repository Agent. The narration paraphrases retained events; it is not
verbatim dialogue or a reconstruction of wall-clock execution.

For a PowerPoint slide, insert [the 16:9 H.264 video](mission-story.mp4) with
**Insert → Video → This Device**. Use [the poster](mission-story-poster.png) as
a static slide or video cover. The HTML gives a presenter pause, chapter, and
handoff selection outside PowerPoint. Keep the HTML and video alongside the
deck if colleagues need both modes. The replay is silent so it can be narrated
live; its on-screen captions carry the scientific meaning.

The outcome is limited to the registered standalone PPM case. The recorded
numerical checks accepted the final JAX translation, and the larger registered
CPU cases met a measured 1.526× minimum Fortran/JAX ratio. Smaller tiles and
full-model performance are separate questions. Evidence Curator Agent staged
a precision lesson for human review; this replay does not assert that later
translations improved because of the lesson. The visible walking, room
changes, and dossier are storytelling devices for the verified logical order.

Regenerate the offline HTML from the verified handoff export:

```sh
python examples/ppm/mission_story.py \
  --handoffs docs/ppm-fresh-fortran-precision-20261017c-handoffs.json \
  --html docs/ppm-fresh-fortran-precision-20261017c-mission-story.html
```

Capture presentation media with Playwright Chromium and an H.264-enabled
FFmpeg build:

```sh
node examples/ppm/capture_mission_story.cjs \
  docs/ppm-fresh-fortran-precision-20261017c-mission-story.html \
  docs/presentation
ffmpeg -y -i docs/presentation/mission-story.webm \
  -c:v libx264 -pix_fmt yuv420p -movflags +faststart \
  docs/presentation/mission-story.mp4
```

Set `CHROME_PATH` if Playwright's bundled Chromium is unavailable. The capture
script verifies the visible evidence exchange and credits both Performance
Agent and Acceleration Agent in the acceleration scene. The WebM is an
intermediate; commit the MP4 and PNG for the slide.
