# Video Orchestrator

`Video` runs a full pipeline over a video source — detection, tracking, pose, segmentation,
face orientation, depth, and overlay rendering — with a single configurable object. See the
[Video Pipeline guide](../guides/video.md).

`run()` returns a [`VideoResults`][pysen2sem.VideoResults] sequence of
[`FrameResult`][pysen2sem.FrameResult] objects, so the per-frame subjects remain
[`Instance`][pysen2sem.Instance] objects with named keypoints rather than plain dicts.

::: pysen2sem.Video

## Capture helpers

Exported so a hand-written capture loop behaves the same way the orchestrator does — the
same orientation handling, and a writer that cannot silently fail when an encoder is
missing.

::: pysen2sem.capture.resolve_rotation

::: pysen2sem.capture.apply_rotation

::: pysen2sem.capture.open_video_writer
