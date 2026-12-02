# Overlay Views

The composited side panels the [`Video`][pysen2sem.Video] orchestrator lays around the
annotated frame, plus the anti-aliased drawing primitives they are built from. Exported so a
custom capture loop can compose the same panels rather than reimplementing them.

## Panels

::: pysen2sem.core.RadarView

::: pysen2sem.core.DepthView

::: pysen2sem.core.EgoVideoView

::: pysen2sem.core.ROMSkeletonView

## Drawing primitives

::: pysen2sem.core.OverlayCanvas

::: pysen2sem.core.draw_label

::: pysen2sem.core.alpha_composite

::: pysen2sem.core.draw_info_panel

## Box geometry

Shared by the predictors, the tracker and the video pipeline; boxes are
`[x1, y1, x2, y2]` pixels.

::: pysen2sem.core.boxes.box_iou

::: pysen2sem.core.boxes.clip_box

::: pysen2sem.core.boxes.crop_square

::: pysen2sem.core.boxes.assign_ids
