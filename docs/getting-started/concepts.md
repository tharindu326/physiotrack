# Core Concepts

PySen2Sem has one job: make contactless human understanding **predictable**.
Learn the small set of conventions on this page and every subsystem —
detection, pose, segmentation, depth, face, signals — behaves the same way.

## The four-step rhythm

Every image predictor ([`Detection`][pysen2sem.Detection],
[`Pose`][pysen2sem.Pose], [`Segmentation`][pysen2sem.Segmentation],
[`Depth`][pysen2sem.Depth], [`Face`][pysen2sem.Face]) follows the identical
pattern — modeled on Ultralytics / MediaPipe / scikit-learn:

```python
import pysen2sem as s2s

model  = s2s.Detection.Person(conf=0.25, iou=0.45, device=0)   # 1. configure the MODEL
result = model.predict(image)                                 # 2. predict (or: model(image))
data   = result.boxes                                         # 3. read structured data
frame  = result.plot()                                        # 4. draw the overlay
```

Three rules make this hold everywhere:

!!! abstract "The three rules"
    1. **One verb.** Every predictor exposes `.predict(img)` and is callable.
       Batch with a list: `predict([img, img, ...]) -> list[Result]`.
    2. **One return type.** Every predictor returns a rich
       [`Result`][pysen2sem.Result] object — never tuples in mixed orders.
    3. **Rendering lives on the result, not the model.**
       [`result.plot(...)`][pysen2sem.Result.plot] draws the overlay;
       constructors only *configure* the model.

## Presets vs. `Custom`

Each predictor is a **namespace of ready-made presets** plus a `Custom` escape
hatch. Presets pin a validated model for a task; `Custom` lets you name any
registry entry.

```python
s2s.Detection.Person()                                          # preset
s2s.Detection.Custom(model=s2s.Models.Detection.YOLO.VR.m_vr)    # any validated model
s2s.Pose.Custom(model=s2s.Models.Pose.ViTPose.WholeBody.l_wholebody)
```

| Predictor | Presets |
|-----------|---------|
| [`Detection`][pysen2sem.Detection] | `.Person` · `.VR` · `.VRStudent` · `.Custom` (face detectors: [`Face`][pysen2sem.Face], [`VRFace`][pysen2sem.VRFace]) |
| [`Pose`][pysen2sem.Pose] | `.Person` · `.VRStudent` · `.Custom` |
| [`Segmentation`][pysen2sem.Segmentation] | `.Person` · `.VRHead` · `.BodyPart` · `.Face` · `.Custom` |
| [`Depth`][pysen2sem.Depth] | `.DepthAnythingV2Small` · `Base` · `Large` · `.ZipDepth` · `.ZipDepthNPU` · `.Custom` |

`device` and `verbose` are accepted by the detection, pose, segmentation and depth
predictors. The [face stages](../guides/face.md) take `device` where they run a network
on it; `FaceLandmarks` (MediaPipe) and `FaceQuality` run on the CPU and take none. `conf`, `iou` and `classes`
apply to the **box-based** backends (detection, pose, instance segmentation) — a dense
predictor has no detections to threshold or filter, so `Depth` and `Segmentation.Face`
do not take them. Where such a predictor builds a detector internally, the detector's
thresholds are named for it: `Segmentation.Face(face_conf=…, face_iou=…)` configures the
face detector, not the parser. See each [API page](../api/index.md) for the exhaustive list.

### What `predict()` accepts

Every image predictor takes the same kinds of input and follows the same batching rule:

```python
det.predict(frame)                      # np.ndarray (H, W, 3) BGR  -> Result
det.predict("photo.jpg")                # a path is loaded for you  -> Result
det.predict([frame_a, frame_b])         # a sequence               -> list[Result]
det.predict(["a.png", "b.png"])         # paths work in batches too -> list[Result]
det(frame)                              # calling is an alias for predict
```

A sequence always returns a list — a one-element list gives a one-element list of
results — so code that batches does not need a special case for `n == 1`. For video,
use [`Video`][pysen2sem.Video] rather than passing a video path here.

## The `Result` family

`.predict()` returns one object, whatever the task. What is populated depends on
the task, but the container and accessors are uniform.

| Task | Returns | Key attributes |
|------|---------|----------------|
| detect / pose / segment / face | [`Result`][pysen2sem.Result] | `.boxes`, `.instances`, `.keypoints`, `.seg_map`, `.architecture`, `.plot()`, `.to_dict()` |
| depth | [`DepthResult`][pysen2sem.DepthResult] | `.depth`, `.normalized()`, `.plot(colormap=...)` |
| track | [`TrackResult`][pysen2sem.TrackResult] | `.instances`, `.ids`, `.boxes`, `.plot(frame)` |

A `Result` is **iterable** and **indexable** — iterating yields the per-detection
[`Instance`][pysen2sem.Instance] objects:

```python
result = s2s.Pose.Person().predict(frame)

len(result)                 # number of people
first  = result[0]          # -> Instance
for inst in result:         # iterate instances
    ...
d = result.to_dict()        # JSON-serializable dict (for logging / pipelines)
```

Read more on the [Result objects](../api/results.md) page.

## The object model: Instance → Keypoints → Keypoint

Each [`Instance`][pysen2sem.Instance] is one detected subject, exposing
`.id`, `.box`, `.confidence`, `.cls` / `.cls_name`, `.mask`, `.orientation`, and
`.keypoints` (when applicable).

[`Keypoints`][pysen2sem.Keypoints] is a queryable collection of
[`Keypoint`][pysen2sem.Keypoint] objects — look them up by name or id, or take
array views:

```python
person = result[0]
kp = person.keypoints.by_name("left_wrist")   # or .by_id(9)
kp.x, kp.y, kp.confidence, kp.name

person.keypoints.xy      # (K, 2) ndarray
person.keypoints.xyz     # (K, 3) or None
person.keypoints.conf    # (K,) confidences
```

The keypoint names/ids follow the result's `architecture` — `"COCO"` (17) or
`"WHOLEBODY"` (133).

## The `Models` registry & auto-download

Weights are never hard-coded paths. They are addressed through the
[`Models`][pysen2sem.Models] registry as
`Models.<Task>.<Backend>.<Variant>`, and **download automatically on first use**
(Hugging Face, or Ultralytics for YOLO/RT-DETR), then cache locally.

```python
from pysen2sem import Models

Models.Detection.YOLO.PERSON.m_person       # YOLO person detector
Models.Pose.ViTPose.WholeBody.b_wholebody   # ViTPose whole-body
Models.Segmentation.SegFace.Face.swinb_celeba_512
Models.Depth.DepthAnythingV2.vitb
Models.Pose3D.MotionBERT.mb_ft_h36m_global_lite
```

Feed any of these to a `.Custom(model=...)` predictor. Browse the full catalog in
the [Model Zoo](../model-zoo.md) and the [`Models` API](../api/models.md).

## Devices

Every predictor and the `Video` orchestrator take a `device` argument:

| Value | Runs on |
|-------|---------|
| `"cpu"` | CPU (default for most predictors) |
| `0`, `1`, … / `"cuda"` | CUDA GPU by index |
| `"mps"` | Apple Silicon |

GPU acceleration is recommended for video / real-time work.

## Batch vs. single

Pass one image to get one `Result`; pass a **list** to process a batch and get a
`list[Result]` back — the return shape mirrors the input:

```python
one   = model.predict(img)            # -> Result
many  = model.predict([img1, img2])   # -> [Result, Result]
```

The [`Video`][pysen2sem.Video] pipeline batches internally via its
`batch_size` argument.

## The `Video` orchestrator

For streams and files, [`Video`][pysen2sem.Video] composes any subset of the
subsystems into one end-to-end pipeline — capture, batching, per-frame inference,
overlay compositing, and writing an annotated MP4 + JSON. You attach
already-constructed predictors and call `.run()`:

```python
import pysen2sem as s2s

video = s2s.Video(
    source="input.mp4",
    detector=s2s.Detection.Person(),
    pose=s2s.Pose.Custom(model=s2s.Models.Pose.ViTPose.WholeBody.b_wholebody),
    tracker=s2s.Tracker(config=s2s.TrackerConfig()),
    output_dir="output",
)
data = video.run(output_video="out.mp4", output_json="out.json")
```

Beyond `detector`, `pose` and `tracker`, it accepts `segmenter=`, `depth=`,
`face=`, `face_stages=`, `floor_map=`, `ego_video=`, `plot_keypoint=`,
`plot_angles=`, `rom=` and more. See the [Video guide](../guides/video.md) and
the [`Video` API](../api/video.md).

## Where things live (imports)

```text
pysen2sem             # predictors, Models, Video, Result family, canonicalization
pysen2sem.signals     # rPPG (POS/CHROM/LGI/OMIT), HeartRateEstimator,
                        #   joint_angles, compute_rom_angles, filters, metrics, plotters
pysen2sem.pose        # keypoint name maps (COCO_WHOLEBODY_NAMES, HUMAN26M_NAMES)
pysen2sem.face        # drawing helpers (draw_axis, plot_pose_cube)
```

You never reach into internal module paths — the top-level `pysen2sem` package
and the named subpackages expose everything documented in the
[API Reference](../api/index.md).

## See also

- [Quickstart](quickstart.md) — the rhythm applied end-to-end.
- [Result objects](../api/results.md) — full accessor reference.
- [Model Registry](../api/models.md) — the registry API.
- [Guides](../guides/index.md) — one page per subsystem.
