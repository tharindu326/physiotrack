# Pose 3D

Lifts 2D keypoint sequences to 3D (MotionBERT, DDHPose) with optional canonical-view
normalization. See [3D Pose & Canonicalization](../guides/pose3d.md) and the related
[post-processing utilities](pose-postprocessing.md).

!!! note
    `Pose3D` is imported lazily (`import pysen2sem as s2s; s2s.Pose3D`) so that
    `import pysen2sem` does not pull in heavy 3D-rendering dependencies.

::: pysen2sem.pose.pose3D.Pose3D
