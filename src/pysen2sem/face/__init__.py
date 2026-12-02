"""Face detection and per-face analysis.

Detectors find faces ([`Face`][pysen2sem.Face], [`VRFace`][pysen2sem.VRFace]); the
face stages each add one property to every face and chain in any order their
requirements allow:

- [`FaceOrientation`][pysen2sem.FaceOrientation] -- head yaw / pitch / roll.
- [`FaceLandmarks`][pysen2sem.FaceLandmarks] -- 478-point face mesh.
- [`FaceExpression`][pysen2sem.FaceExpression] -- facial expression category.
- [`GazeEstimator`][pysen2sem.GazeEstimator] -- 3D gaze (needs the face mesh).
- [`FaceQuality`][pysen2sem.FaceQuality] -- brightness, sharpness, size.
- [`FaceRegions`][pysen2sem.FaceRegions] -- visible face parts (skin, eyes, ...).
"""
from .base import FaceStage, check_stage_order
from .detect import Face, VRFace
from .expression import FaceExpression
from .face_orientation import FaceOrientation
from .gaze import GazeEstimator
from .landmarks import FaceLandmarks
from .quality import FaceQuality
from .regions import FaceRegions
from ..modules._6DRepNet360.utils import plot_pose_cube, draw_axis

__all__ = [
    "Face", "VRFace",
    "FaceStage", "check_stage_order",
    "FaceOrientation", "FaceLandmarks", "FaceExpression", "GazeEstimator", "FaceQuality",
    "FaceRegions",
    "plot_pose_cube", "draw_axis",
]
