"""
Face detection using YOLO detectors.
"""
from ..detect import ValidatedDetector
from ..models import Models


class Face(ValidatedDetector):
    """YOLO-face detector preset returning face bounding boxes.

    Wraps the default YOLO face model (``Models.Detection.YOLO.FACE.m_face``).
    Calling [`predict`][pysen2sem.Face.predict] (or the instance directly)
    returns a [`Result`][pysen2sem.Result] with ``task="face"`` whose instances
    carry face boxes -- the input of the face stages
    ([`FaceOrientation`][pysen2sem.FaceOrientation],
    [`FaceLandmarks`][pysen2sem.FaceLandmarks], ...). Face detection lives here rather
    than under [`Detection`][pysen2sem.Detection] so that everything about faces is
    in one namespace.

    Args:
        model (Models.Detection.YOLO.FACE, optional): Face model variant.
            Defaults to ``None`` (uses ``Models.Detection.YOLO.FACE.m_face``).
        conf (float, optional): Confidence threshold in ``[0.0, 1.0]``. Defaults
            to ``0.25``.
        iou (float, optional): NMS/IoU threshold in ``[0.0, 1.0]``. Defaults to
            ``0.45``.
        classes (list[int], optional): Class-id filter. Defaults to ``None``.
        device (str | int, optional): ``"cpu"``, ``"cuda"``, or a device id (e.g.
            ``0``). Defaults to ``"cpu"``.
        verbose (bool, optional): Print backend progress. Defaults to ``False``.

    Example:
        ```python
        import pysen2sem as s2s
        face = s2s.Face(device="cuda")
        result = face.predict(frame)          # or face(frame)
        annotated = result.plot()
        boxes = result.boxes                  # (N, 4)
        ```

    Note:
        The first call for a validated model auto-downloads its weights from
        Hugging Face.

    See Also:
        [`VRFace`][pysen2sem.VRFace]: VR-headset-tuned face detector.
        [`FaceOrientation`][pysen2sem.FaceOrientation]: head pose from face boxes.
    """
    expected_subclass = "Face"
    model = Models.Detection.YOLO.FACE.m_face
    task = "face"


class VRFace(ValidatedDetector):
    """Face detector preset tuned for VR-headset scenarios (YOLOv12l-face).

    Same interface as [`Face`][pysen2sem.Face], but wraps the VR-tuned model
    (``Models.Detection.YOLO.VRFACE.l_vrface``) which is more robust to partial
    occlusion from head-mounted displays. Returns a
    [`Result`][pysen2sem.Result] with ``task="face"``.

    Args:
        model (Models.Detection.YOLO.VRFACE, optional): Face model variant.
            Defaults to ``None`` (uses ``Models.Detection.YOLO.VRFACE.l_vrface``).
        conf (float, optional): Confidence threshold in ``[0.0, 1.0]``. Defaults
            to ``0.25``.
        iou (float, optional): NMS/IoU threshold in ``[0.0, 1.0]``. Defaults to
            ``0.45``.
        classes (list[int], optional): Class-id filter. Defaults to ``None``.
        device (str | int, optional): ``"cpu"``, ``"cuda"``, or a device id.
            Defaults to ``"cpu"``.
        verbose (bool, optional): Print backend progress. Defaults to ``False``.

    Example:
        ```python
        import pysen2sem as s2s
        face = s2s.VRFace(device="cuda")
        boxes = face.predict(frame).boxes     # (N, 4)
        ```

    Note:
        The first call for a validated model auto-downloads its weights from
        Hugging Face.

    See Also:
        [`Face`][pysen2sem.Face]: general-purpose YOLO face detector.
    """
    expected_subclass = "VRFace"
    model = Models.Detection.YOLO.VRFACE.l_vrface
    task = "face"
