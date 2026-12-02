"""3DPCNet — 3D pose canonicalization network backend.

Provides the learned viewpoint-canonicalization transforms used by
:class:`pysen2sem.PoseCanonicalizer`. The two public entry points re-exported at
the top level of :mod:`pysen2sem` are
:func:`~pysen2sem.apply_3dpcnet_transform` and
:func:`~pysen2sem.reverse_3dpcnet_transform`.
"""
