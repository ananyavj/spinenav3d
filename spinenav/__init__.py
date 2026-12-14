"""SpineNav3D: multi-task 3D CT spine segmentation, vertebra landmark detection,
3D reconstruction, synthetic X-ray (DRR) generation and 2D/3D registration.

Array convention used everywhere in this package
-----------------------------------------------
Volumes are numpy arrays indexed (z, y, x) in a RAS-like frame:
    z increases toward Superior, y toward Anterior, x toward the patient's Right.
`spacing` is always given in mm per axis in the same (z, y, x) order.
Landmarks are float arrays of shape (N, 3) in voxel coordinates (z, y, x)
unless a function name says `_mm`.
"""

__version__ = "0.1.0"
