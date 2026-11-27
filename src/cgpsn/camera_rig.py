"""Body-frame translations for the fixed Front/Left/Right/Down camera axes."""

import numpy as np


DEFAULT_CAMERA_OFFSETS_BODY = ((.55, 0., .08), (0., -.55, .08),
                               (0., .55, .08), (0., 0., 0.))


def camera_offsets_body(raw=None):
    offsets = np.asarray((raw or {}).get("camera_offsets_body", DEFAULT_CAMERA_OFFSETS_BODY), dtype=float)
    if offsets.shape != (4, 3) or not np.isfinite(offsets).all():
        raise ValueError("Camera rig requires four finite body-frame translations")
    if not np.allclose(offsets[[0, 1, 2], [1, 0, 0]], 0., atol=1e-6, rtol=0):
        raise ValueError("Horizontal cameras must retain their configured axial mounting")
    return offsets


def horizontal_camera_parameters(raw, index):
    if index not in (0, 1, 2):
        raise ValueError("Expected a horizontal camera")
    translation = camera_offsets_body(raw)[index]
    axial = (translation[0], -translation[1], translation[1])[index]
    return {"camera_forward_m": float(axial), "camera_down_m": float(translation[2])}
