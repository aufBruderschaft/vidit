"""Synthetic camera defects: degrade(image, defect, severity) -> degraded image.

Each defect type from the README dictionary maps to a physically motivated corruption.
Most come from `imagecorruptions` (ImageNet-C benchmark, 5 severity levels);
the ones it doesn't have (shift, too_dark) are implemented here.
Branches / cobweb / frozen are added later (need real overlays / frame sequences).
"""
import cv2
import numpy as np

# imagecorruptions 1.1.2 still uses np.float_, removed in NumPy 2.0 -> restore the alias
if not hasattr(np, "float_"):
    np.float_ = np.float64

from imagecorruptions import corrupt  # noqa: E402

# working width: CCTV frames are 720..3840 px; corruptions are tuned for ~1000 px
WORK_WIDTH = 960

# our defect type -> imagecorruptions name (None = implemented below)
DEFECTS = {
    "blur": "defocus_blur",          # out of focus
    "dirt": "contrast",              # dust / film on the lens -> contrast loss
    "frost": None,                   # ice / frost on the lens (milder blend of IC frost)  (type droplets_frost)
    "fog": "fog",                    # condensation / fogged lens   (type droplets_frost)
    "spatter": "spatter",            # water drops (1-3) / mud (4-5) (type droplets_frost / dirt)
    "overexposed": "brightness",     # glare / overexposure
    "low_res_stream": "pixelate",    # sub-stream / bad resolution
    "too_dark": None,                # IR failure / no lighting at night
    "shift": None,                   # view moved away from the reference
}

# which README defect type each synthetic defect counts as (ground truth label)
LABEL = {
    "blur": "blur", "dirt": "dirt", "frost": "droplets_frost", "fog": "droplets_frost",
    "spatter": "droplets_frost", "overexposed": "overexposed",
    "low_res_stream": "low_res_stream", "too_dark": "too_dark", "shift": "shift",
}


def resize_to_work(img):
    h, w = img.shape[:2]
    if w == WORK_WIDTH:
        return img
    scale = WORK_WIDTH / w
    return cv2.resize(img, (WORK_WIDTH, int(round(h * scale))), interpolation=cv2.INTER_AREA)


def _too_dark(img, severity, rng):
    factor = [0.6, 0.45, 0.3, 0.2, 0.12][severity - 1]      # less light
    sigma = [3, 5, 8, 10, 12][severity - 1]                 # more sensor noise (gain)
    out = img.astype(np.float32) * factor + rng.normal(0, sigma, img.shape)
    return np.clip(out, 0, 255).astype(np.uint8)


CROP = 0.8   # reference view = central 80% of the frame; shifted views are other 80% crops


def center_view(img):
    """Reference view for synthetic pairs: central CROP of the frame, resized back to full size."""
    h, w = img.shape[:2]
    ch, cw = int(h * CROP), int(w * CROP)
    y0, x0 = (h - ch) // 2, (w - cw) // 2
    return cv2.resize(img[y0:y0 + ch, x0:x0 + cw], (w, h), interpolation=cv2.INTER_AREA)


def _shifted_view(img, severity, rng):
    """Same frame, camera 'moved': small rotation + offset crop. Only real pixels, no borders."""
    h, w = img.shape[:2]
    angle = 0.6 * severity * rng.choice([-1, 1])                  # 0.6 degree per level
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    rotated = cv2.warpAffine(img, m, (w, h), borderMode=cv2.BORDER_REFLECT)
    ch, cw = int(h * CROP), int(w * CROP)
    dx = int(w * 0.012 * severity) * rng.choice([-1, 1])          # 1.2% of width per level
    dy = int(h * 0.006 * severity) * rng.choice([-1, 1])
    y0, x0 = (h - ch) // 2 + dy, (w - cw) // 2 + dx
    return cv2.resize(rotated[y0:y0 + ch, x0:x0 + cw], (w, h), interpolation=cv2.INTER_AREA)


def _frost(img, severity):
    alpha = [0.15, 0.3, 0.45, 0.6, 0.75][severity - 1]           # how much of the lens is iced
    frosted = np.asarray(corrupt(img, corruption_name="frost", severity=min(severity, 3)))
    if frosted.shape[:2] != img.shape[:2]:
        frosted = cv2.resize(frosted, (img.shape[1], img.shape[0]))
    out = img.astype(np.float32) * (1 - alpha) + frosted.astype(np.float32) * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


def degrade(img, defect, severity, seed=0):
    """Apply a non-geometric defect to img (RGB uint8, WORK_WIDTH). severity 1..5.
    For 'shift' use make_pair(): a moved camera needs the full original frame."""
    if defect not in DEFECTS:
        raise ValueError(f"unknown defect: {defect}")
    if not 1 <= severity <= 5:
        raise ValueError("severity must be 1..5")
    if defect == "shift":
        raise ValueError("use make_pair() for 'shift'")
    rng = np.random.default_rng(seed)
    np.random.seed(seed)                                    # imagecorruptions uses global RNG
    if defect == "too_dark":
        return _too_dark(img, severity, rng)
    if defect == "frost":
        return _frost(img, severity)
    out = np.asarray(corrupt(img, corruption_name=DEFECTS[defect], severity=severity))
    if out.shape[:2] != img.shape[:2]:                      # a few corruptions change size
        out = cv2.resize(out, (img.shape[1], img.shape[0]))
    return out.astype(np.uint8)


def make_pair(frame, defect, severity, seed=0):
    """frame: clean RGB frame at WORK_WIDTH -> (reference, degraded), both same size.
    Reference is always center_view(frame), so every pair is compared on equal terms."""
    reference = center_view(frame)
    if defect == "shift":
        rng = np.random.default_rng(seed)
        return reference, _shifted_view(frame, severity, rng)
    return reference, degrade(reference, defect, severity, seed)
