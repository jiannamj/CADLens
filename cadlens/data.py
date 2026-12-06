import json, re
from dataclasses import dataclass
import numpy as np, cv2
from PIL import Image

Image.MAX_IMAGE_PIXELS = None


@dataclass
class Part:
    id: int
    name: str
    node: int
    visible_px: int = 0

    @property
    def short(self):
        n = re.sub(r"hex nut style 1 gradeab_iso-7_BRep_1", "hex_head", self.name)
        return n

    @property
    def family(self):
        """name without trailing instance index  ->  'large_washer_3' -> 'large_washer'"""
        return re.sub(r"([_.]\d+)$", "", self.name)


def _rs(img, s, nearest=False):
    if s == 1.0:
        return img
    return cv2.resize(img, None, fx=s, fy=s,
                      interpolation=cv2.INTER_NEAREST if nearest else cv2.INTER_AREA)


def load_rgb(path, scale):
    return _rs(np.array(Image.open(path).convert("RGB")), scale)


def load_mask(path, scale):
    m = np.array(Image.open(path))
    if m.ndim == 3:
        m = m[..., 0]
    return clean_mask(_rs(m, scale, nearest=True))


def clean_mask(mask, keep_frac=0.3, min_px=40):
    """Per-ID connected-component cleaning.  Stencil masks contain stray fragments of other IDs
    (anti-aliasing / hidden-surface debris); they would otherwise glue unrelated parts together."""
    out = np.zeros_like(mask)
    for pid in np.unique(mask):
        if pid == 0:
            continue
        n, lab, st, _ = cv2.connectedComponentsWithStats((mask == pid).astype(np.uint8), connectivity=8)
        if n <= 1:
            continue
        areas = st[1:, cv2.CC_STAT_AREA]
        big = areas.max()
        for k, a in enumerate(areas, start=1):
            if a >= max(keep_frac * big, min_px):
                out[lab == k] = pid
    return out


def load_parts(json_path, mask_work, scale):
    with open(json_path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    entries = next(iter(raw.values()))
    parts = []
    for e in entries:
        pid = int(e["StencilValue"])
        parts.append(Part(pid, e["Name"], int(e.get("NodeId", 0)),
                          int(round((mask_work == pid).sum() / (scale * scale)))))
    return parts
