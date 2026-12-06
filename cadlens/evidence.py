"""Appearance-agnostic evidence channels.

The CAD render and the real photo look nothing alike (colour, texture, lighting), so we never
compare raw pixels of CAD vs. real.  Instead we ask three questions that only need the CAD
*mask* (where a part must be) and the real photo:

  C1  host deviation     - does the region where the part must be look different from bare host plate?
  C2  sibling consensus  - does it look like the other instances of the same part family?
  C3  contour structure  - is there real edge energy along the part's CAD outline?
"""
import numpy as np, cv2


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def interior(mask, pid, k=7):
    m = (mask == pid).astype(np.uint8)
    er = cv2.erode(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))).astype(bool)
    return er if er.sum() >= 30 else m.astype(bool)


# --------------------------------------------------------------------------- C1
class HostModel:
    """Statistical model of the *bare host plate* (largest CAD part) in the real photo."""

    def __init__(self, real, mask, host_id, cfg):
        self.cfg = cfg
        lab = cv2.cvtColor(real, cv2.COLOR_RGB2LAB).astype(np.float32)
        other = ((mask > 0) & (mask != host_id)).astype(np.uint8)
        far = (cv2.distanceTransform(1 - other, cv2.DIST_L2, 5) > cfg.host_margin_px) & (mask == host_id)
        self.n_far = int(far.sum())
        w = far.astype(np.float32)
        sg = cfg.host_sigma_px
        norm = cv2.GaussianBlur(w, (0, 0), sg) + 1e-6
        bg = np.stack([cv2.GaussianBlur(lab[..., c] * w, (0, 0), sg) / norm for c in range(3)], -1)
        d = lab - bg
        sd = np.sqrt((d[far] ** 2).mean(0)) + 1e-3
        self.z = np.sqrt(((d / sd) ** 2).sum(2)).astype(np.float32)        # colour deviation z-map
        g = cv2.cvtColor(real, cv2.COLOR_RGB2GRAY).astype(np.float32)
        self.lap = np.abs(cv2.GaussianBlur(g, (0, 0), 1) - cv2.GaussianBlur(g, (0, 0), 3))
        self.dev_bin = (self.z > cfg.dev_z_thr).astype(np.uint8)            # "not bare plate" map
        self.lab = lab
        self.gray = g

    def _ring(self, mask, pid, host_id):
        part = (mask == pid).astype(np.uint8)
        k_in = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
        k_out = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (45, 45))
        return (cv2.dilate(part, k_out) > 0) & (cv2.dilate(part, k_in) == 0) & (mask == host_id)

    def score(self, mask, pid, host_id):
        """C1 = 'something is mounted here' = max( colour-deviation from bare plate,
                                                   texture-ratio vs. the plate ring around the part )."""
        er = interior(mask, pid)
        frac = float((self.z[er] > self.cfg.dev_z_thr).mean())
        zbar = float(self.z[er].mean())
        s_col = float(sigmoid((frac - self.cfg.c1_mid) / self.cfg.c1_width))
        ring = self._ring(mask, pid, host_id)
        if ring.sum() > 50:
            tex = float(self.lap[er].mean() / (self.lap[ring].mean() + 0.5))
        else:
            tex = 0.0
        s_tex = float(sigmoid((tex - self.cfg.tex_mid) / self.cfg.tex_width)) if ring.sum() > 50 else 0.0
        return max(s_col, s_tex), dict(dev_frac=round(frac, 3), z_mean=round(zbar, 2), tex_ratio=round(tex, 2))


# --------------------------------------------------------------------------- C2
def descriptor(model, mask, pid):
    er = interior(mask, pid)
    px = model.lab[er]
    gx = cv2.Sobel(cv2.GaussianBlur(model.gray, (0, 0), 1), cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(cv2.GaussianBlur(model.gray, (0, 0), 1), cv2.CV_32F, 0, 1)
    mg = np.hypot(gx, gy)
    chroma = np.hypot(px[:, 1] - 128, px[:, 2] - 128).mean()
    return np.array([px[:, 0].mean(), chroma, px[:, 0].std(), mg[er].mean()], np.float32)


def sibling_groups(parts, cfg):
    """Group *visible* parts of the same family and similar visible area."""
    vis = [p for p in parts if p.visible_px >= cfg.min_visible_px]
    fam = {}
    for p in vis:
        fam.setdefault(p.family, []).append(p)
    groups = {}
    for f, ps in fam.items():
        med = np.median([p.visible_px for p in ps])
        ps = [p for p in ps if p.visible_px >= cfg.sib_area_ratio * med]
        # heads/nuts with very different visible area (e.g. 3k vs 25k) are different views, not siblings
        ps = [p for p in ps if p.visible_px <= med / cfg.sib_area_ratio]
        if len(ps) >= cfg.sib_min_group:
            for p in ps:
                groups[p.id] = [q.id for q in ps]
    return groups


def sibling_scores(model, mask, groups, cfg):
    desc = {}
    out = {}
    for pid, grp in groups.items():
        for q in grp:
            if q not in desc:
                desc[q] = descriptor(model, mask, q)
    fl = np.array(cfg.sib_floor, np.float32)
    for pid, grp in groups.items():
        others = np.array([desc[q] for q in grp if q != pid])
        med = np.median(others, 0)
        mad = 1.4826 * np.median(np.abs(others - med), 0)
        scale = np.maximum(mad, fl)
        z = (desc[pid] - med) / scale
        d = float(np.sqrt((z ** 2).mean()))
        out[pid] = (float(sigmoid((cfg.c2_mid - d) / cfg.c2_width)),
                    dict(sib_dist=round(d, 2), sibs=[q for q in grp if q != pid]))
    return out


# --------------------------------------------------------------------------- C3
def contour_support(real_gray, mask, pid, host_noise, cfg):
    """RMS directional derivative of the real image across the CAD outline, in units of host noise."""
    m = (mask == pid).astype(np.uint8)
    sm = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 1.5)
    nx = cv2.Sobel(sm, cv2.CV_32F, 1, 0, ksize=3)
    ny = cv2.Sobel(sm, cv2.CV_32F, 0, 1, ksize=3)
    nm = np.hypot(nx, ny) + 1e-9
    nx, ny = nx / nm, ny / nm
    w = cv2.morphologyEx(m, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).astype(np.float32)
    if w.sum() < 5:
        return 0.0, dict(edge_support=0.0)
    g = cv2.GaussianBlur(real_gray / 255.0, (0, 0), 1.5)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3) / 8
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3) / 8
    F = [gx * gx, gx * gy, gy * gy]
    T = [nx * nx * w, 2 * nx * ny * w, ny * ny * w]
    ys, xs = np.nonzero(w)
    r = cfg.edge_search_px
    H, W = w.shape
    x0, x1, y0, y1 = max(xs.min() - 0, 0), xs.max() + 1, max(ys.min() - 0, 0), ys.max() + 1
    acc = 0
    for k in range(3):
        pad = cv2.copyMakeBorder(F[k], r, r, r, r, cv2.BORDER_REFLECT)
        roi = pad[y0:y1 + 2 * r, x0:x1 + 2 * r]
        acc = acc + cv2.matchTemplate(roi, T[k][y0:y1, x0:x1].astype(np.float32), cv2.TM_CCORR)
    e = float(np.sqrt(max(acc.max(), 0) / w.sum()) / host_noise)
    return float(sigmoid((e - cfg.c3_mid) / cfg.c3_width)), dict(edge_support=round(e, 2))


def host_noise_level(model, mask, host_id, cfg):
    g = cv2.GaussianBlur(model.gray / 255.0, (0, 0), 1.5)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3) / 8
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3) / 8
    other = ((mask > 0) & (mask != host_id)).astype(np.uint8)
    far = (cv2.distanceTransform(1 - other, cv2.DIST_L2, 5) > cfg.host_margin_px) & (mask == host_id)
    return float(np.sqrt((gx ** 2 + gy ** 2)[far].mean())) + 1e-6
