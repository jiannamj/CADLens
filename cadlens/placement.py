"""Problem-2 prototype: is a present part still where it was in a *verified golden photo*?

CAD-vs-photo registration noise (lens, pose, texture gap) is larger than a small displacement, so we
do NOT measure placement against the CAD directly.  Instead:
   1. the golden photo is commissioned once (CAD check passes, human sign-off),
   2. every later photo is registered *locally* against the golden photo, one mounting assembly at a
      time (washer + bolt head, ...), using the CAD mask only to say WHICH pixels belong together,
   3. a global shift (camera nudge) is removed with the median of all assemblies.
Same sensor, same appearance  ->  sub-pixel-accurate, texture-independent."""
import numpy as np, cv2


def _grad(img):
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    g = cv2.GaussianBlur(g, (0, 0), 1.5)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    return cv2.GaussianBlur(np.hypot(gx, gy), (0, 0), 1.0)


def assemblies(mask, ids, host_id, host_area, max_area_frac=0.08):
    """Connected groups of present non-host parts (washer + head ...) that are compact."""
    cl = cv2.dilate(np.isin(mask, list(ids)).astype(np.uint8), np.ones((3, 3), np.uint8))
    n, lab = cv2.connectedComponents(cl)
    out = []
    for k in range(1, n):
        comp = (lab == k) & np.isin(mask, list(ids))
        if comp.sum() == 0 or comp.sum() > max_area_frac * host_area:
            continue
        ys, xs = np.nonzero(comp)
        if comp.sum() / ((np.ptp(xs) + 1) * (np.ptp(ys) + 1)) < 0.35:
            continue
        out.append((sorted(int(i) for i in np.unique(mask[comp])), comp.astype(np.uint8)))
    return out


def _local_shift(ref_p, tst_p, comp):
    ys, xs = np.nonzero(comp)
    diam = float(max(np.ptp(xs), np.ptp(ys)) + 1)
    roi = cv2.dilate(comp, np.ones((15, 15), np.uint8))
    ys, xs = np.nonzero(roi)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    a, b, m = ref_p[y0:y1, x0:x1].copy(), tst_p[y0:y1, x0:x1].copy(), roi[y0:y1, x0:x1]
    # 1) ECC (fast, sub-pixel) when the content is nearly unchanged
    try:
        W = np.eye(2, 3, dtype=np.float32)
        cc, W = cv2.findTransformECC(a, b, W, cv2.MOTION_TRANSLATION,
                                     (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6), m, 5)
        if cc > 0.85:
            return float(W[0, 2]), float(W[1, 2]), float(cc), diam, "ecc"
    except cv2.error:
        pass
    # 2) the part moved / changed too much for ECC -> compare where the edge energy sits in the
    #    assembly neighbourhood in golden vs. test photo (same camera + lighting => bias cancels)
    k = max(int(0.35 * diam), 5)
    nb = cv2.dilate(comp, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1)))
    ys, xs = np.nonzero(nb)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    cents = []
    for g in (ref_p, tst_p):
        e = g[y0:y1, x0:x1] * nb[y0:y1, x0:x1]
        e = e * (e > np.percentile(e[nb[y0:y1, x0:x1] > 0], 85))
        yy, xx = np.mgrid[y0:y1, x0:x1]
        cents.append(((xx * e).sum() / e.sum(), (yy * e).sum() / e.sum()))
    return float(cents[1][0] - cents[0][0]), float(cents[1][1] - cents[0][1]), 0.0, diam, "edge-centroid (approx.)"


def check_placement(ref_real, tst_real, mask, ok_ids, host_id, cfg):
    """ok_ids: parts that are PRESENT in BOTH photos.  Returns {part_id: placement dict}."""
    s = cfg.scale
    rp, tp = _grad(ref_real), _grad(tst_real)
    host_area = float((mask == host_id).sum())
    regs = []
    for members, comp in assemblies(mask, ok_ids - {host_id}, host_id, host_area):
        dx, dy, cc, diam, how = _local_shift(rp, tp, comp)
        ys, xs = np.nonzero(comp)
        regs.append(dict(members=members, dx=dx, dy=dy, cc=cc, diam=diam, how=how,
                         centre=(float(xs.mean()), float(ys.mean()))))
    if not regs:
        return {}, (0.0, 0.0)
    gdx, gdy = float(np.median([r["dx"] for r in regs])), float(np.median([r["dy"] for r in regs]))
    out = {}
    for r in regs:
        rdx, rdy = r["dx"] - gdx, r["dy"] - gdy
        mag = float(np.hypot(rdx, rdy))
        tol = max(cfg.disp_tol_min_px, cfg.disp_tol_frac * r["diam"] / s)
        d = dict(shift_px_full=[round(rdx / s, 1), round(rdy / s, 1)], magnitude_px_full=round(mag / s, 1),
                 tolerance_px_full=round(tol, 1), shift_pct_of_diameter=round(100 * mag / r["diam"], 1),
                 assembly=r["members"], method=r["how"], match_score=round(r["cc"], 3),
                 displaced=bool(mag / s > tol), centre=r["centre"], shift_working=[rdx, rdy])
        for pid in r["members"]:
            out[pid] = d
    return out, (gdx / s, gdy / s)
