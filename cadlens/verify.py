"""Fusion of evidence channels into per-part verdicts + displacement estimation."""
import numpy as np, cv2
from .evidence import HostModel, sibling_groups, sibling_scores, contour_support, host_noise_level

PRESENT, ABSENT, DISPLACED, NOT_VISIBLE = "PRESENT", "ABSENT", "DISPLACED", "NOT_VISIBLE_IN_VIEW"



def _geo_mean(vals, wts):
    vals = np.clip(np.array(vals, float), 1e-3, 1.0)
    wts = np.array(wts, float)
    return float(np.exp((wts * np.log(vals)).sum() / wts.sum()))


def verify(real, mask, parts, cfg):
    s = cfg.scale
    by_id = {p.id: p for p in parts}
    visible = [p for p in parts if p.visible_px >= cfg.min_visible_px]
    host_id = max(parts, key=lambda p: p.visible_px).id
    model = HostModel(real, mask, host_id, cfg)
    groups = sibling_groups(parts, cfg)
    sib = sibling_scores(model, mask, groups, cfg)
    hn = host_noise_level(model, mask, host_id, cfg)

    results = {}
    for p in parts:
        r = dict(id=p.id, name=p.name, visible_px=p.visible_px, verdict=NOT_VISIBLE,
                 presence=None, channels={}, evidence={}, reason="")
        if p.visible_px < cfg.min_visible_px:
            if p.visible_px == 0:
                r["reason"] = "not visible from this camera view (0 px in the CAD mask) - cannot be judged"
            else:
                r["reason"] = ("only a sliver is visible in the CAD mask (%d px) - too small to judge reliably"
                               % p.visible_px)
            results[p.id] = r
            continue
        c3, e3 = contour_support(model.gray, mask, p.id, hn, cfg)
        r["evidence"].update(e3)
        r["channels"]["C3_contour"] = round(c3, 3)
        if p.id == host_id:
            P = c3                                    # the host itself: only its silhouette can be tested
            r["reason_ok"] = "silhouette has edge support"
        else:
            c1, e1 = model.score(mask, p.id, host_id)
            r["channels"]["C1_host_deviation"] = round(c1, 3)
            r["evidence"].update(e1)
            if p.id in sib:
                c2, e2 = sib[p.id]
                r["channels"]["C2_sibling_consensus"] = round(c2, 3)
                r["evidence"].update(e2)
                P = _geo_mean([c1, c2, c3], [cfg.w_c1, cfg.w_c2, cfg.w_c3])
            else:
                P = _geo_mean([c1, c3], [cfg.w_c1 + cfg.w_c2 * 0.5, cfg.w_c3 + cfg.w_c2 * 0.5])
        r["presence"] = round(float(P), 3)
        ok = P >= cfg.present_thr
        r["verdict"] = PRESENT if ok else ABSENT
        if not ok:
            ch = r["channels"]
            worst = min(ch, key=ch.get)
            if max(ch.values()) < 0.2:
                r["reason"] = "no evidence on any channel - nothing is mounted at the expected location"
                results[p.id] = r
                continue
            why = {"C1_host_deviation": "region looks like bare host surface (nothing mounted there)",
                   "C2_sibling_consensus": "appearance inconsistent with the other instances of this part family",
                   "C3_contour": "no edge structure along the expected CAD outline"}[worst]
            r["reason"] = why
        results[p.id] = r

    return results, dict(host_id=host_id, host_noise=hn, model=model)
