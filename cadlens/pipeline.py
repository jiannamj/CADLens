import os, json, csv, time
import numpy as np, cv2
from PIL import Image
import matplotlib.pyplot as plt
from .config import Config
from .data import load_rgb, load_mask, load_parts
from .verify import verify, PRESENT, DISPLACED
from .placement import check_placement
from .viz import render_views, render_dashboard


def _save(path, rgb):
    Image.fromarray(rgb).save(path, optimize=True)


def run(cad, mask_path, json_path, real_paths, out_dir, reference=None, cfg=None, log=print):
    cfg = cfg or Config()
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    mask = load_mask(mask_path, cfg.scale)
    parts = load_parts(json_path, mask, cfg.scale)
    cad_img = load_rgb(cad, cfg.scale)

    ref_img = ref_ok = None
    host_id = None
    if reference:
        ref_img = load_rgb(reference, cfg.scale)
        rres, rinfo = verify(ref_img, mask, parts, cfg)
        ref_ok = {i for i, r in rres.items() if r["verdict"] == PRESENT}
        host_id = rinfo["host_id"]
        log(f"[golden] reference photo commissioned: {len(ref_ok)} parts verified present")

    summary = []
    for rp in real_paths:
        name = os.path.splitext(os.path.basename(rp))[0]
        real = load_rgb(rp, cfg.scale)
        results, info = verify(real, mask, parts, cfg)
        placement = None
        if ref_img is not None and os.path.abspath(rp) != os.path.abspath(reference):
            ok = {i for i, r in results.items() if r["verdict"] == PRESENT} & ref_ok
            placement, _ = check_placement(ref_img, real, mask, ok, host_id, cfg)
            for pid, d in placement.items():
                results[pid]["placement"] = {k: v for k, v in d.items() if k not in ("centre", "shift_working")}
                if d["displaced"]:
                    results[pid]["verdict"] = DISPLACED
                    results[pid]["reason"] = (f"present, but ~{d['magnitude_px_full']:.0f} px ({d['shift_pct_of_diameter']:.0f}% of "
                                              f"assembly diameter) away from its golden position (tol {d['tolerance_px_full']:.0f} px)")
        views = render_views(real, cad_img, mask, results, cfg, placement)
        files = {}
        for k, img in views.items():
            fn = f"{name}__{ {'present':'1_present','absent':'2_absent','placement':'3_placement'}[k] }.png"
            _save(os.path.join(out_dir, fn), img); files[k] = fn
        fig = render_dashboard(results, name, cfg, placement)
        fn = f"{name}__4_dashboard.png"
        fig.savefig(os.path.join(out_dir, fn), dpi=110, facecolor=fig.get_facecolor()); plt.close(fig)
        files["dashboard"] = fn

        rows = []
        for pid in sorted(results):
            r = results[pid]
            rows.append(dict(id=pid, name=r["name"], verdict=r["verdict"], presence=r["presence"], visible_px=r["visible_px"],
                             reason=r["reason"], **{k: r["channels"].get(k) for k in ("C1_host_deviation", "C2_sibling_consensus", "C3_contour")}))
        with open(os.path.join(out_dir, f"{name}__parts.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
        clean = json.loads(json.dumps(results, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
        with open(os.path.join(out_dir, f"{name}__result.json"), "w", encoding="utf-8") as f:
            json.dump(clean, f, indent=1)
        cnt = {k: sum(1 for r in results.values() if r["verdict"] == k) for k in ("PRESENT", "ABSENT", "DISPLACED", "NOT_VISIBLE_IN_VIEW")}
        summary.append(dict(name=name, counts=cnt, files=files, results=results, golden=bool(placement is not None)))
        log(f"[{name}] present={cnt['PRESENT']} absent={cnt['ABSENT']} displaced={cnt['DISPLACED']} "
            f"not-visible={cnt['NOT_VISIBLE_IN_VIEW']}   absent ids: {[i for i,r in results.items() if r['verdict']=='ABSENT']}"
            f"   displaced ids: {[i for i,r in results.items() if r['verdict']=='DISPLACED']}")
    log(f"done in {time.time()-t0:.1f}s")
    return summary
