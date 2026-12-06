"""Rendering: CAD|Real side-by-side highlights, ghost outlines for absent parts, dashboard."""
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

GREEN, RED, AMBER, GREY, CYAN = (39, 125, 79), (192, 57, 43), (200, 125, 10), (120, 128, 140), (31, 108, 176)
INK, MUTED, RULE = (30, 36, 48), (105, 113, 126), (214, 219, 226)
VERDICT_COLOR = {"PRESENT": GREEN, "ABSENT": RED, "DISPLACED": AMBER}


def _font(sz):
    for f in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"):
        try:
            return ImageFont.truetype(f, sz)
        except OSError:
            pass
    return ImageFont.load_default()


def _crop_box(mask, margin=0.07):
    ys, xs = np.nonzero(mask > 0)
    h, w = mask.shape
    mx, my = int((xs.max() - xs.min()) * margin), int((ys.max() - ys.min()) * margin)
    return max(xs.min() - mx, 0), max(ys.min() - my, 0), min(xs.max() + mx, w), min(ys.max() + my, h)


def _pole(m):
    """point deepest inside a (possibly ring-shaped) part - for placing the ID tag"""
    dt = cv2.distanceTransform((m > 0).astype(np.uint8), cv2.DIST_L2, 5)
    y, x = np.unravel_index(dt.argmax(), dt.shape)
    return int(x), int(y)


def _dashed(img, cnt, color, th, dash=14, gap=9):
    pts = cnt.reshape(-1, 2)
    on, acc = True, 0
    for i in range(len(pts)):
        a, b = pts[i], pts[(i + 1) % len(pts)]
        acc += np.hypot(*(b - a))
        if on:
            cv2.line(img, tuple(int(v) for v in a), tuple(int(v) for v in b), color, th, cv2.LINE_AA)
        if acc >= (dash if on else gap):
            on, acc = not on, 0


def _paint(base, mask, ids, color, fill=0.30, th=2, dashed=False):
    out = base.copy()
    for pid in ids:
        m = (mask == pid).astype(np.uint8)
        if m.sum() == 0:
            continue
        if not dashed:
            layer = out.copy()
            layer[m > 0] = color
            out = cv2.addWeighted(layer, fill, out, 1 - fill, 0)
        cs, _ = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        for c in cs:
            if dashed:
                _dashed(out, c, color, th)
            else:
                cv2.polylines(out, [c], True, color, th, cv2.LINE_AA)
    return out


def _tags(img, mask, ids, color, text_fn, fs=22):
    pil = Image.fromarray(img)
    dr = ImageDraw.Draw(pil)
    f = _font(fs)
    placed = []
    for pid in ids:
        m = (mask == pid)
        if m.sum() == 0:
            continue
        x, y = _pole(m)
        t = text_fn(pid)
        w = dr.textlength(t, font=f)
        for _ in range(12):                                   # nudge down until it no longer collides
            box = (x - w / 2 - 7, y - fs / 2 - 4, x + w / 2 + 7, y + fs / 2 + 5)
            if not any(not (box[2] < b[0] or box[0] > b[2] or box[3] < b[1] or box[1] > b[3]) for b in placed):
                break
            y += fs + 10
        placed.append(box)
        dr.rounded_rectangle(box, 5, fill=(255, 255, 255), outline=color, width=2)
        dr.text((x - w / 2, y - fs / 2 - 2), t, font=f, fill=color)
    return np.array(pil)


def _banner(img, title, sub, color):
    pil = Image.fromarray(img)
    dr = ImageDraw.Draw(pil)
    dr.rectangle((0, 0, pil.width, 62), fill=(255, 255, 255))
    dr.rectangle((0, 61, pil.width, 62), fill=RULE)
    dr.rectangle((0, 0, 6, 62), fill=color)
    dr.text((20, 8), title, font=_font(24), fill=INK)
    dr.text((20, 37), sub, font=_font(16), fill=MUTED)
    return np.array(pil)


def _lift(cad):
    x = (cad.astype(np.float32) / 255) ** 0.55
    return (np.clip(x * 1.15, 0, 1) * 255).astype(np.uint8)


def _fit(img, w):
    h = int(img.shape[0] * w / img.shape[1])
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)


def _join(L, R, gap=14):
    sep = np.full((L.shape[0], gap, 3), 255, np.uint8)
    out = np.concatenate([L, sep, R], 1)
    return cv2.copyMakeBorder(out, 0, 0, 0, 0, cv2.BORDER_CONSTANT)


def render_views(real, cad, mask, results, cfg, placement=None):
    x0, y0, x1, y1 = _crop_box(mask)
    sl = (slice(y0, y1), slice(x0, x1))
    cad_c, real_c, m_c = _lift(cad)[sl], real[sl], mask[sl]
    W = cfg.out_width
    ids = lambda v: [i for i, r in results.items() if r["verdict"] == v]
    pres, absn, disp = ids("PRESENT"), ids("ABSENT"), ids("DISPLACED")
    n_vis = len(pres) + len(absn) + len(disp)
    n_hid = sum(1 for r in results.values() if r["verdict"] == "NOT_VISIBLE_IN_VIEW")
    short = {i: r["name"] for i, r in results.items()}
    sh = lambda i: (short[i].replace("hex nut style 1 gradeab_iso-7_BRep_1", "hex_head"))
    p_of = lambda i: results[i]["presence"]
    views = {}

    # ---------- 1) PRESENT in CAD and Real
    ok = pres + disp
    host = [i for i in ok if (m_c == i).sum() > 0.25 * (m_c > 0).sum()]      # the big base part: keep its tint light
    rest = [i for i in ok if i not in host]
    L = _paint(_paint(cad_c, m_c, host, GREEN, fill=0.0, th=2), m_c, rest, GREEN, fill=0.35)
    R = _paint(_paint(real_c, m_c, host, GREEN, fill=0.0, th=2), m_c, rest, GREEN, fill=0.22)
    L = _tags(L, m_c, ok, GREEN, lambda i: f"#{i}")
    R = _tags(R, m_c, ok, GREEN, lambda i: f"#{i}")
    L = _banner(_fit(L, W), "CAD model", f"parts that must be present: {n_vis} visible in this view", GREEN)
    R = _banner(_fit(R, W), "Real photo", f"{len(ok)} of {n_vis} verified PRESENT", GREEN)
    views["present"] = _join(L, R)

    # ---------- 2) ABSENT in Real  (ghost outlines)
    L = _paint(cad_c, m_c, pres + disp, GREY, fill=0.10, th=2)
    L = _paint(L, m_c, absn, RED, fill=0.50, th=3)
    R = _paint(real_c, m_c, pres + disp, GREY, fill=0.0, th=2)
    R = _paint(R, m_c, absn, RED, fill=0.0, th=3, dashed=True)
    L = _tags(L, m_c, absn, RED, lambda i: f"#{i} MISSING")
    R = _tags(R, m_c, absn, RED, lambda i: f"#{i} ABSENT")
    cnt = f"{len(absn)} part(s) absent" if absn else "no absent parts"
    L = _banner(_fit(L, W), "CAD model", "expected parts - missing ones in red", RED if absn else GREEN)
    R = _banner(_fit(R, W), "Real photo", f"{cnt}  (dashed red = where the CAD says it must be)", RED if absn else GREEN)
    views["absent"] = _join(L, R)

    # ---------- 3) placement (only when a verified golden photo was supplied)
    if placement:
        R = _paint(real_c, m_c, pres, GREEN, fill=0.0, th=2)
        seen = set()
        for pid, d in placement.items():
            k = tuple(d["assembly"])
            if k in seen:
                continue
            seen.add(k)
            col = AMBER if d["displaced"] else GREEN
            comp = np.isin(m_c, d["assembly"]).astype(np.uint8)
            R = _paint(R, m_c, d["assembly"], col, fill=0.0, th=4 if d["displaced"] else 2)
            if d["displaced"]:
                ys, xs = np.nonzero(comp)
                c = (int(xs.mean()), int(ys.mean()))
                dx, dy = d["shift_working"]
                e = (int(c[0] + dx * 1.0), int(c[1] + dy * 1.0))
                shifted = np.roll(np.roll(comp, int(round(dy)), 0), int(round(dx)), 1)
                cs, _ = cv2.findContours(shifted, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                for cc in cs:
                    _dashed(R, cc, CYAN, 3)
                cv2.arrowedLine(R, c, e, CYAN, 4, cv2.LINE_AA, tipLength=0.25)
        R = _tags(R, m_c, [p for p, d in placement.items() if d["displaced"]], AMBER,
                  lambda i: f"#{i} MOVED {placement[i]['magnitude_px_full']:.0f}px")
        nd = len({tuple(d['assembly']) for d in placement.values() if d['displaced']})
        R = _banner(_fit(R, 2 * W), "Placement check vs. verified golden photo",
                    f"{nd} assembly(ies) displaced beyond tolerance  |  amber = CAD footprint, cyan = measured position", AMBER if nd else GREEN)
        views["placement"] = R
    return views


def render_dashboard(results, name, cfg, placement=None):
    from matplotlib.colors import LinearSegmentedColormap
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": "#c9ced6", "axes.linewidth": 0.8})
    dec = [r for r in results.values() if r["presence"] is not None]
    dec.sort(key=lambda r: (r["verdict"] != "ABSENT", r["verdict"] != "DISPLACED", -r["presence"]))
    hid = [r for r in results.values() if r["presence"] is None]
    n = {k: sum(1 for r in results.values() if r["verdict"] == k) for k in ("PRESENT", "ABSENT", "DISPLACED", "NOT_VISIBLE_IN_VIEW")}
    hexc = lambda t: "#%02x%02x%02x" % t
    short = lambda r: f"#{r['id']}  {r['name'].replace('hex nut style 1 gradeab_iso-7_BRep_1', 'hex_head')}"
    fig = plt.figure(figsize=(14, 8.2), facecolor="white")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1], hspace=0.28, wspace=0.30,
                          left=0.15, right=0.97, top=0.78, bottom=0.20)
    fig.text(0.03, 0.945, f"Part verification  \u2013  {name}", fontsize=17, fontweight="bold", color="#1e2430")
    fig.text(0.03, 0.905, f"{n['PRESENT']} present   \u00b7   {n['ABSENT']} absent   \u00b7   {n['DISPLACED']} displaced"
                          f"   \u00b7   {n['NOT_VISIBLE_IN_VIEW']} not visible from this camera view", fontsize=11.5, color="#69717e")
    fig.add_artist(plt.Line2D([0.03, 0.97], [0.88, 0.88], color="#d6dbe2", lw=1))
    # --- bars
    ax = fig.add_subplot(gs[0, 0])
    y = np.arange(len(dec))[::-1]
    ax.barh(y, [r["presence"] for r in dec], color=[hexc(VERDICT_COLOR[r["verdict"]]) for r in dec], height=0.62)
    ax.axvline(cfg.present_thr, color="#69717e", ls=(0, (4, 3)), lw=1)
    ax.text(cfg.present_thr + 0.01, len(dec) - 0.35, "decision threshold", fontsize=8.5, color="#69717e", va="bottom")
    ax.set_yticks(y); ax.set_yticklabels([short(r) for r in dec], fontsize=9.5, color="#1e2430")
    ax.set_xlim(0, 1.08); ax.set_xticks([0, .25, .5, .75, 1]); ax.tick_params(axis="x", labelsize=9, colors="#69717e", length=3)
    ax.tick_params(axis="y", length=0); ax.xaxis.grid(True, color="#eceff3", lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
    ax.set_title("Fused presence score", fontsize=12, loc="left", color="#1e2430", pad=10)
    for yy, r in zip(y, dec): ax.text(r["presence"] + 0.012, yy, f"{r['presence']:.2f}", fontsize=8.5, color="#3a4252", va="center")
    # --- evidence heatmap
    ax = fig.add_subplot(gs[0, 1])
    chs = ["C1_host_deviation", "C2_sibling_consensus", "C3_contour"]
    M = np.array([[r["channels"].get(c, np.nan) for c in chs] for r in dec], float)
    cmap = LinearSegmentedColormap.from_list("m", ["#e3a59d", "#f3efe4", "#9cc5a8"])
    cmap.set_bad("#f1f3f6")
    ax.imshow(np.ma.masked_invalid(M), cmap=cmap, vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(3)); ax.set_xticklabels(["C1  mounted?", "C2  like siblings?", "C3  outline edges?"], fontsize=9, color="#3a4252")
    ax.xaxis.tick_top(); ax.tick_params(length=0)
    ax.set_yticks(range(len(dec))); ax.set_yticklabels([f"#{r['id']}" for r in dec], fontsize=9, color="#1e2430")
    for i in range(M.shape[0]):
        for j in range(3):
            ax.text(j, i, "\u2013" if np.isnan(M[i, j]) else f"{M[i, j]:.2f}", ha="center", va="center", fontsize=8.5,
                    color="#9aa1ad" if np.isnan(M[i, j]) else "#1e2430")
    ax.set_xticks(np.arange(-.5, 3, 1), minor=True); ax.set_yticks(np.arange(-.5, len(dec), 1), minor=True)
    ax.grid(which="minor", color="white", lw=1.6); ax.tick_params(which="minor", length=0)
    for s in ax.spines.values(): s.set_visible(False)
    ax.set_title("Evidence per channel (green supports presence)", fontsize=12, loc="left", color="#1e2430", pad=30)
    # --- notes (figure-level text so labels line up with the title)
    bad = [r for r in dec if r["verdict"] != "PRESENT"]
    lines = [f"{short(r)}:  {r['verdict'].lower()}  \u2013  {r['reason']}" for r in bad] or ["none \u2013 every visible part verified present"]
    yy = 0.135
    fig.text(0.03, yy, "Flagged", fontsize=10.5, fontweight="bold", color="#1e2430", va="top")
    for k, t in enumerate(lines):
        fig.text(0.115, yy - 0.032 * k, t, fontsize=9.5, color="#3a4252", va="top")
    yy -= 0.032 * len(lines) + 0.03
    fig.text(0.03, yy, "Not judged", fontsize=10.5, fontweight="bold", color="#1e2430", va="top")
    fig.text(0.115, yy, ("no usable area in the CAD mask for this view: " + ", ".join(f"#{r['id']}" for r in hid)) if hid else "none",
             fontsize=9.5, color="#3a4252", va="top")
    if placement is not None:
        fig.text(0.97, 0.012, "Displacement is measured against a verified reference photo.", fontsize=8, color="#8a92a0", ha="right")
    return fig
