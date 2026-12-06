import os, html

CSS = """
:root{--bg:#ffffff;--ink:#1e2430;--mut:#69717e;--rule:#d6dbe2;--g:#277d4f;--r:#c0392b;--a:#c87d0a;--x:#8a92a0}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.55 -apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif}
.wrap{max-width:1180px;margin:auto;padding:36px 28px 60px}
h1{font-size:26px;margin:0 0 6px;font-weight:700}h2{margin:44px 0 12px;font-size:19px;padding-bottom:6px;border-bottom:1px solid var(--rule)}
.sub{color:var(--mut);max-width:820px}.cards{display:flex;gap:28px;margin:12px 0 4px;flex-wrap:wrap}
.card{color:var(--mut);font-size:13px}.card b{font-size:26px;display:inline-block;margin-right:6px;font-weight:700}
.g{color:var(--g)}.r{color:var(--r)}.a{color:var(--a)}.x{color:var(--x)}
img{max-width:100%;border:1px solid var(--rule);display:block;margin:14px 0}
table{border-collapse:collapse;width:100%;font-size:13px}
th,td{padding:6px 10px;text-align:left;border-bottom:1px solid #e6e9ee;vertical-align:top}th{color:var(--mut);font-weight:600;border-bottom:1px solid var(--rule)}
.badge{padding:1px 8px;border-radius:3px;font-weight:600;font-size:11.5px;border:1px solid}
.b-PRESENT{color:var(--g);border-color:#b9d8c7}.b-ABSENT{color:var(--r);border-color:#e6bcb6}
.b-DISPLACED{color:var(--a);border-color:#e8d1a4}.b-NOT_VISIBLE_IN_VIEW{color:var(--x);border-color:#d9dde3}
details{margin:12px 0}summary{cursor:pointer;color:var(--mut)}
"""


def build(summary, out_dir, title="CADLens - part verification report"):
    h = [f"<!doctype html><meta charset=utf-8><title>{title}</title><style>{CSS}</style><div class=wrap>",
         f"<h1>{title}</h1><div class=sub>CAD mask tells <i>where</i> each part must be; three appearance-agnostic evidence "
         "channels decide <i>whether</i> it is there. No training data, no texture matching between CAD and photo.</div>"]
    for s in summary:
        c = s["counts"]
        h.append(f"<h2>{html.escape(s['name'])}</h2><div class=cards>"
                 f"<div class=card><b class=g>{c['PRESENT']}</b>present</div>"
                 f"<div class=card><b class=r>{c['ABSENT']}</b>absent</div>"
                 f"<div class=card><b class=a>{c['DISPLACED']}</b>displaced</div>"
                 f"<div class=card><b class=x>{c['NOT_VISIBLE_IN_VIEW']}</b>not visible in view</div></div>")
        for k in ("present", "absent", "placement", "dashboard"):
            if k in s["files"]:
                h.append(f"<img src='{s['files'][k]}' alt='{k}'>")
        h.append("<details open><summary>per-part table</summary><table><tr><th>ID<th>Part<th>Verdict<th>P<th>C1<th>C2<th>C3<th>Reason</tr>")
        for pid in sorted(s["results"]):
            r = s["results"][pid]
            f = lambda v: "-" if v is None else f"{v:.2f}"
            h.append(f"<tr><td>{pid}<td>{html.escape(r['name'])}<td><span class='badge b-{r['verdict']}'>{r['verdict']}</span>"
                     f"<td>{f(r['presence'])}<td>{f(r['channels'].get('C1_host_deviation'))}<td>{f(r['channels'].get('C2_sibling_consensus'))}"
                     f"<td>{f(r['channels'].get('C3_contour'))}<td>{html.escape(r['reason'])}</tr>")
        h.append("</table></details>")
    h.append("</div>")
    p = os.path.join(out_dir, "report.html")
    open(p, "w", encoding="utf-8").write("".join(h))
    return p
