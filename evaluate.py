#!/usr/bin/env python3
"""Scores outputs/*__result.json against data/ground_truth.json  ->  outputs/evaluation.md"""
import json, os, glob
HERE = os.path.dirname(os.path.abspath(__file__))
gt = json.load(open(os.path.join(HERE, "data", "ground_truth.json")))
out = os.path.join(HERE, "outputs")
rows, tp = [], dict(abs_tp=0, abs_fp=0, abs_fn=0, dis_tp=0, dis_fp=0, dis_fn=0, ok=0, n=0)
for name, g in gt.items():
    if name.startswith("_"): continue
    p = os.path.join(out, f"{name}__result.json")
    if not os.path.exists(p): continue
    res = json.load(open(p))
    judged = {int(i): r for i, r in res.items() if r["verdict"] != "NOT_VISIBLE_IN_VIEW"}
    pa = {i for i, r in judged.items() if r["verdict"] == "ABSENT"}
    pd = {i for i, r in judged.items() if r["verdict"] == "DISPLACED"}
    ga, gd = set(g["absent"]), set(g["displaced"])
    tp["abs_tp"] += len(pa & ga); tp["abs_fp"] += len(pa - ga); tp["abs_fn"] += len(ga - pa)
    tp["dis_tp"] += len(pd & gd); tp["dis_fp"] += len(pd - gd); tp["dis_fn"] += len(gd - pd)
    correct = sum(1 for i, r in judged.items() if (r["verdict"] == "ABSENT") == (i in ga))
    tp["ok"] += correct; tp["n"] += len(judged)
    rows.append(f"| {name} | {len(judged)} | {sorted(ga) or '-'} | {sorted(pa) or '-'} | {sorted(gd) or '-'} | {sorted(pd) or '-'} | {correct}/{len(judged)} |")
f1 = lambda a, b, c: (2 * a / (2 * a + b + c)) if (2 * a + b + c) else 1.0
md = ["# Evaluation on the bundled data", "",
      "| image | parts judged | GT absent | predicted absent | GT displaced | predicted displaced | presence accuracy |",
      "|---|---|---|---|---|---|---|", *rows, "",
      f"**Presence (absent vs. present) accuracy:** {tp['ok']}/{tp['n']} = {100*tp['ok']/max(tp['n'],1):.1f}%  ",
      f"**Absent-part F1:** {f1(tp['abs_tp'],tp['abs_fp'],tp['abs_fn']):.2f}  (TP {tp['abs_tp']}, FP {tp['abs_fp']}, FN {tp['abs_fn']})  ",
      f"**Displaced-assembly F1 (needs golden photo):** {f1(tp['dis_tp'],tp['dis_fp'],tp['dis_fn']):.2f}  (TP {tp['dis_tp']}, FP {tp['dis_fp']}, FN {tp['dis_fn']})", "",
      "_Caveat: 4 images, thresholds hand-set on the original photo - this is a feasibility demo, not a benchmark._"]
open(os.path.join(out, "evaluation.md"), "w").write("\n".join(md))
print("\n".join(md))
