#!/usr/bin/env python3
"""CADLens - one command:  python run.py            (runs the bundled demo on data/)
   custom:  python run.py --cad X_CAD.png --mask X_Mask.png --json X.json --real a.png b.png [--reference golden.png]"""
import argparse, glob, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cadlens.config import Config
from cadlens.pipeline import run
from cadlens.report import build

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    d = os.path.join(HERE, "data")
    ap = argparse.ArgumentParser()
    ap.add_argument("--cad", default=os.path.join(d, "FG_00.png"))
    ap.add_argument("--mask", default=os.path.join(d, "Mask_00_00.png"))
    ap.add_argument("--json", default=os.path.join(d, "0000.json"))
    ap.add_argument("--real", nargs="+", default=[os.path.join(d, n) for n in
                    ("BG_00.png", "BG_00_TestImage.png", "BG_00_TestImage2.png", "BG_00_TestImage3.png")])
    ap.add_argument("--reference", default=os.path.join(d, "BG_00.png"),
                    help="verified golden photo for the placement check (pass '' to disable)")
    ap.add_argument("--out", default=os.path.join(HERE, "outputs"))
    ap.add_argument("--scale", type=float, default=0.5, help="working resolution (0.5 = half; 1.0 = full, slower)")
    a = ap.parse_args()
    cfg = Config(scale=a.scale)
    summ = run(a.cad, a.mask, a.json, a.real, a.out, reference=a.reference or None, cfg=cfg)
    print("report ->", build(summ, a.out))


if __name__ == "__main__":
    main()
