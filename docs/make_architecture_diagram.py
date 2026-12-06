import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
BG, CARD, INK, MUT = "#ffffff", "#f6f7f9", "#1e2430", "#69717e"
fig, ax = plt.subplots(figsize=(17, 9.6), facecolor=BG); ax.set_facecolor(BG); ax.set_xlim(0, 100); ax.set_ylim(0, 60); ax.axis("off")
def box(x, y, w, h, title, body, col, done=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2", fc=CARD, ec=col, lw=2.0 if done else 1.2))
    ax.text(x + 1, y + h - 1.4, title, color=col, fontsize=11.5, fontweight="bold", va="top")
    ax.text(x + 1, y + h - 4.1, body, color=INK, fontsize=8.6, va="top", linespacing=1.35)
def arrow(x1, y1, x2, y2, c=MUT):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=16, color=c, lw=1.6))
G, A, B, P, R = "#277d4f", "#c87d0a", "#2b6cb0", "#6b4fa0", "#b03a2e"
ax.text(1, 58.3, "CADLens - Problem 2 architecture: presence  ->  location  ->  dimensions", color="#1e2430", fontsize=18, fontweight="bold")
ax.text(1, 55.8, "green = implemented in this repo   |   amber = prototype (golden-photo placement)   |   blue/purple = proposed", color=MUT, fontsize=10)
box(1, 38, 17, 15, "0  INPUTS", "CAD / STEP + part list\nCalibrated camera(s)\n(intrinsics, fixed rig)\nOptional depth: stereo,\nToF or laser line\nCAD revision + GD&T\ntolerance table", B)
box(21, 38, 18, 15, "1  CAD -> IMAGE POSE", "Estimate 6-DoF of the whole\nassembly: silhouette + edge\nrender-and-compare, PnP on\nfiducials / bolt-head keypoints\nRefine with ICP if depth exists\nOutput: pose + residual", B)
box(42, 38, 18, 15, "2  RENDER ID-BUFFERS", "Render at that pose:\ninstance-ID mask (given),\ndepth, normals, edge map\n'which pixels belong to which\npart' + self-occlusion\n= visibility per part", G, True)
box(63, 38, 17, 15, "3  PRESENCE", "C1 mounted vs. bare plate\nC2 sibling consensus\nC3 contour support\nGeometric-mean fusion;\nOccluded parts -> NOT_VISIBLE\n(never a false 'absent')", G, True)
box(82, 38, 17, 15, "4  LOCATION", "Per-assembly local registration\nvs. CAD render (6-DoF edge LM)\nand / or vs. golden photo (ECC)\nRemove global pose error with\nmedian of assemblies; compare\nresidual to GD&T band", A, True)
box(63, 17, 17, 17, "5  DIMENSIONS", "Metric scale from calibration\n+ depth / 2nd view\nSub-pixel edge fits:\nellipse -> washer OD,\nhex -> across-flats,\nslot length / pitch\nvs. CAD nominal +- tol", P)
box(82, 17, 17, 17, "6  DECISION + AUDIT", "Rule engine per part:\nPASS / FAIL / REVIEW\nUncertainty-aware (REVIEW if\nevidence conflicts)\nEvidence images + JSON\nto MES / QMS; CAD-rev stamp", R)
box(1, 17, 17, 17, "A  SYNTHETIC DATA LOOP", "Render CAD with domain\nrandomisation + inject defects\n(missing / shifted / wrong-size\n- exactly the test images here)\n-> train per-part verifier\n(DINOv2 / SAM crop features)", P)
box(21, 17, 18, 17, "B  LEARNED VERIFIER", "Replaces hand-set thresholds in\nC1-C3 once >~1k labelled crops\nexist; keeps the same outputs\n(P, channel scores) so the report\nand rules do not change.\nCalibrated confidence", P)
box(42, 17, 18, 17, "C  OPERATIONS", "Edge GPU, < 2 s / frame\nLighting + fixture control\nDrift monitor (score histograms)\nHuman-in-the-loop review queue\n-> active learning\nVersioned CAD <-> model <-> thresholds", MUT)
for x1, x2 in ((18, 21), (39, 42), (60, 63), (80, 82)): arrow(x1 + 0.3, 45.5, x2 - 0.3, 45.5)
arrow(90, 38, 90, 34.3); arrow(80.3, 25.5, 82, 25.5); arrow(71.5, 38, 71.5, 34.3)
arrow(39, 25.5, 42, 25.5); arrow(18, 25.5, 21, 25.5); arrow(30, 34, 30, 38, P)
ax.text(1, 12.5, "Error budget (why single-RGB is not enough for dimensions):", color="#1e2430", fontsize=11, fontweight="bold")
ax.text(1, 9.6, "- In-plane position: sub-pixel is feasible (illustrative: 4032 px over a ~30 cm field ~ 0.075 mm/px) - real accuracy must be measured on YOUR rig.\n"
                "- Depth axis (bolt protrusion, plate flatness): a single view cannot separate scale from distance  ->  needs a 2nd camera, ToF/laser line or a known fixture.\n"
                "- Global pose error dominates: estimate it from all parts jointly and judge each part on its RESIDUAL (this is what the prototype already does).\n"
                "- Dimensions on tiny parts (M8 nut: 60-80 px) need a closer camera / crop-level macro view; plan a 2-stage 'wide -> zoom' acquisition.", color=INK, fontsize=9.2, va="top", linespacing=1.5)
fig.savefig("docs/architecture.png", dpi=120, facecolor=BG, bbox_inches="tight")
