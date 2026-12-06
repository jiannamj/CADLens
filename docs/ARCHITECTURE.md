# Problem 2 - architecture for location + dimension verification

![architecture](architecture.png)

## Principle
**Never compare CAD pixels with photo pixels.** Colour, texture and lighting differ completely. Use the CAD only for
*geometry and identity* (instance-ID mask, depth, edges) and let measurements come from the photo.

## Stages
| # | Stage | What it does | Status |
|---|-------|--------------|--------|
| 0 | Inputs | CAD/STEP, part list, calibrated camera(s), optional depth, CAD revision + GD&T tolerances | given / to define |
| 1 | CAD -> image pose | 6-DoF pose of the assembly (silhouette+edge render-and-compare, PnP on bolt-head keypoints/fiducials, ICP with depth). The supplied mask is already well registered; production needs this stage per frame | proposed |
| 2 | ID-buffer render | instance mask (given), depth, normals, edges; visibility per part incl. self-occlusion | mask given |
| 3 | **Presence** | C1/C2/C3 evidence fused; parts not visible in the view are reported `NOT_VISIBLE_IN_VIEW` | **implemented** |
| 4 | **Location** | per-assembly local registration; global pose error removed with the median over assemblies; residual vs tolerance band | **prototype** (vs golden photo) |
| 5 | Dimensions | metric scale (calibration + depth/2nd view); sub-pixel ellipse / hexagon / slot fits; compare to CAD nominal +- tolerance | proposed |
| 6 | Decision + audit | PASS / FAIL / REVIEW per part, uncertainty-aware, evidence images + JSON to MES/QMS, CAD-revision stamp | partly (report + JSON) |
| A | Synthetic data loop | render CAD with domain randomisation + injected defects (missing / shifted / wrong-size) -> train per-part verifier | proposed |
| B | Learned verifier | replaces hand-set thresholds, same output contract (P + channel scores) | proposed |
| C | Operations | edge GPU, lighting control, drift monitoring, review queue -> active learning, version pinning | proposed |

## Location (stage 4) - how it is done and why
* CAD-vs-photo registration noise in this dataset is **larger than a small displacement** (measured: edge registration of
  *unmodified* assemblies against the CAD scattered by tens of pixels). Judging absolute CAD position would raise false alarms.
* Therefore the prototype registers **locally against a verified golden photo** (ECC when content is unchanged, edge-centroid
  fallback when the part moved), one *mounting assembly* (washer + bolt head) at a time, after removing the global shift
  (median over assemblies). Unchanged assemblies register to exactly 0 px; the moved bolt in Test 2 is flagged.
* Production: replace the golden photo by CAD-render-based local 6-DoF refinement once stage 1 provides a calibrated pose.

## Dimensions (stage 5) - error budget
* In-plane: sub-pixel feasible; absolute accuracy must be measured on the real rig (camera distance, lens, calibration).
* Depth axis (bolt protrusion, flatness): **not observable from one RGB view** -> second camera, ToF/laser line or fixture.
* Small parts (M8 nuts are ~60-80 px at half-res) need a zoom stage ("wide -> macro").
* Dimension tests compare *fitted primitives* (ellipse -> washer OD, hexagon -> across-flats, slot -> length/pitch) to CAD
  nominal, with the tolerance taken from the GD&T table, never from a global constant.

## Failure modes handled by design
| risk | mitigation |
|------|------------|
| part hidden in this view | decided from the CAD mask (`min_visible_px`) -> `NOT_VISIBLE_IN_VIEW`, never "absent" |
| shadow / low contrast washer | C1 uses colour **and** texture-vs-ring; geometric-mean fusion |
| damaged / painted-over / wrong part | C2 sibling consensus (outlier among identical parts) |
| camera nudge | global shift removed with median of assemblies |
| CAD revision drift | stamp CAD revision + threshold set in every report |
