from dataclasses import dataclass


@dataclass
class Config:
    # ---- working resolution -------------------------------------------------
    scale: float = 0.5               # all maths run at this fraction of full-res (speed)
    out_width: int = 1100            # width of each exported panel (pixels)

    # ---- which parts can be judged -----------------------------------------
    min_visible_px: int = 1000       # (full-res px) smaller => "NOT_VISIBLE" in this camera view

    # ---- host-surface deviation channel (C1) --------------------------------
    host_margin_px: int = 20         # host pixels this far from any other part form the "bare plate" model
    host_sigma_px: int = 40          # smoothing of plate illumination model
    dev_z_thr: float = 2.5           # a pixel is "not bare plate" if its z-score exceeds this
    c1_mid: float = 0.45             # fraction of interior that must deviate from bare plate
    c1_width: float = 0.12
    tex_mid: float = 0.5             # interior/ring texture ratio at which 'mounted' becomes likely
    tex_width: float = 0.2

    # ---- sibling-consensus channel (C2) -------------------------------------
    sib_min_group: int = 3           # need >=3 visible siblings to vote
    sib_area_ratio: float = 0.4      # sibling must have >= this x median area to be comparable
    sib_floor: tuple = (10.0, 1.5, 6.0, 7.0)   # robust-scale floors: L, chroma, L-std, gradient
    c2_mid: float = 1.8
    c2_width: float = 0.35

    # ---- contour-structure channel (C3) -------------------------------------
    c3_mid: float = 1.2
    c3_width: float = 0.4
    edge_search_px: int = 5

    # ---- fusion -------------------------------------------------------------
    w_c1: float = 0.3
    w_c2: float = 0.5
    w_c3: float = 0.2
    present_thr: float = 0.5

    # ---- placement check vs a verified golden photo (Problem-2 prototype) ---
    disp_tol_frac: float = 0.05      # tolerated shift as a fraction of assembly diameter
    disp_tol_min_px: float = 8.0     # ... but never tighter than this (full-res px)
