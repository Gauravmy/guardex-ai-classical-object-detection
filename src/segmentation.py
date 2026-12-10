"""
Segmentation: find fruit regions and separate touching fruits.

1. preprocess      resize to a fixed working size, blur, gray-world white balance
                   computed on the background border (removes the light's colour cast)
2. background      robust Lab statistics (median, MAD) of a border band -> per-pixel
                   distance to "background" in robust sigmas. L* is down-weighted, so
                   shadows (darker, same chroma) stay background. Works for plain,
                   textured (wood) and dark backgrounds because the spread is measured.
3. threshold       Otsu on the distance map, never below `min_threshold` sigmas
4. morphology      open (specks, stems) -> close (gaps) -> fill holes (highlights)
5. separation      distance transform -> local maxima = fruit centres (markers)
                   -> marker-controlled watershed -> merge parts that are not separated
                   by a real "neck" (unless their colours differ clearly)
Nothing here knows how many fruits there are.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


def odd(v: float, minimum: int = 3) -> int:
    v = max(minimum, int(round(v)))
    return v if v % 2 else v + 1


@dataclass
class SegmentationResult:
    image: np.ndarray                  # preprocessed BGR (processing resolution)
    scale: float                       # processing px per original px
    distance: np.ndarray               # background distance map (robust sigmas)
    threshold: float
    raw_mask: np.ndarray               # after threshold
    mask: np.ndarray                   # after morphology + hole filling
    dist_transform: np.ndarray
    markers: np.ndarray                # marker image (int32)
    labels: np.ndarray                 # final region labels (0 = background)
    r_ref: float                       # estimated fruit radius (px, processing res)
    info: dict = field(default_factory=dict)


def border_mask(h: int, w: int, frac: float) -> np.ndarray:
    b = max(2, int(round(frac * min(h, w))))
    m = np.zeros((h, w), bool)
    m[:b, :] = m[-b:, :] = True
    m[:, :b] = m[:, -b:] = True
    return m


def preprocess(img: np.ndarray, cfg: dict) -> tuple[np.ndarray, float]:
    p = cfg["preprocess"]
    h, w = img.shape[:2]
    s = min(1.0, float(p["max_side"]) / max(h, w))
    out = cv2.resize(img, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA) if s < 1 else img.copy()
    k = odd(p.get("blur_ksize", 5))
    out = cv2.GaussianBlur(out, (k, k), 0)
    if p.get("white_balance", True):
        bm = border_mask(*out.shape[:2], cfg["segmentation"]["border_frac"])
        means = out[bm].reshape(-1, 3).astype(np.float32).mean(axis=0)
        lab_b = cv2.cvtColor(means.reshape(1, 1, 3).astype(np.uint8), cv2.COLOR_BGR2LAB)[0, 0].astype(float)
        chroma = float(np.hypot(lab_b[1] - 128, lab_b[2] - 128))
        # gray-world is only valid if the border (table) is roughly neutral; a coloured cloth would
        # otherwise tint the whole image. Gains are capped as well.
        if chroma <= p.get("wb_max_border_chroma", 15):
            gain = np.clip(means.mean() / np.maximum(means, 1.0), *p.get("wb_gain_limits", [0.8, 1.25]))
            out = np.clip(out.astype(np.float32) * gain[None, None, :], 0, 255).astype(np.uint8)
    return out, s


def _features(img: np.ndarray):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    f = img.astype(np.float32) + 1.0
    rg = f[..., 1:] / f.sum(axis=2, keepdims=True)           # rg-chromaticity: (g, r) fractions
    return lab, rg


def mode_distance(lab: np.ndarray, rg: np.ndarray, sample: np.ndarray, cfg: dict) -> np.ndarray:
    """Per-pixel distance (robust sigmas) to one background colour mode estimated from `sample` pixels."""
    sc = cfg["segmentation"]
    px = lab[sample]
    med = np.median(px, axis=0)
    mad = np.median(np.abs(px - med), axis=0) * 1.4826
    sig = np.array([max(mad[0], sc["min_sigma_L"]), max(mad[1], sc["min_sigma_ab"]), max(mad[2], sc["min_sigma_ab"])])
    z = (lab - med) / sig
    wl = float(sc["lightness_weight"])
    d_lab = np.sqrt((wl * z[..., 0]) ** 2 + z[..., 1] ** 2 + z[..., 2] ** 2)
    # rg-chromaticity (colour with brightness divided out): a shadow on the table keeps the table's
    # chromaticity, the shaded side of a fruit keeps the fruit's -> recovers dark fruit limbs
    cmed = np.median(rg[sample], axis=0)
    cmad = np.maximum(np.median(np.abs(rg[sample] - cmed), axis=0) * 1.4826, sc["min_sigma_chromaticity"])
    d_chr = np.sqrt((((rg - cmed) / cmad) ** 2).sum(axis=2)) * float(sc["chromaticity_weight"])
    return np.maximum(d_lab, d_chr)


def background_distance(img: np.ndarray, cfg: dict) -> np.ndarray:
    """Distance to the background model estimated from the image border only (first iteration)."""
    lab, rg = _features(img)
    return mode_distance(lab, rg, border_mask(*img.shape[:2], cfg["segmentation"]["border_frac"]), cfg)


def fill_holes(mask: np.ndarray) -> np.ndarray:
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(mask)
    cv2.drawContours(out, cnts, -1, 255, -1)
    return out


def threshold_and_clean(dist: np.ndarray, cfg: dict, fill=True):
    sc = cfg["segmentation"]
    d8 = np.clip(dist * 4.0, 0, 255).astype(np.uint8)      # 1 unit = 0.25 sigma
    otsu, _ = cv2.threshold(d8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thr = max(float(sc["min_threshold"]), otsu / 4.0)
    # hysteresis: Otsu gives confident seeds; a region grows into connected pixels above a lower
    # threshold (shaded fruit sides), while isolated weak pixels (cloth texture, shadows) are dropped
    low = max(float(sc["min_threshold"]), float(sc["hysteresis_low_rel"]) * thr)
    strong = dist > thr
    n, lab = cv2.connectedComponents((dist > low).astype(np.uint8), connectivity=8)
    keep = np.zeros(n, bool)
    keep[np.unique(lab[strong])] = True
    keep[0] = False
    raw = (keep[lab] * 255).astype(np.uint8)
    diag = float(np.hypot(*dist.shape[:2]))
    ko = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (odd(sc["open_frac"] * diag),) * 2)
    kc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (odd(sc["close_frac"] * diag),) * 2)
    m = cv2.morphologyEx(raw, cv2.MORPH_OPEN, ko)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kc)
    if fill:
        m = fill_holes(m)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)       # drop tiny blobs
    keep = np.zeros(n, bool)
    keep[1:] = st[1:, cv2.CC_STAT_AREA] >= sc["min_area_frac"] * m.size
    return thr, raw, (keep[lab] * 255).astype(np.uint8)


def surface_samples(img: np.ndarray, lab: np.ndarray, mask: np.ndarray, cfg: dict) -> list:
    """Support surfaces (plate, board, bowl, cloth) inside the foreground.

    A connected foreground region larger than `surface_area_frac` of the image is far bigger than one
    fruit can be, so it must be a surface the fruits lie on. Its colour is learned the same way the table
    colour is learned from the image border: from a band along the region's own outer edge (fruits rest
    inside a plate, not on its rim). Returns (rim band sample, filled surface region) per surface.
    """
    sc = cfg["segmentation"]
    n, cc, st, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    diag = float(np.hypot(*mask.shape[:2]))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (odd(sc["surface_band_frac"] * diag),) * 2)
    out = []
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] < sc["surface_area_frac"] * mask.size:
            continue
        comp = (cc == i).astype(np.uint8)
        solid = fill_holes(comp * 255)                     # outline of the whole surface
        band = (solid > 0) & (cv2.erode(solid, k) == 0) & (comp > 0)
        if band.sum() > 500:
            out.append((band, solid > 0))
    return out


def foreground_mask(img: np.ndarray, cfg: dict):
    """Background = image border + any support surfaces found inside the foreground (iterated)."""
    sc = cfg["segmentation"]
    lab, rg = _features(img)
    samples = [border_mask(*img.shape[:2], sc["border_frac"])]
    dist = mode_distance(lab, rg, samples[0], cfg)
    surfaces = 0
    rejected = set()
    mask_size = dist.size
    for _ in range(int(sc["max_surface_modes"])):
        thr, _, m_open = threshold_and_clean(dist, cfg, fill=False)
        added = False
        for smp, region in surface_samples(img, lab, m_open, cfg):
            key = int(np.flatnonzero(smp.ravel())[0])
            if key in rejected:
                continue
            dx = mode_distance(lab, rg, smp, cfg)
            d_new = np.minimum(dist, dx)
            thr_new, raw_new, _ = threshold_and_clean(d_new, cfg, fill=False)
            before = (dist > thr) & region
            after = (raw_new > 0) & region
            removed = 1.0 - after.sum() / max(1, before.sum())
            # a real surface: most of the region becomes background and at least one object-sized blob
            # remains strictly INSIDE it (not touching its outer rim) - fruits lie on a plate, away from its
            # edge. A cluster of touching fruits fails: the remaining fruits always reach its outline.
            n_c, cc, st_c, _ = cv2.connectedComponentsWithStats(after.astype(np.uint8), connectivity=8)
            rim_ids = set(np.unique(cc[smp & after]).tolist())
            inside = [i for i in range(1, n_c) if i not in rim_ids
                      and st_c[i, cv2.CC_STAT_AREA] >= sc["surface_min_object_frac"] * mask_size]
            if removed >= sc["surface_min_removed"] and inside:
                dist = d_new
                surfaces += 1
                added = True
            else:
                rejected.add(key)
        if not added:
            break
    thr, raw, m = threshold_and_clean(dist, cfg, fill=True)
    return dist, thr, raw, m, surfaces


def estimate_radius(mask: np.ndarray, dt: np.ndarray) -> float:
    """Typical fruit radius from the data: the inscribed radius (distance-transform peak) of the
    regions that do not touch the image border (cloth / table remnants usually do), preferring compact
    (convex) ones. Falls back to all regions."""
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    H, W = mask.shape
    compact, inside, every = [], [], []
    for i in range(1, n):
        x, y, w, h = st[i, :4]
        r = float(dt[lab == i].max())
        if r < 3:
            continue
        every.append(r)
        if x <= 1 or y <= 1 or x + w >= W - 1 or y + h >= H - 1:
            continue
        inside.append(r)
        comp = (lab == i).astype(np.uint8)
        cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        c = max(cnts, key=cv2.contourArea)
        hull = cv2.contourArea(cv2.convexHull(c))
        if hull > 0 and cv2.contourArea(c) / hull > 0.95:
            compact.append(r)
    vals = compact if len(compact) >= 2 else (inside if inside else every)
    return float(np.median(vals)) if vals else 0.0


def flood_watershed(dt: np.ndarray, mask: np.ndarray, markers: np.ndarray, step: float | None = None) -> np.ndarray:
    """Marker-controlled watershed on the distance transform, by immersion.

    The "water level" goes down from the highest distance value to 0; at every level each marker's basin
    grows (by repeated 3x3 dilation) into newly submerged mask pixels it touches. Basins meet at the
    necks between fruits. (cv2.watershed is not used because it floods by local colour gradient of a
    3-channel image, which does not follow the distance-transform relief.)
    Returns int32 labels: 0 = background, k = marker k.
    """
    lab = markers.astype(np.float32)
    lab[mask == 0] = 0
    if step is None:                     # ~60 water levels whatever the object size
        step = max(1.0, float(dt.max()) / 60.0)
    k3 = np.ones((3, 3), np.uint8)
    for level in np.arange(float(dt.max()), -step, -step):
        allowed = (mask > 0) & (dt >= level)
        for _ in range(200):
            grown = cv2.dilate(lab, k3)
            new = allowed & (lab == 0) & (grown > 0)
            if not new.any():
                break
            lab[new] = grown[new]
    out = lab.astype(np.int32)
    return out


def edge_barrier(img: np.ndarray, mask: np.ndarray, cfg: dict) -> np.ndarray:
    """Strong colour/intensity edges INSIDE the fruit mask.

    Where two fruits touch, the outline of the front fruit is a sharp step in colour and shading, while
    the inside of a fruit is smooth. Edges stronger than a high percentile of the gradient inside the mask
    become barriers for the distance transform, so touching fruits get separate distance peaks even when
    their silhouettes overlap so much that no "neck" is left. Weak texture edges (apple streaks) stay
    below the percentile, and short false cuts are undone by the neck-based merging afterwards.
    """
    sp = cfg["separation"]
    if not sp.get("edge_barriers", True) or not mask.any():
        return np.zeros(mask.shape, bool)
    lab = cv2.cvtColor(cv2.GaussianBlur(img, (0, 0), sp["edge_blur"]), cv2.COLOR_BGR2LAB).astype(np.float32)
    g2 = np.zeros(mask.shape, np.float32)
    for c, w in zip(range(3), sp["edge_channel_weights"]):
        gx = cv2.Sobel(lab[..., c], cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(lab[..., c], cv2.CV_32F, 0, 1, ksize=3)
        g2 += (w * w) * (gx * gx + gy * gy)
    g = np.sqrt(g2)
    inner = cv2.erode(mask, np.ones((7, 7), np.uint8)) > 0     # ignore the outer silhouette itself
    if inner.sum() < 100:
        return np.zeros(mask.shape, bool)
    thr = max(float(sp["edge_min"]), float(np.percentile(g[inner], sp["edge_percentile"])))
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    spec = ((hsv[..., 2] > 235) & (hsv[..., 1] < 90)).astype(np.uint8)      # specular highlights
    spec = cv2.dilate(spec, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (odd(sp["edge_spec_margin_frac"] * float(np.hypot(*mask.shape[:2]))),) * 2)) > 0
    b = ((g > thr) & inner & ~spec).astype(np.uint8)     # a highlight's rim is not a fruit boundary
    b = cv2.morphologyEx(b, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3)))   # drop specks
    n, lab_b, st, _ = cv2.connectedComponentsWithStats(b, connectivity=8)
    diag = float(np.hypot(*mask.shape[:2]))
    keep = np.zeros(n, bool)
    keep[1:] = np.maximum(st[1:, cv2.CC_STAT_WIDTH], st[1:, cv2.CC_STAT_HEIGHT]) >= sp["edge_min_length_frac"] * diag
    return cv2.dilate((keep[lab_b]).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0


def separate(img: np.ndarray, mask: np.ndarray, cfg: dict):
    """Marker-controlled watershed + neck-based merging. Returns (dt, markers, labels, r_ref)."""
    sp = cfg["separation"]
    barrier = edge_barrier(img, mask, cfg)
    cut = mask.copy()
    cut[barrier] = 0                                        # touching fruits: cut along strong colour edges
    dt = cv2.distanceTransform(cut, cv2.DIST_L2, 5)
    r_ref = estimate_radius(cut, dt)
    if r_ref <= 0:
        return dt, np.zeros(mask.shape, np.int32), np.zeros(mask.shape, np.int32), 0.0
    win = odd(sp["peak_window_rel"] * r_ref)
    dil = cv2.dilate(dt, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (win, win)))
    peaks = ((dt >= dil - 0.5) & (dt >= sp["min_peak_rel"] * r_ref)).astype(np.uint8)
    n, markers = cv2.connectedComponents(peaks, connectivity=8)
    ws = flood_watershed(dt, mask, markers) + 1             # 1 = background, 2.. = markers

    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    regions = {l: ws == l for l in range(2, n + 1)}
    regions = {l: r for l, r in regions.items() if r.any()}
    peak = {l: float(dt[r].max()) for l, r in regions.items()}
    col = {l: lab[r].mean(axis=0) for l, r in regions.items()}
    area = {l: int(r.sum()) for l, r in regions.items()}
    parent = {l: l for l in regions}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    k3 = np.ones((3, 3), np.uint8)
    dil_r = {l: cv2.dilate(r.astype(np.uint8), k3, iterations=2) > 0 for l, r in regions.items()}
    keys = list(regions)
    edges = []
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            touch = dil_r[a] & dil_r[b] & (mask > 0)
            if touch.any():
                edges.append((float(dt[touch].max()), a, b))
    # strongest connections first: a group's radius is its largest member's, so a small
    # bump on a fruit's outline cannot chain two real fruits together
    min_area = cfg["filter"]["min_area_rel"] * np.pi * r_ref ** 2
    for saddle, a, b in sorted(edges, reverse=True):
        ra, rb = find(a), find(b)
        if ra == rb:
            continue
        ratio = saddle / max(1e-6, min(peak[ra], peak[rb]))
        cd = float(np.linalg.norm(col[ra] - col[rb]))
        separate_ = ratio < sp["neck_ratio"] or (ratio < sp["weak_neck_ratio"] and cd >= sp["color_diff"])
        if not separate_ or min(area[ra], area[rb]) < min_area:
            parent[ra] = rb
            tot = area[ra] + area[rb]
            col[rb] = (col[ra] * area[ra] + col[rb] * area[rb]) / tot
            peak[rb] = max(peak[ra], peak[rb])
            area[rb] = tot
    labels = np.zeros(mask.shape, np.int32)
    roots = {}
    for l, r in regions.items():
        root = find(l)
        roots.setdefault(root, len(roots) + 1)
        labels[r] = roots[root]
    labels[mask == 0] = 0
    # shape clean-up per region: an opening with a disk proportional to the fruit radius removes thin
    # attachments (contact shadows, stems, slivers of a neighbour) without changing the round body
    ko = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (odd(sp["region_open_rel"] * r_ref),) * 2)
    cleaned = np.zeros_like(labels)
    for l in range(1, int(labels.max()) + 1):
        reg = cv2.morphologyEx((labels == l).astype(np.uint8), cv2.MORPH_OPEN, ko)
        n_c, cc, st_c, _ = cv2.connectedComponentsWithStats(reg, connectivity=8)
        if n_c > 1:
            cleaned[cc == 1 + int(np.argmax(st_c[1:, cv2.CC_STAT_AREA]))] = l
    return dt, markers.astype(np.int32), cleaned, r_ref


def segment(img_bgr: np.ndarray, cfg: dict) -> SegmentationResult:
    if img_bgr is None or img_bgr.ndim != 3 or img_bgr.shape[2] != 3:
        raise ValueError("expected a colour (BGR) image")
    img, s = preprocess(img_bgr, cfg)
    dist, thr, raw, mask, n_surf = foreground_mask(img, cfg)
    dt, markers, labels, r_ref = separate(img, mask, cfg)
    return SegmentationResult(img, s, dist, thr, raw, mask, dt, markers, labels, r_ref,
                              info=dict(surface_modes_added=n_surf, threshold_sigma=round(thr, 2), r_ref_px=round(r_ref, 1),
                                        n_markers=int(markers.max()), n_regions=int(labels.max())))
