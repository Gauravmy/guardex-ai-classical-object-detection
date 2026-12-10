"""
SYNTHETIC test-image generator (fallback only - NOT a photograph).

Renders apples and oranges on a table with simple physically-motivated shading
(Lambert diffuse + Blinn-Phong specular from one window light), peel / skin
textures, stems, soft contact shadows, background texture, vignetting, sensor
noise and JPEG compression. Every image is watermarked "SYNTHETIC" and the file
name contains "SYNTHETIC". Ground truth (class, centre, radius, bbox) is saved
next to it so the pipeline can be scored.

The detection pipeline never reads the ground truth and contains no knowledge
of how these images are made: it is written for real photographs.

    python src/synthetic_image.py                       # main fallback image, seed 7
    python src/synthetic_image.py --variants 6          # extra robustness images in input/synthetic_variants/
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parents[1]   # repository root (this file is in src/)

BACKGROUNDS = {
    "linen": (196, 202, 207),       # BGR light grey-beige tablecloth
    "slate": (78, 80, 84),          # dark stone board
    "light_wood": (150, 180, 205),  # pale wood (harder: warm colour)
    "white_plate": (226, 228, 230),
}


def _noise(rng, shape, sigma):
    return cv2.GaussianBlur(rng.normal(0, 1, shape).astype(np.float32), (0, 0), sigma)


def make_background(rng, w, h, kind):
    base = np.array(BACKGROUNDS[kind], np.float32)
    img = np.empty((h, w, 3), np.float32)
    img[:] = base
    if kind == "linen":                       # woven cloth
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        weave = 3.0 * np.sin(xx * 1.7) * np.sin(yy * 1.7) + 2.0 * np.sin(xx * 0.9 + yy * 0.05)
        img += (weave + _noise(rng, (h, w), 1.0) * 6 + _noise(rng, (h, w), 25) * 25)[..., None]
    elif kind == "light_wood":                # grain along x
        g = _noise(rng, (h, w), 1.5)
        g = cv2.GaussianBlur(g, (0, 0), sigmaX=40, sigmaY=1.5) * 60 + _noise(rng, (h, w), 30) * 30
        img += g[..., None] * np.array([0.6, 0.8, 1.0], np.float32)
    elif kind == "slate":
        img += (_noise(rng, (h, w), 2) * 8 + _noise(rng, (h, w), 40) * 25)[..., None]
    else:
        img += (_noise(rng, (h, w), 30) * 12)[..., None]
    return img


def fruit_shape(kind, r, theta_top, rng):
    """Polar radius function R(phi) of the silhouette."""
    if kind == "apple":
        a2 = rng.uniform(0.02, 0.05)
        dip = rng.uniform(0.05, 0.10)
        return lambda phi: r * (1 + a2 * np.cos(2 * (phi - theta_top - math.pi / 2))
                                - dip * np.exp(-((np.angle(np.exp(1j * (phi - theta_top)))) / 0.38) ** 2))
    k = rng.uniform(0.0, 0.03)
    return lambda phi: r * (1 + k * np.cos(2 * (phi - theta_top)))


def render_fruit(canvas, shadow, f, light, rng):
    """Draw one fruit into the float canvas (in place). f: dict(kind, variety, cx, cy, r, theta)."""
    kind, cx, cy, r = f["kind"], f["cx"], f["cy"], f["r"]
    R = fruit_shape(kind, r, f["theta"], rng)
    pad = int(r * 1.3)
    x0, y0 = int(cx - pad), int(cy - pad)
    x1, y1 = int(cx + pad), int(cy + pad)
    H, W = canvas.shape[:2]
    X0, Y0, X1, Y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    yy, xx = np.mgrid[Y0:Y1, X0:X1].astype(np.float32)
    dx, dy = xx - cx, yy - cy
    phi = np.arctan2(dy, dx)
    rad = np.hypot(dx, dy)
    Rphi = R(phi)
    d = rad / Rphi
    inside = d < 1.0
    alpha = np.clip((1.0 - d) * Rphi / 1.2, 0, 1)          # ~1 px anti-aliased edge
    nz = np.sqrt(np.clip(1 - d ** 2, 0, 1))
    nx, ny = dx / Rphi, dy / Rphi
    tex_hi = _noise(rng, dx.shape, 1.0)
    if kind == "orange":                                    # dimpled peel perturbs the normal
        bump = tex_hi / (np.abs(tex_hi).max() + 1e-6)
        nx, ny = nx + 0.06 * bump, ny + 0.06 * np.roll(bump, 2, axis=0)
    n = np.stack([nx, ny, nz], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-6
    L = np.array(light, np.float32)
    diff = np.clip(n @ L, 0, 1)
    Hh = L + np.array([0, 0, 1], np.float32)
    Hh /= np.linalg.norm(Hh)
    nh = np.clip(n @ Hh, 0, 1)

    if kind == "apple":
        if f["variety"] == "red":
            base, alt = np.array([35, 38, 175], np.float32), np.array([40, 150, 215], np.float32)
            mix_amt = rng.uniform(0.15, 0.35)
        else:  # green / yellow-green apple
            base, alt = np.array([70, 185, 150], np.float32), np.array([60, 110, 190], np.float32)
            mix_amt = rng.uniform(0.0, 0.2)
        # vertical streaks (along the apple axis) + a blush gradient
        ang = f["theta"] + math.pi / 2
        u = dx * math.cos(ang) + dy * math.sin(ang)
        v = -dx * math.sin(ang) + dy * math.cos(ang)
        streak = cv2.GaussianBlur(rng.normal(0, 1, dx.shape).astype(np.float32), (0, 0), sigmaX=2.0, sigmaY=12.0)
        M = cv2.getRotationMatrix2D((dx.shape[1] / 2, dx.shape[0] / 2), -math.degrees(f["theta"]), 1.0)
        streak = cv2.warpAffine(streak, M, (dx.shape[1], dx.shape[0]), borderMode=cv2.BORDER_REFLECT)
        streak = streak / (np.abs(streak).max() + 1e-6)
        m = np.clip(mix_amt + 0.35 * streak + 0.25 * (u / r), 0, 1)[..., None]
        albedo = base * (1 - m) + alt * m
        # lenticels: tiny light dots
        dots = (rng.random(dx.shape) < 0.004).astype(np.float32)
        dots = cv2.GaussianBlur(dots, (0, 0), 0.8) * 4
        albedo += dots[..., None] * 60
        spec_k, shin = 0.75, 45.0
    else:
        base = np.array([20, 128 + rng.uniform(-10, 10), 238], np.float32)
        albedo = base * (1 + 0.06 * tex_hi[..., None] / (np.abs(tex_hi).max() + 1e-6))
        spec_k, shin = 0.22, 14.0

    shade = (0.30 + 0.85 * diff)[..., None]
    col = albedo * shade + spec_k * 255 * (nh ** shin)[..., None]
    col *= (0.75 + 0.25 * nz)[..., None]                    # darker limb
    if kind == "apple":                                     # stem cavity + stem
        tx, ty = cx + 0.78 * r * math.cos(f["theta"]), cy + 0.78 * r * math.sin(f["theta"])
        cav = np.exp(-(((xx - tx) ** 2 + (yy - ty) ** 2) / (2 * (0.16 * r) ** 2)))
        col *= (1 - 0.45 * cav)[..., None]
    else:                                                   # small stem scar
        sx, sy = cx + 0.25 * r * math.cos(f["theta"]), cy + 0.25 * r * math.sin(f["theta"])
        scar = np.exp(-(((xx - sx) ** 2 + (yy - sy) ** 2) / (2 * (0.05 * r) ** 2)))
        col = col * (1 - 0.5 * scar[..., None]) + scar[..., None] * np.array([40, 90, 70], np.float32) * 0.5
    a = alpha[..., None]
    canvas[Y0:Y1, X0:X1] = canvas[Y0:Y1, X0:X1] * (1 - a) + col * a
    if kind == "apple":
        tx, ty = cx + 0.80 * r * math.cos(f["theta"]), cy + 0.80 * r * math.sin(f["theta"])
        ex, ey = tx + 0.30 * r * math.cos(f["theta"] + 0.3), ty + 0.30 * r * math.sin(f["theta"] + 0.3)
        cv2.line(canvas, (int(tx), int(ty)), (int(ex), int(ey)), (25, 50, 75), max(2, int(r * 0.06)), cv2.LINE_AA)
    # contact shadow (light comes from upper-left -> shadow to lower-right)
    sh = np.zeros_like(shadow)
    cv2.ellipse(sh, (int(cx + 0.25 * r), int(cy + 0.30 * r)), (int(r * 1.02), int(r * 0.95)), 0, 0, 360, 1.0, -1)
    np.maximum(shadow, cv2.GaussianBlur(sh, (0, 0), r * 0.18), out=shadow)


def place_fruits(rng, w, h, n_apple, n_orange, touch_pairs):
    kinds = ["apple"] * n_apple + ["orange"] * n_orange
    rng.shuffle(kinds)
    fruits = []
    margin = 40
    for k in kinds:
        r = float(rng.uniform(85, 118))
        variety = ("red" if rng.random() < 0.6 else "green") if k == "apple" else "navel"
        for _ in range(4000):
            touch = len(fruits) > 0 and sum(f.get("touched", 0) for f in fruits) < 2 * touch_pairs and rng.random() < 0.5
            if touch:
                o = fruits[int(rng.integers(len(fruits)))]
                ang = rng.uniform(0, 2 * math.pi)
                dist = o["r"] + r - rng.uniform(0, 10)       # touching / slightly occluding
                cx, cy = o["cx"] + dist * math.cos(ang), o["cy"] + dist * math.sin(ang)
            else:
                cx, cy = rng.uniform(margin + r, w - margin - r), rng.uniform(margin + r, h - margin - r)
            if not (margin + r < cx < w - margin - r and margin + r < cy < h - 70 - r):
                continue
            ok = all(math.hypot(cx - f["cx"], cy - f["cy"]) > (f["r"] + r - 12) for f in fruits)
            if not ok:
                continue
            if not touch and any(math.hypot(cx - f["cx"], cy - f["cy"]) < f["r"] + r + 25 for f in fruits):
                continue                                     # free fruits keep a visible gap
            f = dict(kind=k, variety=variety, cx=float(cx), cy=float(cy), r=r,
                     theta=float(rng.uniform(-math.pi, math.pi)), touched=int(touch))
            if touch:
                o["touched"] = 1
            fruits.append(f)
            break
    return fruits


def generate(seed=7, background="linen", w=1600, h=1200, n_apple=None, n_orange=None, touch_pairs=2,
             out_path=None):
    rng = np.random.default_rng(seed)
    cv2.setRNGSeed(seed)
    n_apple = n_apple or int(rng.integers(4, 6))
    n_orange = n_orange or int(rng.integers(4, 6))
    img = make_background(rng, w, h, background)
    fruits = place_fruits(rng, w, h, n_apple, n_orange, touch_pairs)
    light = np.array([-0.45, -0.55, 0.70], np.float32)
    light /= np.linalg.norm(light)
    shadow = np.zeros((h, w), np.float32)
    canvas = img.copy()
    # shadows first (on the table only), then fruits from back (top) to front (bottom)
    for f in fruits:
        render_fruit(np.zeros_like(canvas), shadow, f, light, rng)
    canvas *= (1 - 0.45 * shadow)[..., None]
    for f in sorted(fruits, key=lambda f: f["cy"]):
        render_fruit(canvas, np.zeros_like(shadow), f, light, rng)
    # window light gradient + vignetting + noise
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    grad = 1.08 - 0.22 * (xx / w * 0.6 + yy / h * 0.4)
    vig = 1 - 0.25 * (((xx - w / 2) / w) ** 2 + ((yy - h / 2) / h) ** 2) * 2
    canvas *= (grad * vig)[..., None]
    canvas += rng.normal(0, 3.0, canvas.shape).astype(np.float32)
    out = np.clip(canvas, 0, 255).astype(np.uint8)
    out = cv2.GaussianBlur(out, (3, 3), 0.6)
    txt = "SYNTHETIC IMAGE (OpenCV render, not a photograph)"
    cv2.putText(out, txt, (20, h - 22), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (90, 90, 90), 2, cv2.LINE_AA)

    out_path = Path(out_path or HERE / "input" / "fruits_SYNTHETIC.jpg")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), out, [cv2.IMWRITE_JPEG_QUALITY, 92])
    gt = dict(synthetic=True, seed=seed, background=background, image=out_path.name, width=w, height=h,
              objects=[dict(label=f["kind"].upper(), variety=f["variety"], cx=round(f["cx"], 1), cy=round(f["cy"], 1),
                            r=round(f["r"], 1), touching=bool(f["touched"]),
                            bbox=[int(f["cx"] - f["r"]), int(f["cy"] - f["r"]), int(2 * f["r"]), int(2 * f["r"])])
                       for f in fruits])
    with open(out_path.with_name(out_path.stem + "_gt.json"), "w", encoding="utf-8") as fh:
        json.dump(gt, fh, indent=2)
    na = sum(f["kind"] == "apple" for f in fruits)
    print(f"[synthetic] {out_path.name}: {na} apples, {len(fruits) - na} oranges, background={background}")
    return out_path


def main():
    ap = argparse.ArgumentParser(description="Generate SYNTHETIC apple/orange test images (fallback only)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--background", default="linen", choices=list(BACKGROUNDS))
    ap.add_argument("--variants", type=int, default=0, help="also create N robustness variants")
    a = ap.parse_args()
    generate(a.seed, a.background)
    bgs = list(BACKGROUNDS)
    for k in range(a.variants):
        generate(100 + k, bgs[k % len(bgs)],
                 out_path=HERE / "input" / "synthetic_variants" / f"variant{k + 1}_{bgs[k % len(bgs)]}_SYNTHETIC.jpg")


if __name__ == "__main__":
    main()
