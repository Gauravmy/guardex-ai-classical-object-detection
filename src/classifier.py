"""
Hand-crafted features + rule-based APPLE / ORANGE classification (no learning, no pretrained model).

Features of one fruit region (computed on its eroded interior so the outline/background is excluded):
  colour   hue votes of saturated pixels: fraction in the ORANGE band vs. the APPLE bands
           (red, which wraps around 0 deg, and green / yellow-green)
  spread   circular standard deviation of hue: apples are streaked / blushed (two colours),
           orange peel is one uniform hue
  specular fraction of very bright, low-saturation pixels: apple wax gives sharp highlights,
           dimpled peel scatters light
  texture  fine-scale L* variation after removing shading (high-pass): peel dimples vs smooth skin
  streaks  median local standard deviation of a* (red-green axis) in windows of ~0.15 fruit radius:
           striped / blushed apples (Gala, Fuji...) have red streaks over a yellow ground colour, citrus
           peel is one colour. One-sided cue: streaks are apple evidence, no streaks is no evidence
           (smooth single-colour apples exist).
  shape    circularity, solidity, aspect ratio (used to reject non-fruit regions, reported per fruit)

Decision: evidence = sum of weighted (feature - neutral point) terms -> logistic score in [0, 1];
score > 0.5 -> ORANGE, else APPLE. Colour dominates, the other cues decide ambiguous cases
(e.g. a yellow-orange apple, or a red-tinted blood orange). Each term is reported so every decision
can be explained.
"""
from __future__ import annotations

import math

import cv2
import numpy as np


def _in_band(h_deg: np.ndarray, band) -> np.ndarray:
    lo, hi = band
    return ((h_deg >= lo) | (h_deg <= hi)) if lo > hi else ((h_deg >= lo) & (h_deg <= hi))


def shape_features(region: np.ndarray) -> dict:
    cnts, _ = cv2.findContours(region.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cnts, key=cv2.contourArea)
    area = cv2.contourArea(c)
    per = cv2.arcLength(c, True)
    hull = cv2.contourArea(cv2.convexHull(c))
    if len(c) >= 5:
        (_, _), (ma, mi), _ = cv2.fitEllipse(c)
        aspect = max(ma, mi) / max(1e-6, min(ma, mi))
    else:
        aspect = 1.0
    return dict(contour=c, area=float(area), circularity=float(4 * math.pi * area / max(per, 1e-6) ** 2),
                solidity=float(area / max(hull, 1e-6)), aspect=float(aspect))


def colour_texture_features(img: np.ndarray, region: np.ndarray, r_ref: float, cfg: dict) -> dict:
    cc = cfg["classifier"]
    k = max(3, int(0.12 * r_ref) | 1)
    inner = cv2.erode(region.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0
    if inner.sum() < 50:
        inner = region
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV_FULL).astype(np.float32)   # H in 0..255
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    h = hsv[..., 0][inner] * (360.0 / 256.0)
    s = hsv[..., 1][inner] / 255.0
    v = hsv[..., 2][inner] / 255.0
    sat = (s >= cc["min_saturation"]) & (v > 0.15)
    hs = h[sat] if sat.sum() > 20 else h
    n = max(1, len(hs))
    f_orange = float(_in_band(hs, cc["orange_band"]).sum() / n)
    f_red = float(_in_band(hs, cc["red_band"]).sum() / n)
    f_green = float(_in_band(hs, cc["green_band"]).sum() / n)
    ang = np.deg2rad(hs)
    R = float(np.hypot(np.cos(ang).mean(), np.sin(ang).mean())) if len(hs) else 1.0
    hue_spread = float(np.rad2deg(math.sqrt(max(0.0, -2 * math.log(max(R, 1e-6))))))
    mean_hue = float(np.rad2deg(np.arctan2(np.sin(ang).mean(), np.cos(ang).mean())) % 360) if len(hs) else 0.0
    specular = float(((v > 0.92) & (s < 0.35)).sum() / max(1, inner.sum()))
    L = lab[..., 0]
    hp = L - cv2.GaussianBlur(L, (0, 0), max(1.0, 0.08 * r_ref))
    texture = float(np.std(hp[inner]))
    w_s = max(3, int(cc.get("streak_window_rel", 0.15) * r_ref) | 1)
    A = lab[..., 1]
    m1 = cv2.blur(A, (w_s, w_s)); m2 = cv2.blur(A * A, (w_s, w_s))
    streak = float(np.median(np.sqrt(np.maximum(m2 - m1 * m1, 0))[inner]))
    a, b = lab[..., 1][inner] - 128, lab[..., 2][inner] - 128
    return dict(streak=streak, f_orange=f_orange, f_red=f_red, f_green=f_green, f_apple_colour=f_red + f_green,
                hue_spread_deg=hue_spread, mean_hue_deg=mean_hue, specular=specular, texture=texture,
                chroma=float(np.hypot(a, b).mean()), mean_bgr=[float(x) for x in img[inner].mean(axis=0)])


def classify(feat: dict, cfg: dict) -> tuple[str, float, dict]:
    """Returns (label, orange_score in [0,1], evidence terms). Positive evidence -> ORANGE."""
    cc = cfg["classifier"]
    w = cc["weights"]
    terms = {
        # colour: fraction of orange-hued pixels vs red/green pixels
        "colour_orange": w["orange_fraction"] * feat["f_orange"],
        "colour_apple": -w["apple_colour_fraction"] * feat["f_apple_colour"],
        # uniform hue (spread < 12 deg) -> orange; streaked / blushed -> apple
        "hue_spread": w["hue_spread"] * float(np.clip((12.0 - feat["hue_spread_deg"]) / 12.0, -1, 1)),
        # sharp specular highlights (> 0.5 % of the area) -> apple
        "specular": w["specular"] * float(np.clip((0.005 - feat["specular"]) / 0.005, -1, 1)),
        # fine peel texture (relative to the 2.0 L* neutral point) -> orange
        "texture": w["texture"] * float(np.clip((feat["texture"] - 2.0) / 2.0, -1, 1)),
        # red streaks (local a* std above the neutral point) -> apple; one-sided
        "streaks": -w.get("streaks", 0.0) * float(np.clip((feat.get("streak", 0.0) - cc["streak_neutral"])
                                                          / cc["streak_scale"], 0, 1)),
    }
    e = sum(terms.values()) - 0.5                       # bias: equal colour votes lean slightly apple
    score = 1.0 / (1.0 + math.exp(-cfg["classifier"]["sharpness"] * e))
    return ("ORANGE" if score > 0.5 else "APPLE"), float(score), {k: round(v, 3) for k, v in terms.items()}
