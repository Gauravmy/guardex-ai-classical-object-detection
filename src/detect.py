"""
Detect and label apples and oranges in one photograph with classical computer vision only
(OpenCV + NumPy; no neural network, no pretrained model).

    python src/detect.py --image input/my_photo.jpg            # your photograph
    python src/detect.py                                       # default: input/fruits.jpg (real Pexels photo)
    python src/detect.py --image X.jpg --gt X_gt.json          # also score against ground truth

Outputs (in --out, default output/):
    <name>_annotated.jpg     contours + boxes + APPLE / ORANGE labels + counts
    <name>_mask.png          binary fruit mask           <name>_labels.png   colour-coded instances
    <name>_report.json       per-fruit features, decision terms, counts, timing
    <name>_report.csv        one row per fruit
debug/<name>/01..08_*.jpg   every intermediate step
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

from classifier import classify, colour_texture_features, shape_features
from segmentation import segment

HERE = Path(__file__).resolve().parents[1]   # repository root (this file is in src/)
COL = {"APPLE": (40, 40, 220), "ORANGE": (0, 165, 255), "REJECTED": (160, 160, 160)}


def load_config(path=None) -> dict:
    with open(path or HERE / "configs" / "config.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def detect(img: np.ndarray, cfg: dict) -> tuple[list[dict], list[dict], object]:
    seg = segment(img, cfg)
    fc = cfg["filter"]
    fruits, rejected = [], []
    inv = 1.0 / seg.scale
    for lid in range(1, int(seg.labels.max()) + 1):
        region = seg.labels == lid
        if region.sum() == 0:
            continue
        sh = shape_features(region)
        ft = colour_texture_features(seg.image, region, seg.r_ref, cfg)
        reasons = []
        if sh["area"] < fc["min_area_rel"] * np.pi * seg.r_ref ** 2:
            reasons.append("too small")
        if sh["circularity"] < fc["min_circularity"]:
            reasons.append("not round")
        if sh["solidity"] < fc["min_solidity"]:
            reasons.append("not convex")
        if sh["aspect"] > fc["max_aspect"]:
            reasons.append("elongated")
        if ft["chroma"] < fc["min_chroma"]:
            reasons.append("grey/white")
        c = sh.pop("contour")
        c_orig = (c.astype(np.float32) * inv).round().astype(np.int32)
        x, y, w, h = cv2.boundingRect(c_orig)
        m = cv2.moments(c_orig)
        cx, cy = (m["m10"] / m["m00"], m["m01"] / m["m00"]) if m["m00"] else (x + w / 2, y + h / 2)
        rec = dict(bbox=[int(x), int(y), int(w), int(h)], centre=[round(cx, 1), round(cy, 1)],
                   area_px=round(sh["area"] * inv * inv), contour=c_orig,
                   shape={k: round(v, 3) for k, v in sh.items() if k != "area"},
                   features={k: (round(v, 4) if isinstance(v, float) else [round(t, 1) for t in v])
                             for k, v in ft.items()})
        if reasons:
            rec["label"], rec["reject_reasons"] = "REJECTED", reasons
            rejected.append(rec)
            continue
        label, score, terms = classify(ft, cfg)
        rec.update(label=label, orange_score=round(score, 3), confidence=round(abs(score - 0.5) * 2, 3),
                   evidence=terms)
        fruits.append(rec)
    fruits.sort(key=lambda r: (r["centre"][1] // 150, r["centre"][0]))   # reading order
    for i, r in enumerate(fruits, 1):
        r["id"] = i
    return fruits, rejected, seg


def put_label(img, text, org, colour, scale):
    th = max(1, int(round(2 * scale)))
    (tw, tht), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, th)
    x, y = int(org[0]), int(org[1])
    x = min(max(0, x), img.shape[1] - tw - 6)
    y = max(tht + 6, y)
    cv2.rectangle(img, (x, y - tht - 6), (x + tw + 6, y + base), colour, -1)
    cv2.putText(img, text, (x + 3, y - 3), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), th, cv2.LINE_AA)


def annotate(img, fruits, rejected, synthetic):
    out = img.copy()
    H, W = out.shape[:2]
    s = max(0.6, min(W, H) / 1100)
    th = max(2, int(round(3 * s)))
    for r in rejected:
        cv2.drawContours(out, [r["contour"]], -1, COL["REJECTED"], max(1, th // 2), cv2.LINE_AA)
    for r in fruits:
        col = COL[r["label"]]
        x, y, w, h = r["bbox"]
        cv2.rectangle(out, (x, y), (x + w, y + h), col, max(1, th // 2), cv2.LINE_AA)
        cv2.drawContours(out, [r["contour"]], -1, col, th, cv2.LINE_AA)
        put_label(out, f"{r['label']} #{r['id']}", (x, y - 4), col, 0.75 * s)
    na = sum(r["label"] == "APPLE" for r in fruits)
    no = sum(r["label"] == "ORANGE" for r in fruits)
    lines = [(f"APPLES: {na}", COL["APPLE"]), (f"ORANGES: {no}", COL["ORANGE"]),
             (f"TOTAL: {na + no}", (60, 60, 60))]
    pad, lh = int(12 * s), int(42 * s)
    box_w = int(270 * s)
    ov = out.copy()
    cv2.rectangle(ov, (0, 0), (box_w, pad * 2 + lh * len(lines)), (255, 255, 255), -1)
    cv2.addWeighted(ov, 0.8, out, 0.2, 0, out)
    for i, (t, c) in enumerate(lines):
        cv2.putText(out, t, (pad, pad + lh * (i + 1) - int(10 * s)), cv2.FONT_HERSHEY_SIMPLEX, 1.0 * s, c,
                    max(2, int(2.5 * s)), cv2.LINE_AA)
    if synthetic:
        cv2.putText(out, "SYNTHETIC TEST IMAGE", (W - int(390 * s), int(40 * s)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.9 * s, (0, 0, 200), max(2, int(2 * s)), cv2.LINE_AA)
    return out, na, no


def save_debug(seg, fruits, rejected, ddir: Path):
    ddir.mkdir(parents=True, exist_ok=True)
    s = seg.scale
    cv2.imwrite(str(ddir / "01_preprocessed.jpg"), seg.image)
    d = cv2.applyColorMap(np.clip(seg.distance * 255.0 / max(1e-6, 3 * seg.threshold), 0, 255).astype(np.uint8),
                          cv2.COLORMAP_INFERNO)
    cv2.putText(d, f"distance to background (threshold {seg.threshold:.1f} sigma)", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.imwrite(str(ddir / "02_background_distance.jpg"), d)
    cv2.imwrite(str(ddir / "03_threshold_raw.png"), seg.raw_mask)
    cv2.imwrite(str(ddir / "04_mask_morphology.png"), seg.mask)
    dt = cv2.normalize(seg.dist_transform, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    dtc = cv2.applyColorMap(dt, cv2.COLORMAP_JET)
    dtc[seg.mask == 0] = 0
    for y, x in zip(*np.nonzero(seg.markers)):
        cv2.circle(dtc, (int(x), int(y)), 2, (255, 255, 255), -1)
    cv2.putText(dtc, f"distance transform + markers ({seg.info['n_markers']})", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.imwrite(str(ddir / "05_distance_transform_markers.jpg"), dtc)
    rng = np.random.default_rng(3)
    pal = rng.integers(60, 255, (int(seg.labels.max()) + 1, 3)).astype(np.uint8)
    pal[0] = 0
    lab = pal[seg.labels]
    edges = cv2.morphologyEx((seg.labels > 0).astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    bnd = cv2.morphologyEx(seg.labels.astype(np.float32), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    lab[bnd | (edges > 0)] = 255
    cv2.imwrite(str(ddir / "06_watershed_regions.jpg"), lab)
    ov = seg.image.copy()
    for r in fruits + rejected:
        c = (r["contour"].astype(np.float32) * s).round().astype(np.int32)
        cv2.drawContours(ov, [c], -1, COL[r["label"]], 2)
        x, y = int(r["centre"][0] * s), int(r["centre"][1] * s)
        if r["label"] == "REJECTED":
            txt = "rej: " + ",".join(r["reject_reasons"])
        else:
            f = r["features"]
            txt = f"o={f['f_orange']:.2f} a={f['f_apple_colour']:.2f} sp={f['hue_spread_deg']:.0f}"
        cv2.putText(ov, txt, (x - 90, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(ov, txt, (x - 90, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(ddir / "07_features.jpg"), ov)
    hsv = cv2.cvtColor(seg.image, cv2.COLOR_BGR2HSV_FULL)
    hue = cv2.applyColorMap(hsv[..., 0], cv2.COLORMAP_HSV)
    hue[seg.mask == 0] //= 4
    cv2.imwrite(str(ddir / "08_hue_inside_mask.jpg"), hue)


def evaluate(fruits, gt_path: Path) -> dict:
    gt = json.load(open(gt_path, encoding="utf-8"))["objects"]
    used, tp, wrong = set(), 0, 0
    for r in fruits:
        best, bd = None, 1e9
        for j, g in enumerate(gt):
            d = float(np.hypot(r["centre"][0] - g["cx"], r["centre"][1] - g["cy"]))
            if j not in used and d < 0.5 * g["r"] and d < bd:
                best, bd = j, d
        if best is None:
            r["gt_match"] = None
            continue
        used.add(best)
        r["gt_match"] = gt[best]["label"]
        tp += 1
        wrong += gt[best]["label"] != r["label"]
    fp, fn = len(fruits) - tp, len(gt) - tp
    return dict(gt_total=len(gt), gt_apples=sum(g["label"] == "APPLE" for g in gt),
                gt_oranges=sum(g["label"] == "ORANGE" for g in gt), detected=len(fruits), matched=tp,
                false_detections=fp, missed=fn, misclassified=wrong, label_accuracy=round((tp - wrong) / max(1, tp), 3),
                precision=round(tp / max(1, tp + fp), 3), recall=round(tp / max(1, tp + fn), 3))


def run(image_path: Path, cfg: dict, out_dir: Path, debug_dir: Path, gt_path: Path | None = None,
        quiet=False) -> dict:
    img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"cannot read image: {image_path}")
    synthetic = "SYNTHETIC" in image_path.name.upper()
    t0 = time.perf_counter()
    fruits, rejected, seg = detect(img, cfg)
    t_ms = (time.perf_counter() - t0) * 1000
    ann, na, no = annotate(img, fruits, rejected, synthetic)
    name = image_path.stem
    out_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_dir / f"{name}_annotated.jpg"), ann, [cv2.IMWRITE_JPEG_QUALITY, 92])
    full_mask = cv2.resize(seg.mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(str(out_dir / f"{name}_mask.png"), full_mask)
    inst = np.zeros_like(img)
    for r in fruits:
        cv2.drawContours(inst, [r["contour"]], -1, COL[r["label"]], -1)
        cv2.drawContours(inst, [r["contour"]], -1, (255, 255, 255), 2)
    cv2.imwrite(str(out_dir / f"{name}_labels.png"), inst)
    save_debug(seg, fruits, rejected, debug_dir / name)

    report = dict(image=image_path.name, synthetic_image=synthetic, width=img.shape[1], height=img.shape[0],
                  method="classical CV: Lab background model + Otsu, morphology, distance transform, "
                         "marker-controlled watershed, shape filter, hand-crafted colour/texture rules",
                  pretrained_models_used=False, apples=na, oranges=no, total=na + no,
                  runtime_ms=round(t_ms, 1), segmentation=seg.info,
                  fruits=[{k: v for k, v in r.items() if k != "contour"} for r in fruits],
                  rejected_regions=[{k: v for k, v in r.items() if k != "contour"} for r in rejected])
    if gt_path and gt_path.exists():
        report["evaluation_vs_ground_truth"] = evaluate(fruits, gt_path)
        report["fruits"] = [{k: v for k, v in r.items() if k != "contour"} for r in fruits]
    with open(out_dir / f"{name}_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    with open(out_dir / f"{name}_report.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "label", "orange_score", "x", "y", "w", "h", "cx", "cy", "area_px", "circularity",
                    "solidity", "f_orange", "f_apple_colour", "hue_spread_deg", "specular", "texture"])
        for r in fruits:
            ft, sh = r["features"], r["shape"]
            w.writerow([r["id"], r["label"], r["orange_score"], *r["bbox"], *r["centre"], r["area_px"],
                        sh["circularity"], sh["solidity"], ft["f_orange"], ft["f_apple_colour"],
                        ft["hue_spread_deg"], ft["specular"], ft["texture"]])
    if not quiet:
        print(f"[detect] {image_path.name}: APPLES {na} | ORANGES {no} | TOTAL {na + no} "
              f"({len(rejected)} region(s) rejected) in {t_ms:.0f} ms")
        for r in fruits:
            print(f"   #{r['id']:<2} {r['label']:<6} score={r['orange_score']:.2f} centre={r['centre']} "
                  f"evidence={r['evidence']}")
        for r in rejected:
            print(f"   rejected at {r['centre']}: {', '.join(r['reject_reasons'])}")
        if "evaluation_vs_ground_truth" in report:
            print("   vs ground truth:", report["evaluation_vs_ground_truth"])
    return report


def main():
    ap = argparse.ArgumentParser(description="Classical-CV apple / orange detector")
    ap.add_argument("--image", default=str(HERE / "input" / "fruits.jpg"))
    ap.add_argument("--config", default=None)
    ap.add_argument("--out", default=str(HERE / "output"))
    ap.add_argument("--debug", default=str(HERE / "debug"))
    ap.add_argument("--gt", default=None, help="ground-truth JSON (synthetic images); auto-detected if next to image")
    a = ap.parse_args()
    p = Path(a.image)
    if not p.exists():
        print(f"[error] image not found: {p}", file=sys.stderr)
        sys.exit(1)
    gt = Path(a.gt) if a.gt else p.with_name(p.stem + "_gt.json")
    try:
        run(p, load_config(a.config), Path(a.out), Path(a.debug), gt if gt.exists() else None)
    except Exception as e:                       # clear message instead of a traceback for users
        print(f"[error] {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
