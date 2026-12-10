"""
Run the detector on every image in input/ (main image + synthetic robustness variants) and write
output/validation_results.csv / .json. Images with a *_gt.json file are scored; others (your real
photographs) are only counted - check their annotated output visually.

Also performs a static check that no deep-learning / pretrained-model API is used anywhere in the code.

    python src/run_validation.py
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

from detect import HERE, load_config, run

FORBIDDEN = [r"cv2\.dnn", r"\bdnn\.", r"torch", r"tensorflow", r"\bkeras\b", r"onnx", r"ultralytics", r"yolo",
             r"transformers", r"segment_anything", r"\bmediapipe\b", r"readNet", r"CascadeClassifier"]


def static_model_check() -> dict:
    hits = []
    for p in sorted((HERE / "src").glob("*.py")) + sorted((HERE / "tests").glob("*.py")):
        if p.name == "run_validation.py":
            continue
        for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            code = line.split("#", 1)[0]
            for pat in FORBIDDEN:
                if re.search(pat, code, re.IGNORECASE):
                    hits.append(f"{p.name}:{i}: {line.strip()}")
    reqs = (HERE / "requirements.txt").read_text(encoding="utf-8").split()
    return dict(passed=not hits, hits=hits, requirements=reqs,
                model_files=[str(p.name) for p in HERE.rglob("*") if p.suffix.lower() in
                             {".pt", ".pth", ".onnx", ".pb", ".caffemodel", ".weights", ".tflite", ".h5"}])


def main():
    cfg = load_config()
    images = [HERE / "input" / "fruits_SYNTHETIC.jpg"] + sorted((HERE / "input" / "synthetic_variants").glob("*.jpg"))
    images += [p for p in sorted((HERE / "input").glob("*")) if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
               and p not in images]
    rows = []
    for p in images:
        out = HERE / "output" if p.parent == HERE / "input" else HERE / "output" / "variants"
        dbg = HERE / "debug" if p.parent == HERE / "input" else HERE / "debug" / "variants"
        gt = p.with_name(p.stem + "_gt.json")
        r = run(p, cfg, out, dbg, gt if gt.exists() else None, quiet=True)
        e = r.get("evaluation_vs_ground_truth", {})
        ref_p = p.with_name(p.stem + "_reference_count.json")
        ref = json.loads(ref_p.read_text(encoding="utf-8")) if ref_p.exists() else None
        rows.append(dict(image=p.name, synthetic=r["synthetic_image"],
                         ref_count_apples=ref["apples"] if ref else None, ref_count_oranges=ref["oranges"] if ref else None,
                         count_matches_reference=(r["apples"] == ref["apples"] and r["oranges"] == ref["oranges"]) if ref else None, apples=r["apples"], oranges=r["oranges"],
                         total=r["total"], gt_apples=e.get("gt_apples"), gt_oranges=e.get("gt_oranges"),
                         gt_total=e.get("gt_total"), matched=e.get("matched"), false_detections=e.get("false_detections"),
                         missed=e.get("missed"), misclassified=e.get("misclassified"), precision=e.get("precision"),
                         recall=e.get("recall"), label_accuracy=e.get("label_accuracy"),
                         rejected_regions=len(r["rejected_regions"]), runtime_ms=r["runtime_ms"]))
        print(f"{p.name:<42} A {r['apples']} O {r['oranges']} | GT A {e.get('gt_apples')} O {e.get('gt_oranges')}"
              f" | FP {e.get('false_detections')} FN {e.get('missed')} wrong label {e.get('misclassified')}"
              f" | {r['runtime_ms']:.0f} ms" + (f" | REAL PHOTO, visual reference A {ref['apples']} O {ref['oranges']}" if ref else ""))
    scored = [r for r in rows if r["gt_total"] is not None]
    tot = dict(images=len(rows), scored_images=len(scored), gt_objects=sum(r["gt_total"] for r in scored),
               matched=sum(r["matched"] for r in scored), false_detections=sum(r["false_detections"] for r in scored),
               missed=sum(r["missed"] for r in scored), misclassified=sum(r["misclassified"] for r in scored),
               mean_runtime_ms=round(sum(r["runtime_ms"] for r in rows) / len(rows), 1))
    tot["precision"] = round(tot["matched"] / max(1, tot["matched"] + tot["false_detections"]), 3)
    tot["recall"] = round(tot["matched"] / max(1, tot["gt_objects"]), 3)
    tot["label_accuracy"] = round((tot["matched"] - tot["misclassified"]) / max(1, tot["matched"]), 3)
    chk = static_model_check()
    print("TOTAL:", tot)
    print("no pretrained / deep-learning model used:", chk["passed"], chk["hits"] or "", chk["model_files"] or "")
    (HERE / "output").mkdir(exist_ok=True)
    with open(HERE / "output" / "validation_results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(HERE / "output" / "validation_results.json", "w", encoding="utf-8") as f:
        json.dump(dict(note="totals = SYNTHETIC images only (generator ground truth, never read by the detector). "
                            "The real photograph fruits.jpg has no pixel ground truth; it is compared with a "
                            "count-level visual reference (fruits_reference_count.json) and listed separately.",
                       real_photo_rows=[r for r in rows if not r["synthetic"]],
                       totals=tot, images=rows, no_pretrained_model_check=chk), f, indent=2)


if __name__ == "__main__":
    main()
