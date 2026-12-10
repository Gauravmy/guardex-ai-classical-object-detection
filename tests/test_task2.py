"""Unit tests for the classical apple/orange pipeline. Run: python tests/test_task2.py (or pytest)."""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from classifier import classify, colour_texture_features, shape_features  # noqa: E402
from detect import detect, load_config  # noqa: E402
from segmentation import flood_watershed  # noqa: E402

CFG = load_config()


def scene(circles, bg=(200, 205, 210), size=(900, 700)):
    img = np.zeros((size[1], size[0], 3), np.uint8)
    img[:] = bg
    rng = np.random.default_rng(0)
    for (x, y, r, col) in circles:
        cv2.circle(img, (x, y), r, col, -1, cv2.LINE_AA)
    img = np.clip(img.astype(np.int16) + rng.normal(0, 2, img.shape), 0, 255).astype(np.uint8)
    return img


RED, ORANGE, GREEN = (40, 40, 180), (20, 130, 240), (70, 180, 140)


def test_separate_fruits_counted():
    img = scene([(200, 200, 80, RED), (500, 200, 80, ORANGE), (300, 480, 80, ORANGE), (650, 480, 80, GREEN)])
    fruits, _, _ = detect(img, CFG)
    labels = sorted(f["label"] for f in fruits)
    assert labels == ["APPLE", "APPLE", "ORANGE", "ORANGE"], labels


def test_touching_fruits_split():
    img = scene([(300, 350, 100, ORANGE), (490, 350, 100, ORANGE), (680, 350, 95, RED)])
    fruits, _, _ = detect(img, CFG)
    assert len(fruits) == 3, len(fruits)


def test_empty_background_no_detection():
    fruits, _, _ = detect(scene([]), CFG)
    assert fruits == []


def test_grey_object_rejected():
    img = scene([(300, 300, 90, ORANGE), (600, 350, 90, (120, 120, 120))])
    fruits, rej, _ = detect(img, CFG)
    assert len(fruits) == 1 and fruits[0]["label"] == "ORANGE", [f["label"] for f in fruits]


def test_elongated_object_rejected():
    img = scene([(300, 300, 90, RED)])
    cv2.rectangle(img, (500, 300), (850, 360), ORANGE, -1)
    fruits, rej, _ = detect(img, CFG)
    assert len(fruits) == 1 and len(rej) == 1


def test_classifier_rules():
    img = scene([(200, 200, 80, ORANGE)])
    reg = np.zeros(img.shape[:2], bool)
    cv2.circle(reg.view(np.uint8), (200, 200), 75, 1, -1)
    lab, score, _ = classify(colour_texture_features(img, reg, 80, CFG), CFG)
    assert lab == "ORANGE" and score > 0.9
    img = scene([(200, 200, 80, RED)])
    lab, score, _ = classify(colour_texture_features(img, reg, 80, CFG), CFG)
    assert lab == "APPLE" and score < 0.3   # flat disc: no streaks/highlight, so colour alone decides


def test_shape_features_circle():
    m = np.zeros((300, 300), np.uint8)
    cv2.circle(m, (150, 150), 100, 1, -1)
    sh = shape_features(m > 0)
    assert sh["circularity"] > 0.85 and sh["solidity"] > 0.97 and sh["aspect"] < 1.05


def test_flood_watershed_two_basins():
    m = np.zeros((200, 400), np.uint8)
    cv2.circle(m, (120, 100), 80, 255, -1)
    cv2.circle(m, (270, 100), 80, 255, -1)
    dt = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    mk = np.zeros(m.shape, np.int32)
    mk[100, 120], mk[100, 270] = 1, 2
    lab = flood_watershed(dt, m, mk)
    assert lab[100, 60] == 1 and lab[100, 330] == 2 and set(np.unique(lab)) == {0, 1, 2}


if __name__ == "__main__":
    tests = [v for k, v in list(globals().items()) if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS {t.__name__}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL {t.__name__}: {e!r}")
    print(f"{len(tests) - failed}/{len(tests)} tests passed")
    sys.exit(1 if failed else 0)
