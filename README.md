# Apple and orange detection with classical computer vision

Finds every apple and orange in a photograph, draws its contour and bounding box, labels it **APPLE** or
**ORANGE** and reports the counts — using only OpenCV + NumPy image processing and hand-written rules.
**No neural network, no pretrained detector, no learned model of any kind** is used (no YOLO / SSD /
Faster R-CNN / DETR / SAM / Grounding DINO / OWL-ViT / VLM); `src/run_validation.py` also scans the code
for deep-learning APIs and model files.

Built for the Guardex AI computer-vision assignment (Task 2).

## Problem statement

Given one photograph with several apples and oranges (the brief asks for 4–5 of each), detect every fruit,
separate fruits that touch or overlap, classify each one as apple or orange, and output an annotated image
with contours, boxes, labels and counts — with classical computer vision only.

## Results at a glance

| evidence | result |
|---|---|
| real photograph (Pexels, 3 apples + 2 tangerines; also used during development) | 3 apples + 2 oranges detected, 0 false detections, 0 wrong labels |
| 11 **synthetic** images (OpenCV renders, 4–5 apples + 4–5 oranges each) | 101 / 101 fruits matched, 0 false detections, 0 wrong labels |
| unit tests | 8 / 8 pass |

> **Known deviation from the brief:** the real photograph has 3 apples + 2 tangerines, not 4–5 of each.
> No openly licensed real photo with 4–5 of each on a usable background was found
> ([PHOTO_SEARCH_LOG.md](PHOTO_SEARCH_LOG.md)). The 4–5 + 4–5 case is covered only by synthetic images,
> which are reported separately.

**Input photograph:** `input/fruits.jpg` is a real stock photo, "Vibrant Fruits in Wooden Bowl
Still Life" by **Tony Zohari** on Pexels, used under the Pexels License (photo 36737347). It was
**not** taken by the candidate. Source, licence check and SHA-256 are in
[IMAGE_ATTRIBUTION.md](IMAGE_ATTRIBUTION.md). It shows **3 apples + 2 tangerines**. That falls short
of the brief's 4–5 of each, because no licence-clear photo with 4–5 of each on a simple background
was found (≈360 candidates reviewed in three search rounds, see [PHOTO_SEARCH_LOG.md](PHOTO_SEARCH_LOG.md)). Images with 4–5 of each exist only as **synthetic** renders,
which are clearly marked `SYNTHETIC` and reported separately below.

![result on the real photo](output/fruits_annotated.jpg)

## Quick start

```bash
git clone https://github.com/Gauravmy/guardex-ai-classical-object-detection.git
cd guardex-ai-classical-object-detection
pip install -r requirements.txt                 # opencv-python, numpy, PyYAML

python src/detect.py                                # default: input/fruits.jpg (real photo)
python src/detect.py --image input/my_photo.jpg     # any other photograph
python src/run_validation.py                        # real photo + all synthetic images, scores, model check
python tests/test_task2.py                      # 8 unit tests (pytest also works)
python src/synthetic_image.py --variants 4          # (re)create the synthetic test images
```

## Outputs

| file | content |
|---|---|
| `output/<name>_annotated.jpg` | contours + bounding boxes + `APPLE #n` / `ORANGE #n` labels, apple / orange / total counts. Rejected regions are shown as thin grey outlines |
| `output/<name>_mask.png` | binary segmentation mask (all fruit pixels) |
| `output/<name>_labels.png` | instance mask (watershed result): every fruit filled in its class colour |
| `output/<name>_report.json/.csv` | counts, runtime, every fruit (bbox, centre, area, shape + colour features, decision evidence, score), rejected regions with reasons |
| `output/fruits_execution_log.txt` | console log of the real-photo run |
| `output/validation_results.csv/.json`, `validation_log.txt`, `unit_tests_log.txt` | validation and test runs |
| `debug/<name>/01…08_*` | every intermediate step (see below) |

## How it works

```
photo ─► preprocess ─► background model ─► support-surface ─► hysteresis ─► morphology
          (resize,      (robust Lab + rg-      modes (plate /     threshold     (open, close,
           blur)         chromaticity stats    board learned      (Otsu seeds)   fill holes)
                         of the image border)  from its rim)                         │
                                                                                     ▼
   annotate ◄── classify (rules) ◄── features ◄── shape filter ◄── neck merging ◄── edge barriers +
                                                    + per-region    distance transform + markers +
                                                    opening         immersion watershed
```

| step | what | why |
|---|---|---|
| 1 preprocess | resize to ≤ 1000 px, Gaussian blur. Gray-world white balance is available but **off** by default | thresholds become resolution-independent. On the real photo the border is dark/blue cloth, so gray-world tinted the whole image orange; a guard now skips it unless the border is near-neutral |
| 2 background model | median and MAD (robust σ) of the image border in **Lab** and **rg-chromaticity**; each pixel's distance in σ units (L\* has a low weight) | the border is the table. Measuring its spread makes this work on cloth, wood grain and slate. Shadows only change brightness, so they stay background |
| 3 support surfaces | a foreground blob larger than 12 % of the image cannot be one fruit. Its colour is learned from a band along **its own outer rim** and added as another background mode. Accepted only if it removes ≥ 50 % of the blob **and** at least one object-sized blob remains strictly inside it, away from its rim | handles fruits **on a plate** whose colour differs from the table (the real photo). A cluster of touching fruits fails the test, because the remaining fruits reach its outline. That case is covered by a unit test |
| 4 threshold | Otsu on the distance map (≥ 6 σ) gives seeds; **hysteresis** keeps connected pixels above 45 % of that | Otsu alone cut off the shaded half of fruits |
| 5 morphology | opening, closing, hole filling (highlights), minimum area | kernel sizes are fractions of the image diagonal |
| 6 edge barriers | strong Lab colour edges **inside** the mask (above its 96th gradient percentile, long enough, not next to a specular highlight) are cut out before the distance transform | in the photo the fruits overlap so much that the silhouette has no neck. The front fruit's outline is still a sharp colour/shading step |
| 7 markers + watershed | distance transform; local maxima ≥ 0.45 × typical radius. The radius is **measured** from compact blobs that do not touch the border. Then immersion flooding (`flood_watershed`) of the distance relief | one marker per fruit. `cv2.watershed` floods the colour gradient and split fruits in the wrong places |
| 8 neck merging + opening | adjacent parts merge unless the neck is < 0.80 × the smaller radius (or < 0.92 with a colour difference ≥ 18). Then each region is opened with a disk of 0.5 × radius | undoes false cuts; removes contact-shadow tails and slivers of neighbours |
| 9 shape filter | circularity ≥ 0.60, solidity ≥ 0.85, aspect ≤ 1.8, area ≥ 0.2 × typical fruit, chroma ≥ 12 | rejects cloth, plate remnants, grey objects, elongated objects (shown in grey, with reasons in the report) |
| 10 features | on the eroded interior: hue votes (orange 20–48°, red 340–18°, green 55–150°), circular hue spread, specular fraction, **red streaks** (median local std of a\* in windows of 0.15 × radius), high-pass texture, chroma, shape | colour is the main cue but not the only one |
| 11 rules | evidence = 4·f_orange − 3·f_apple_colour + 1.5·(uniform hue) + 1·(no specular) − 4·(streaks) − 0.5 → logistic score; > 0.5 → ORANGE | every term is in the report. Streaks are a **one-sided** cue: streaks mean apple, but their absence says nothing (smooth one-colour apples exist). Texture is reported with weight 0 |

The number of fruits is never given to the algorithm: the counts are simply the regions that pass the filters.

### Debug images (`debug/<name>/`)

`01_preprocessed` · `02_background_distance` · `03_threshold_raw` · `04_mask_morphology` ·
`05_distance_transform_markers` · `06_watershed_regions` · `07_features` (per-region values,
rejected regions with reasons) · `08_hue_inside_mask`

## Results (measured). Three separate kinds of evidence

### A. Real photograph: `input/fruits.jpg` (Pexels, Tony Zohari)

| | detector | visual reference (`input/fruits_reference_count.json`) |
|---|---|---|
| apples | **3** | 3 |
| oranges (tangerines) | **2** | 2 |
| total | **5** | 5 |
| false detections / wrong labels | 0 / 0 (checked visually on `output/fruits_annotated.jpg`) | |
| rejected regions | 3: yellow cloth, two blue-cloth areas, all "not round" | |
| runtime | ≈ 5–12 s on a laptop CPU (Intel 12th-gen / Alder Lake, 8 threads), varies between runs; the pure-Python immersion watershed dominates | |

Per-fruit decision (orange score; < 0.5 = apple). The streak value is the median local a\* std:

| # | label | score | streak | note |
|---|---|---|---|---|
| 1 | APPLE | 0.006 | 3.98 | left apple, partly hidden by #4; its hue votes alone were orange-leaning |
| 2 | APPLE | 0.001 | 4.15 | back apple |
| 3 | ORANGE | 0.990 | 1.96 | right tangerine |
| 4 | APPLE | 0.168 | 3.22 | front apple, yellow-orange; **classified ORANGE without the streak cue** |
| 5 | ORANGE | 0.993 | 1.52 | front tangerine |

**Important caveat.** This photo was used **during development** and is not a held-out test. The
first run found 0–1 fruit. The failures exposed these general problems, and the fixes are general
algorithm changes, not edits to the output:
- the plate counted as foreground, fixed with support-surface modes;
- gray-world white balance tinted the photo, fixed by disabling it with a guard;
- overlapping fruits had no neck between them, fixed with edge barriers;
- apples misclassified, fixed with the streak cue.

The streak threshold (2.4) and weight were chosen after seeing this photo's values (apples 3.2–4.2,
tangerines 1.5–2.0). Accuracy on unseen real photos is therefore **not measured**. The ground truth
is a count by eye, not pixel ground truth. No detection was drawn, moved or relabelled by hand.

### B. Synthetic images (OpenCV renders, marked `SYNTHETIC`, not photographs)

`python src/run_validation.py` ran on 11 synthetic images: the main one, 4 backgrounds (linen, slate,
light wood, white plate) and 6 stress images with more touching fruits. Ground truth comes from the
generator, and the detector never reads it.

| | value |
|---|---|
| images / fruits | 11 / 101 (red and green apples, 4–5 of each class per image) |
| matched | **101 / 101** |
| false detections / missed / wrong label | 0 / 0 / 0 |
| runtime | ≈ 2–6 s per 1600×1200 image |

All the real-photo changes above were re-checked against this set. During development, one change
temporarily caused a miss: a specular highlight produced an edge barrier. It was fixed by excluding
highlights from the barriers.

### C. Unit tests (`tests/test_task2.py`): 8 / 8 pass

They test that three touching discs are split into 3. The same scene checks that a cluster of
touching fruits is **not** mistaken for a plate (this test failed until the rim check was added).
They also check:
- an empty background gives no detection
- grey and elongated objects are rejected
- the classifier rules
- shape features
- watershed with two basins

## Using another photograph (no source-code changes)

Nothing in the code depends on this particular photo or its fruit count.

1. Copy the photo to `input/`, for example `input/my_fruits.jpg`.
2. Run `python src/detect.py --image input/my_fruits.jpg`. Results go to `output/my_fruits_*` and `debug/my_fruits/`.
3. Optional: add `input/my_fruits_reference_count.json` (`{"apples": 4, "oranges": 5, "source_type": "own_photo"}`,
   see `input/fruits_reference_count.json`) and run `python src/run_validation.py`. It processes every photo in
   `input/`, compares the detector with your count and lists real photos separately from synthetic images.

## Limitations

* **Background:** the border must mostly be table or cloth. A bowl that fills the frame or an orange
  table can break the model. Support surfaces are handled only if the fruits lie inside the surface.
* **Occlusion:** a fruit hidden by more than about half has no own distance peak. Piles (3-D stacks) are not handled.
* **Colour-similar varieties:** striped/blushed apples are recognised by their streaks. A smooth
  yellow-orange apple would still look like an orange, and a red blood orange like an apple.
  Mandarins vs oranges are not distinguished.
* **Contours:** where fruits overlap, a contour can be slightly off (for example, apple #1's outline
  in the real photo follows a shading edge on its left side). Counts and labels are unaffected.
* **Evidence:** one real photo (also used in development) plus synthetic images. More real photos are
  needed to claim general accuracy.

## Repository structure

```
guardex-ai-classical-object-detection/
├── src/
│   ├── detect.py            CLI + pipeline orchestration, annotation, debug images, reports
│   ├── segmentation.py      preprocessing, background + surface modes, hysteresis, morphology,
│   │                        edge barriers, markers, immersion watershed, merging
│   ├── classifier.py        shape / colour / streak / texture features and the APPLE-ORANGE rules
│   ├── synthetic_image.py   SYNTHETIC test-image renderer + ground truth
│   └── run_validation.py    batch run, scores, CSV/JSON, no-pretrained-model check
├── configs/config.yaml      every threshold
├── tests/test_task2.py      8 unit tests
├── input/                   fruits.jpg (real photo, Pexels) + fruits_reference_count.json + SOURCE_INFO.md,
│                            fruits_SYNTHETIC.jpg (+ _gt.json), synthetic_variants/
├── output/                  annotated images, masks, reports, logs, validation results
├── debug/                   intermediate images (real photo and main synthetic image)
├── docs/TECHNICAL_REPORT.md
├── IMAGE_ATTRIBUTION.md     source + licence of the real photo
└── PHOTO_SEARCH_LOG.md      how the photo was chosen, and why it has 3 + 2 fruits
```

## How this project was developed

This project was developed with substantial AI assistance. The code, tests and evaluation scripts were
developed and run with assistance from an AI coding assistant (Claude, using Claude Code). The project
documentation was also prepared with AI assistance, in working sessions directed by the repository owner,
Gaurav Dhakad. The Co-Authored-By trailer in the commit history records this assistance and is why GitHub
lists claude under Contributors.

Gaurav Dhakad's role:

- provided the Guardex AI assignment brief and set the constraints for the work: classical computer
  vision only, no pretrained detectors, no fabricated results, and honest reporting of limitations;
- reviewed and approved the technical plan before implementation started;
- required a real, openly licensed photograph with recorded attribution, asked for a further search
  when the chosen photo turned out to have 3 apples + 2 tangerines, and required that deviation to be
  disclosed rather than hidden;
- reviewed the final results and reports, confirmed the GitHub account, authorised publication, and
  takes responsibility for the published content.

The results in this README were produced by running the scripts in this repository; the tables were
copied from the files those runs wrote to `output/`, where they can be checked.

## License

Source code and documentation: MIT, see [LICENSE](LICENSE). The photograph `input/fruits.jpg` is **not**
covered by the MIT licence: it is by Tony Zohari, published under the Pexels License (see
[IMAGE_ATTRIBUTION.md](IMAGE_ATTRIBUTION.md)).
