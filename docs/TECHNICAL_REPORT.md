# Technical report — apple and orange detection with classical CV

The task is solved with classical computer vision on the CPU (Python, OpenCV, NumPy, PyYAML).
No neural network and no pretrained model is used .

All numbers below were produced by the evaluation scripts in this repository on this machine (Intel laptop
CPU (12th-gen / Alder Lake), Windows 11, Python 3.11, OpenCV 4.12).


### Input

`input/fruits.jpg` is the real photograph "Vibrant Fruits in Wooden Bowl Still
Life" by Tony Zohari, used under the Pexels License (https://www.pexels.com/photo/36737347/). It is
5134×3423 px and byte-identical to the downloaded original. It was **not** taken by the candidate.
- **Content:** 3 red/yellow striped apples and 2 tangerines, touching, in a large light-wood plate on blue/yellow cloth, with a dark background.
- **Deviation from the brief:** it has 3 + 2 fruits instead of 4–5 of each. About 360 candidate photos were reviewed and none met all the conditions.
- The 4–5 + 4–5 case is covered by synthetic images, which are clearly marked.

### Pipeline

1. **Preprocess:** resize to ≤ 1000 px and blur. Gray-world white balance is off by default: on this
   photo's dark/blue border it tinted everything orange, and a guard now applies it only for near-neutral borders.
2. **Background model:** robust median/MAD statistics of the image border in Lab and rg-chromaticity,
   giving a per-pixel distance in robust σ. Lightness has a low weight, so shadows stay background.
3. **Support surfaces:** a foreground blob larger than 12 % of the image cannot be a single fruit.
   Its colour is learned from a band along its own outer rim and added as a second background mode.
   This is accepted only if ≥ 50 % of the blob becomes background **and** an object-sized blob remains
   strictly inside it, not touching the rim. A cluster of touching fruits fails this test, which is
   covered by a unit test. This is what makes the wooden plate background.
4. **Threshold + morphology:** Otsu seeds (≥ 6 σ), hysteresis growth (45 %), opening, closing, hole filling, area filter.
5. **Separating touching fruits:**
   - Strong Lab edges inside the mask (above its 96th gradient percentile, long enough, away from
     specular highlights) are cut first. Overlapping fruits in the photo leave no neck in the
     silhouette, but the front fruit's outline is a sharp colour/shading step.
   - Then the distance transform gives one marker per fruit; the radius is measured from compact blobs that do not touch the border.
   - Immersion watershed on the distance map follows.
   - Parts are merged again unless separated by a real neck.
   - Finally a per-region opening (0.5 × radius) removes shadow tails.
6. **Shape filter:** circularity, solidity, aspect ratio, size and chroma. Rejections are reported with a reason.
7. **Features and rules:**
   - Hue votes of saturated pixels (orange vs red/green bands), circular hue spread, specular fraction.
   - **Red streaks**: median local std of a\* in windows of 0.15 × radius. This is one-sided apple evidence, because striped apples are red on yellow while citrus is one colour.
   - Texture is reported only.
   - A weighted evidence sum goes through a logistic function; a score > 0.5 means ORANGE.

### Results A: real photograph (development image)

| | detector | count by eye |
|---|---|---|
| apples | **3** | 3 |
| oranges (tangerines) | **2** | 2 |
| false detections / wrong labels | 0 / 0 | |
| rejected regions | 3 (cloth areas, "not round") | |
| runtime | 5.0 s in the last validation run (≈ 5–12 s across runs) | |

**Caveat:** the photo exposed four failures. The first run found 0–1 fruit:
- the plate counted as foreground;
- gray-world white balance tinted the image;
- overlapping fruits had no neck to cut;
- two yellow-orange apples were voted ORANGE by hue.

All four were fixed with general algorithm changes. No output was edited and no count was supplied.
The streak threshold was set after seeing this photo's values (apples 3.2–4.2, tangerines 1.5–2.0),
so this is a development result, **not** a held-out test.

### Results B: synthetic images (OpenCV renders, not photographs)

`python src/run_validation.py` ran on 11 synthetic images with 101 fruits. It matched
**101/101**, with false detections 0, missed
0 and wrong labels 0 (precision 1.0, recall
1.0, label accuracy 1.0). Every real-photo change was re-checked on this set.
The static check found no deep-learning API or model file (`no_pretrained_model_check` = True).

| image | GT apples / oranges | detected apples / oranges | false det. | missed | wrong label | ms |
|---|---|---|---|---|---|---|
| fruits_SYNTHETIC.jpg | 5 / 5 | 5 / 5 | 0 | 0 | 0 | 2026 |
| stress1_linen_SYNTHETIC.jpg | 4 / 5 | 4 / 5 | 0 | 0 | 0 | 2833 |
| stress2_slate_SYNTHETIC.jpg | 4 / 5 | 4 / 5 | 0 | 0 | 0 | 2659 |
| stress3_light_wood_SYNTHETIC.jpg | 4 / 4 | 4 / 4 | 0 | 0 | 0 | 2280 |
| stress4_white_plate_SYNTHETIC.jpg | 4 / 5 | 4 / 5 | 0 | 0 | 0 | 2375 |
| stress5_linen_SYNTHETIC.jpg | 5 / 5 | 5 / 5 | 0 | 0 | 0 | 2537 |
| stress6_slate_SYNTHETIC.jpg | 5 / 5 | 5 / 5 | 0 | 0 | 0 | 2608 |
| variant1_linen_SYNTHETIC.jpg | 5 / 5 | 5 / 5 | 0 | 0 | 0 | 2518 |
| variant2_slate_SYNTHETIC.jpg | 4 / 5 | 4 / 5 | 0 | 0 | 0 | 2389 |
| variant3_light_wood_SYNTHETIC.jpg | 4 / 4 | 4 / 4 | 0 | 0 | 0 | 2536 |
| variant4_white_plate_SYNTHETIC.jpg | 5 / 4 | 5 / 4 | 0 | 0 | 0 | 2539 |

### Results C: unit tests

`python tests/test_task2.py`: **8/8 pass**. They cover splitting touching discs, a fruit cluster not
being taken for a plate, an empty scene, grey and elongated rejects, the classifier rules, shape
features and watershed basins.

### Limitations (Task 2)

* There is one real photo, and it was also used for development. Accuracy on unseen photos is not measured.
* The border must be mostly table or cloth. A plate is handled only when the fruits lie inside it.
* Fruits more than about half hidden, or stacked, merge with a neighbour.
* A smooth yellow-orange apple or a red blood orange can still be misclassified. Mandarins and oranges are not distinguished.
* Contours at overlaps can follow a shading edge, which leaves the counts unaffected.
