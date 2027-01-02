# Experiment log

What we tried, what came out, and what we concluded: the shape classifier
and, since 2026-11-20, finding the bricks (YOLO-seg). Newest entries are at
the top.

Full curves, configs and confusion matrices are in W&B (team `lego-fhdo`,
project `lego-recognition`, link in the [README](../README.md#links)).
Unknown term? See [How to read this log](#how-to-read-this-log).

**Contents:** [Where we stand](#where-we-stand) ·
[How to read this log](#how-to-read-this-log) ·
[2026-12-30](#2026-12-30-inventory-count-per-photo) ·
[2026-12-28](#2026-12-28-exact-outlines-in---side) ·
[2026-12-23 (3)](#2026-12-23-3-height-from-a-second-photo-feasibility) ·
[2026-12-23 (2)](#2026-12-23-2-renders-from-the-sheet-camera-no-gain) ·
[2026-12-23](#2026-12-23-long-shadows-in-yolo-training-touching_v21) ·
[2026-12-22 (3)](#2026-12-22-3-yolo-input-size-for-the-larger-v3-sheets) ·
[2026-12-22 (2)](#2026-12-22-2-shadow-robust-yolo-seg-touching_v2) ·
[2026-12-22](#2026-12-22-fine-tuning-on-our-own-sheet-photos) ·
[2026-12-21](#2026-12-21-stage-2-class-expansion-41--79-parts-and-width48-backbone) ·
[2026-12-20 (3)](#2026-12-20-3-synthetic-touching-brick-yolo-touching_v1-and-aruco-fallback) ·
[2026-12-20 (2)](#2026-12-20-2-multi-pose-ldraw-calibrated-sizeprior) ·
[2026-12-20](#2026-12-20-background-mask-guard-in-singlepy-and-clean-3-seed-stage-1-retrain) ·
[2026-12-19 (2)](#2026-12-19-2-all-162-hand-corrected-yolo-train-labels-3-marker-homography-and-2-view-fusion) ·
[2026-12-19](#2026-12-19-stage-1-class-expansion-19--41-parts-and-ldraw-size-prior) ·
[2026-12-18](#2026-12-18-hand-corrected-yolo-labels-imgsz768-for-1x6-bricks-and-tta) ·
[2026-11-21](#2026-11-21-whole-pipeline-on-our-test-photos-internet--own-model-size-prior) ·
[2026-11-20](#2026-11-20-finding-bricks-with-yolo-seg-one-class-brick) ·
[2026-11-19](#2026-11-19-shape-models-on-our-own-photos) ·
[2026-11-18 (2)](#2026-11-18-2-training-with-renders--internet-photos) ·
[2026-11-18](#2026-11-18-internet-photos-first-large-real-photo-evaluation) ·
[2026-11-11](#2026-11-11-seeds-0-to-3-for-baseline-and-size-feature) ·
[2026-11-05](#2026-11-05-model-files-first-real-photos-default-model) ·
[2026-10-29](#2026-10-29-robust-brick-mask-contrast-stretch-run-to-run-variation) ·
[2026-10-23](#2026-10-23-shape-classifier-v0-on-renders) ·
[How to add an entry](#how-to-add-an-entry)

## Where we stand

State after the entry of 2026-12-30. Please update this section when you
add an entry.

Since 2026-11-21 `main` only keeps the team's training pipeline (now
`shape_stage2_w48`, 79 parts; `shape_stage1` and `shape_internet_own` stay as
the 41- and 19-part baseline configs). Runs with Kaggle renders, the size feature, without contrast stretch
or with `brick_mask` training images need the code of the Git tag `v1-legacy`;
their configs and `data/splits/renders.csv` are there too. The same holds for
the colour-threshold finder `find_bricks` and the evaluation on the
hand-checked crops (`eval_own.py --source crops`): the bricks are found by YOLO
only.

**What we know**

1. Baseline and size-feature runs reach 93.7–95.5 % top-1 on the render test
   set. Top-3 is almost 100 % (99.5–99.6 % on 2026-10-23): the mistakes are
   confusions between similar parts.
2. Two runs with the same config can differ by ~0.9 pp top-1 and by up to 34
   length errors. One run per variant is not enough to compare variants.
3. In the first baseline run, almost half of the errors (115 of 252) were the
   same part in a different length, because resizing to 96 × 96 removes the
   absolute size. Giving the network the measured size probably helps, but
   how much is still open: -39 % length errors against the worst baseline run,
   about -15 % against the newer ones.
   Seeds 0–3 on the current code
   (2026-11-11): 78.75 → 70.0 length errors on average (about -11 %) and
   +0.5 pp top-1, but the ranges overlap, so the effect is small and not
   final yet.
4. Contrast stretch is worse on renders (-2.1 pp) but much better on real
   photos: 25.8 % vs 2.5 % top-1 on the internet photos (val), significant on
   captures (McNemar 24 / 0, p < 0.001). It stays the default model.
5. On renders the model is underconfident: mean confidence 0.81 at 94.8 %
   accuracy. On real photos it is overconfident: 0.46 at 25.8 %.
6. The render-to-real gap is huge: ~92 % on renders vs 25.8 % on real photos
   for the default model; the greyscale baseline is at chance level (2.5 %,
   chance = 2 %). Part of it is preprocessing (shadows, light bricks on light
   background: about +6 pp with a stricter mask threshold), most of it is not.
7. Adding the internet photos to training (`shape_contrast_internet`) lifts
   internet val from 25.2 % to 93.4 % (3 seeds each) and costs nothing
   measurable on renders (92.2 % vs 92.0 %). Train and val photos come from
   the same camera rig, so this is an upper bound. On our own photos
   (2026-11-19): 49 % top-1 per crop vs 13 % for renders only.
8. The most frequent error on our own photos is a brick vs a plate with the
   same footprint (15–18 % of all crops): from above the height is hard to
   see.
9. Finding the bricks: `find_bricks` with a local background colour no
   longer finds shadows and light gradients (0 of 175 thrown-away crops). A
   YOLO-seg model trained from scratch finds every brick of val and test
   (recall 1.0, test mAP50-95 0.916), but its labels come from `find_bricks`:
   whether it separates touching bricks better is still open.
10. The whole pipeline on our test sheet photos (2026-11-21): 0.56 top-1 per
    brick with YOLO crops, the same as with crops cut by hand. Finding the
    bricks is not the bottleneck.
11. The size in mm from the sheet (long and short side) as a prior on the
    CNN scores: 0.56 → 0.81–0.82 top-1 on our test photos, no training.
    What is left is mostly brick vs plate with the same footprint.
12. A model without Kaggle renders (internet photos + renders, our renders,
    19 parts) is not better on our photos than renders + internet (0.51 vs
    0.56 on the 13 common parts, p = 0.39); with the size prior both are at
    ~0.81.
13. Training images cut out by YOLO instead of `brick_mask` (no shadow, as
    on the sheet): 0.821 → 0.844 on test with the size prior, better in all
    3 seeds. Default since 2026-11-21 (`mask: yolo`).
14. Hand-corrected YOLO labels (`cvat_A`: 42 val/test photos, 122 bricks,
    cast shadows removed, median area −12.6 %) show that YOLO finds every
    brick (Precision/Recall @ 0.50 = 1.000) while real mask mAP50-95 is
    0.604 on test (mean IoU 0.821) instead of the inflated draft score.
15. Fixing the 19 `1×6`/`MIXED` train labels (11 had cut-off ends or a false
    positive) and retraining YOLO-seg from scratch at `imgsz=768` with
    `flipud=0.5` fixes the P3 box-limit clipping on horizontal/vertical
    `1×6` bricks (1×6 test Recall@0.75: 0.444 → 0.778, 0 false positives,
    2.2 ms inference) and lifts the whole pipeline on test (3 seeds, refitted
    size prior) from 0.844 to 0.862 top-1 (macro-F1 0.837 → 0.862; 3009
    0.56 → 0.67, 3666 0.83 → 1.00). Default `IMGSZ = 768` since 2026-12-18.
    TTA (4×/8×) in the shape CNN was tested and not adopted (0.0 pp on val
    with size prior, McNemar p = 1.0).
16. Stage 1 class expansion (`configs/shape_stage1.yaml`, 19 → 41 classes:
    +22 basic bricks, plates, tiles and slopes from the TU Gdańsk dataset,
    plus aliases `6141 → 4073` and `3062 → 3062b` renders) keeps `internet/val`
    at 93.7 % top-1 across all 41 parts (98.0 % capture top-1; 18 original
    parts unchanged at 94.3 % vs 94.5 %; `4073` jumps 28.0 % → 92.5 %). On our
    54 test sheet photos (3 seeds, with the 41-part LDraw-calibrated size
    prior), `photo_top1` stays unchanged at 0.914 vs 0.907 (McNemar p = 1.0 on
    every seed) and `top1_k` (within the 19 parts) is 0.866 vs 0.862, while
    unrestricted per-brick `top1` drops −4.1 pp (0.862 → 0.821 [0.789, 0.877]);
    28 of 35 false positives into new classes (across 513 crops) go to slopes
    sharing the exact same footprint, while the 9 new basic bricks/plates cause
    0/513 false positives. Default model since 2026-12-19: `89lln462` (best
    Stage 1 seed on `internet/val`, 41 parts).
17. All 136 remaining YOLO `train` photos were corrected by hand in CVAT
    (162/162 shadow-free train labels, median −12.9 % extra shadow removed
    beyond automatic chroma trimming). Retraining `yolo26n-seg` from scratch
    (`clean162_base`, 150 epochs, `imgsz=768`, `cos_lr=True`, `flipud=0.5`,
    selected on the 14 hand-corrected val photos) lifts unseen `cvat_A` test
    Mask mAP50-95 from 0.634 to 0.837 (+20.3 pp), median IoU from 0.830 to
    0.925, and Recall@0.90 from 28 % to 73 % with 0 false positives. On desk
    photos under different lighting, measured sizes match real LEGO dimensions
    and recognition improves from 1/4 to 3–4/4. On the 54 old single-view test
    photos, using this YOLO with the *old* CNN drops per-brick top-1 (0.821 to
    0.651 on 41 parts; 0.862 to 0.741 on 19 parts) because of mask mismatch
    (−5.8 pp) and because the old `SizePrior` had been using cast-shadow width
    to separate bricks from plates within the same lighting session. Also added
    3-marker corner homography fallback (`sheet.py`) and optional 2-view fusion
    (`find_and_name(..., side_photo=...)`, `--side`).
18. A background-mask check in `legorec.segment.single` (`MASK_VERSION = 2`,
    `_is_background_mask`: falls back to `brick_mask` when a YOLO mask mostly
    covers border colour or misses >50 % of the brick) fixes `clean162_base`
    clipping black bricks on white `internet_photos` (177/1,565 broken masks
    caught on val). Retraining `configs/shape_stage1.yaml` (3 seeds: `cpdo6z5r`,
    `vjrecgoe`, `empgx48p`) on guarded `m2` masks restores `internet/val` to
    93.6 % top-1 (`[93.3, 93.7]`, 97.9 % capture, 0.927 macro-F1 vs. 90.4 % for
    old-mask seeds and 91.8 % for unguarded `eg5qmg6p` on `m2` crops, McNemar
    p < 0.001 / p ≤ 0.027 on images), lifts the 54 own test photos on
    `clean162_base` from 0.571 to 0.618 raw CNN (+4.7 pp) and from 0.651 to
    0.700 (`[0.673, 0.737]`, +4.9 pp) with `SizePrior`, and hits 4/4 in 2-view
    mode on the bright 3-marker desk pair (`cpdo6z5r` and `empgx48p`). Default
    model since 2026-12-20: `cpdo6z5r` (best `m2` seed by `internet/val`
    macro-F1: 0.9290, 93.7 % top-1).
19. Replacing the single Gaussian per part in `SizePrior` with two LDraw-based
    resting poses (flat `(L, W)` and side-lying `(L, H)` in
    `SizePrior.fit_multipose()`, uniform `logsumexp`, small clusters pulled
    toward the LDraw estimate with `PRIOR_STRENGTH = 5`, touching-brick
    outliers dropped) fixes the wide spreads on bricks (`3004` `sd_short`
    0.118 → 0.053/0.060, `3062b` `sd_long` 0.223 → 0.057/0.050) and covers
    side-lying bricks and edge-on plates. Without retraining the CNN, `val`
    (3-seed `m2`) rises from 0.690 to 0.755 top-1 (macro-F1 0.588 → 0.713) and
    `test` (54 photos, 171 bricks) rises from 0.700 to 0.774 top-1 (+7.4 pp),
    0.766 to 0.852 `photo_top1` (+8.6 pp), and 0.483 to 0.612 macro-F1
    (+12.9 pp), halving false positives into the 22 new Stage 1 classes
    (44 → 21). Default `cpdo6z5r` reaches 0.789 top-1 / 0.959 top-3 / 0.852
    `photo_top1` on shadow-free single-view test photos and 4/4 in 2-view mode
    on the bright 3-marker desk pair (`3062b` confidence 86 % → 93 %).
20. Training `yolo26n-seg` from scratch (`touching_v1`, 80 epochs, `imgsz=768`)
    on the 162 hand-corrected train sheets plus 500 synthetic touching-brick
    sheets (3,527 pasted train cutouts on inpainted backgrounds, zero val/test
    leakage) improves unseen isolated `cvat_A` test masks over `clean162_base`
    (Box mAP50-95 0.846 → 0.887, Mask mAP50-95 0.837 → 0.842, median IoU
    0.925 → 0.933, Recall@0.90 73 % → 77 %, 0 FP) and separates 4/4 bricks on
    a live touching cluster where `clean162_base` merged all 4 into one blob.
    With `data/reference/part_sizes.csv` refitted on `touching_v1`, default
    `cpdo6z5r` holds 0.789 top-1 / 0.959 top-3 on the 54 own test photos
    (3-seed mean 0.764 vs 0.774). Also added a CLAHE + unsharp ArUco fallback
    in `sheet.py` that recovers blurry far markers on angled `--side` photos.
21. Stage 2 class expansion (`configs/shape_stage2_w48.yaml`, 41 → 79 parts:
    +38 well-populated parts from the TU Gdańsk dataset across classic plates,
    jumpers, tiles, cones/dishes, curved slopes/arches, clips/brackets/panels,
    and basic Technic beams/gears, excluding sparse `< 20`-capture parts and
    top-down-identical SNOT/Technic bricks) trained on `touching_v1` `m2`
    masks (`236,232` images/epoch) reaches **94.9 %** top-1 (**98.5 %**
    capture top-1, **0.943** macro-F1) across all 79 parts on `internet/val`
    (`width=48`, `805swy98`, 2.66M params, vs. 94.1 % / 98.1 % / 0.937 for
    `width=32`, `sy1qfo9s`), with 94.5–96.8 % on the three new part groups and
    98.3 % capture top-1 on the 41 shared Stage 1 parts (McNemar p = 1.0 vs.
    `cpdo6z5r`). On our 54 own test sheet photos (19 original parts, with the
    154-row multi-pose `SizePrior`), `photo_top1` stays unchanged at **0.833**
    (McNemar p = 1.0) and raw CNN `top1_k` improves over all 3 Stage 1 seeds
    (0.673 vs. 0.626–0.655), while unrestricted per-crop top-1 with `SizePrior`
    is **0.731** (vs. 0.764 Stage 1 mean / 0.789 `cpdo6z5r`): only 6/171
    (3.5 %) crops land in the 38 new classes (32 of 38 cause 0/171 FP). On the
    live 4-view 9-brick desk pile (`quad10`), `805swy98` matches `cpdo6z5r` at
    7/9 right. Default model since 2026-12-21: `805swy98` (79 parts, `width=48`).
22. Fine-tuning `805swy98` on the own train photos of all 19 parts
    (`configs/shape_finetune_own.yaml`, 3 seeds) lifts own `val` from 0.713 to
    0.877 top-1 (`[0.862, 0.897]`, with `SizePrior`) and costs 0.5–0.8 pp on
    `internet/val`. The gain is only in session `IMG_3415-3577` (0.65 → 0.88);
    `IMG_8817-8922` stays at 0.88. In a check across sessions, parts without
    own photos got worse. Not the default: needs a new session first.
23. Training `yolo26n-seg` from scratch (`touching_v2`, 80 epochs, `imgsz=768`,
    hash `1eb781`) with 12 new hand-corrected hard-shadow desk photos
    (`MIXED_desk_shadow_01..12`, 76 bricks, pinned as `train`) and 550
    synthetic touching sheets (263 hard directional shadows + 287 soft
    shadows, 3,629 bricks, zero val/test leakage) keeps unseen `cvat_A` test
    performance close to `touching_v1` (Box mAP50-95 0.887 → 0.891, Mask
    mAP50-95 0.842 → 0.838, median IoU 0.933 → 0.925, 0 FP) while raising
    unseen live desk pairs from 17/31 (55 %) to 26/31 (84 %) with 0 shadow
    false positives (`pair14` 3/9 → 6/9, `pair13` 4/9 → 8/9, 4-brick cluster
    3/4 → 4/4, `quad10` 7/9 → 8/9). With `data/reference/part_sizes.csv`
    refitted on `touching_v2`, default `805swy98` improves on the 54 own test
    sheet photos from 0.731 to **0.749** top-1 (0.942 → **0.947** top-3,
    0.833 → **0.852** `photo_top1`). Default `models/bricks_yolo.pt` until
    2026-12-23.
24. `touching_v2` still took long shadows for bricks. 11 more desk photos plus
    synthetic shadows up to 160 px long (`touching_v2.1`, hash `8a3716`) cut
    the false finds on four hard photos from 16 to 4 and lift Mask mAP50-95 on
    `cvat_A` test from 0.832 to 0.848. Part accuracy on the 54 test photos is
    unchanged; four live desk scenes drop from 26/31 to 23/31 (missed bricks
    under flash and in steep views). Default since 2026-12-23.
25. The fine-tuned shape models help only a little on a new session: 103–105
    instead of 99 of 135 bricks on 15 desk photos (3 seeds), against 0.75 → 0.88–0.90
    on the 54 test photos of the old sessions.
26. Renders of all 79 parts from the real sheet camera position (18,960 images)
    do not help on our photos: 97–98 of 135 bricks, 100–102 without them. Even
    on unseen renders of the same kind the CNN stays at 86 %, because many
    views from straight above look alike.
27. A second, tilted photo does carry the height (feasibility test, 81 bricks):
    fitting the exact LDraw shapes to the outlines in both photos lifts the
    right part names from 61 to 65 with the default CNN and from 62–63 to 72–75
    with the CNNs fine-tuned on own photos.
28. The outlines are now part of `--side` (2026-12-28): 61 → 66 of the same 81
    bricks with the default CNN, 62–63 → 75 with the fine-tuned ones. The
    focal length comes from the markers, so it is not tied to one phone. A new
    pair on the A3 sheet gives 9 of 9 (7 without the outlines).
29. The inventory (`legorec.inventory`, 2026-12-30) counts the bricks per part
    and colour. On 28 labelled test photos the number of bricks is always
    right and the count per part on 17 (61 %); all mistakes come from the
    shape model. Colours are not checked yet.

**Open**

- [ ] Take test photos on the printed v3 sheets: A3 has one real photo pair
      (2026-12-28), A4 is only tested with drawn sheets (2026-12-22 (3)).
- [ ] Evaluate the fine-tuned models (`773ry4ov`, `mh7qjhqt`, `dabeovu1`) on
      a new session with other bricks before one becomes the default
      (2026-12-22). Done on 2026-12-23: small gain on
      the new desk session, but parts without own photos get worse on sheet
      renders. Not the default.
- [x] Seeds 0–3 for baseline and size feature on the current code
      (2026-11-11).
- [x] Contrast stretch seeds 0–2 (2026-11-18 (2); contrast stretch is default
      since `v1-legacy`).
- [ ] Sync the offline runs of 2026-11-11 to W&B.
- [ ] Fill in the missing numbers (tbd): real photos on 2026-11-05, run
      `lydt7czi` on 2026-10-29.
- [x] Real photos: compare baseline and contrast stretch on the same photos
      with a paired test (McNemar). → 2026-11-18 (internet photos).
- [ ] Find out which colours the contrast-stretch gain comes from.
- [x] Train on renders + `internet/train`, evaluate on `internet/val`.
      → 2026-11-18 (2).
- [x] Evaluate the renders-only and the mixed models on our own photos.
      → 2026-11-19 (all photos, exploration; a frozen test session is
      still missing). The new default model is not set yet.
- [x] Class list renders ∪ internet (18 parts), see 2026-11-19.
      → `shape_internet_own`, 19 parts (2026-11-21).
- [x] Seeds 1 and 2 for `shape_internet_own` (2026-11-21).
- [ ] YOLO on light bricks on a light page (now 22 % fallback on
      `internet_photos` with `m2`), then remove `brick_mask`.
- [ ] Brick vs plate: estimate 3D brick height from the `--side` photo
      (`solvePnP`) and collect a small 2-view val set (~15–20 pairs) to test
      it (`--side` logit fusion implemented on 2026-12-19; shadow width
      discarded). Outlines built in on 2026-12-28; the set of new pairs with
      other parts is still open.
- [ ] A new photo session as a frozen test (2026-11-21).
- [ ] Train and evaluate YOLO on photos with touching bricks and piles
      (synthetic copy-paste model `touching_v1` adopted on 2026-12-20 (3);
      replaced by hard-shadow-robust `touching_v2` on 2026-12-22 (2) and
      `touching_v2.1` on 2026-12-23; real
      pile photos for a formal touching-brick test set still open).
- [x] Retrain the 41-part Stage 1 shape CNN without letting `clean162_base`
      mask out black bricks on white `internet_photos` backgrounds (`MASK_VERSION = 2`
      in `single.py` + 3-seed retrain `cpdo6z5r`, `vjrecgoe`, `empgx48p`,
      2026-12-20).
- [ ] Correct the remaining uncorrected val / test sheet photos in CVAT
      (`cvat_A`, 42 photos, done on 2026-12-18; `cvat_B`, 41 photos, still
      open).
- [ ] Photograph real sheet examples of the 22 new Stage 1 parts to evaluate
      real-sheet recall on unseen parts and replace their LDraw-estimated
      (`n = 0`) rows in `data/reference/part_sizes.csv` (2026-12-19).
- [x] Switch `models/shape.pt` to Stage 1 (`89lln462` on 2026-12-19; updated
      to `m2`-retrained `cpdo6z5r` on 2026-12-20) and Stage 2 (`805swy98`,
      79 parts, `width=48`, on 2026-12-21).
- [ ] Sync the offline Stage 1 and Stage 2 runs (`2oa5uies`, `89lln462`,
      `taz9jv2r`, `eg5qmg6p`, `cpdo6z5r`, `vjrecgoe`, `empgx48p`, `sy1qfo9s`,
      `805swy98`) to W&B and tag `805swy98` as `shape-cnn:default`.
- [ ] Shadows: `brick_mask` counts the shadow as brick. Fix it, then check on
      renders that nothing gets worse (`scripts/check_preprocess.py`, removed
      on 2026-11-21, in the Git history). Partly done: training images now
      use YOLO masks (`mask: yolo`), `brick_mask` only as fallback.
- [x] Size feature on real photos: calibrate `real_scale` (e.g. grey card +
      fixed camera). The size distribution will differ: renders show random
      3D poses, real bricks lie flat. → 1.28 for sheet crops (2026-11-21);
      the size prior on the sheet replaces it for now.
- [ ] Plate 2×2 vs plate 2×2 with 2 studs (13 errors, same size): try
      `size: 128`.
- [x] Calibrate the confidences (temperature scaling on val) before using them
      to flag unsure bricks (`scripts/calibrate.py`, 1-param shared scale
      `0.7392` in `data/reference/calibration.json`, val LOO-CV ECE
      0.159 → 0.086, test ECE 0.107 → 0.060, 2026-12-21).
- [x] Store `PREPROCESS_VERSION` in the checkpoints and warn on a mismatch
      (`preprocess` field saved in `save_checkpoint` and checked with a warning
      in `ShapeClassifier`, PR #69).

## How to read this log

- **Data:** unless an entry says otherwise, all numbers are on the **render
  test set**: 4,000 rendered images (80 per part) that the model never sees
  during training. Results on real photos are marked as such.
- **Top-1:** share of test images where the model's first guess is right.
  **pp** = percentage points.
- **Length errors:** test images where the model mixed up two parts that
  differ only in length, like brick 1×3 and 1×4: same family and width,
  different length (`PART_GEOMETRY` / `LENGTH_PAIRS` in
  [`metrics.py`](../src/legorec/eval/metrics.py)). **Changed on 2026-11-21:**
  before, the list was collected from the errors of the first baseline run
  (17 pairs, some of them look-alikes such as brick 1×1 / slope 2×1). All
  length-error numbers in entries up to 2026-11-20 use that old list and are
  not comparable with newer ones.
  **Other errors:** all other wrong answers. Both are counts out of 4,000
  images. Example: 115 + 137 = 252 errors means 93.7 % top-1.
- **Run:** the W&B run. Newer entries use the run id (`hki5v89j`), older ones
  the random run name (`wobbly-feather-2`). The checkpoint of a run is
  `models/shape_<run id>.pt`.
- **Config:** the files in [`configs/`](../configs/). The older ones
  (baseline, size feature, contrast stretch, `shape_contrast_internet`) are
  in the Git tag `v1-legacy`.
- **Code:** which version of the code trained the model, see the table below.
  Preprocessing and training changed in between, so runs from different code
  versions are not perfectly comparable.
- **More terms** (seed, macro-F1, calibration …):
  [Glossary in the README](../README.md#glossary).
- **Corrections:** we never delete old results. When a conclusion turns out to
  be wrong, we add a correction and mark the old text (example: finding 5 of
  2026-10-23).

Code versions in the column *Code*:

| Code | Meaning |
|---|---|
| first script | the first training script, before the code moved into `src/legorec` |
| repo before #13 | shape classifier v0 in the repo ([#11](https://github.com/BluePineappleCake/lego-recognition-fhdo/pull/11)) |
| after #13 | training code simplified, mixed precision removed ([#13](https://github.com/BluePineappleCake/lego-recognition-fhdo/pull/13)) |
| mask2 | robust brick mask, `PREPROCESS_VERSION = "mask2"` ([#14](https://github.com/BluePineappleCake/lego-recognition-fhdo/pull/14)) |
| mask2-pad | the crop square is padded at the image edge instead of shifted ([#18](https://github.com/BluePineappleCake/lego-recognition-fhdo/pull/18)). First runs: 2026-11-11. All runs of 2026-11-21 use it. |
| mask2-pad-grey | numpy images (sheet crops, and with `mask: yolo` the training images) get exactly PIL's grey values instead of values up to 1 lower ([#36](https://github.com/BluePineappleCake/lego-recognition-fhdo/pull/36)). Caches are rebuilt; no run with it yet. |
| one way | same `PREPROCESS_VERSION`: only the way of `shape_internet_own` is left (Kaggle renders, size feature, `contrast: none`, `brick_mask` training images and their settings removed; tag `v1-legacy`). The scores of `ok1tq8ks` are unchanged, bit for bit (9 sheet crops, 4 internet photos). A new run with the same seed is not bit-identical to before: the removed size-noise step drew random numbers. Cache names changed, caches are rebuilt. |
| yolo only |  the colour-threshold finder (`find_bricks`, `--method threshold`, `--source threshold`) and the hand-checked crops (`--source crops`, `data/raw/own_crops`) are gone (tag `v1-legacy`); `eval_own.py` only evaluates the whole pipeline on the sheet photos. `export_yolo.py` drafts labels with YOLO instead of `find_bricks`. Results of `ok1tq8ks` unchanged (0.830 top-1 on test with the size prior). |
| structure | `legorec.pipeline`, `ShapeClassifier` only takes BrickCrops (`legorec.shape.classifier`), training split into `training.py` / `training_data.py`; no change in behaviour (scores of `ok1tq8ks` bit for bit the same, same cache files). |
| stage1 + 768 | `IMGSZ = 768` in YOLO (`bricks.py`, [#68](https://github.com/BluePineappleCake/lego-recognition-fhdo/pull/68)), colour pipeline wired in ([#70](https://github.com/BluePineappleCake/lego-recognition-fhdo/pull/70)), 41-part Stage 1 config and LDraw size prior ([#71](https://github.com/BluePineappleCake/lego-recognition-fhdo/pull/71)). |
| clean162 + m2 | 162/162 hand-corrected YOLO train labels, 3-marker fallback, `--side` 2-view fusion ([#72](https://github.com/BluePineappleCake/lego-recognition-fhdo/pull/72)), `MASK_VERSION = 2` background-mask check in `single.py` ([#73](https://github.com/BluePineappleCake/lego-recognition-fhdo/pull/73)), multi-pose `SizePrior.fit_multipose()` replacing `fill_from_nominal()` ([#74](https://github.com/BluePineappleCake/lego-recognition-fhdo/pull/74), [#75](https://github.com/BluePineappleCake/lego-recognition-fhdo/pull/75)). |
| touching + aruco | Synthetic touching-brick YOLO (`touching_v1`) as `models/bricks_yolo.pt`, refitted `data/reference/part_sizes.csv`, and relaxed CLAHE + unsharp ArUco fallback in `sheet.py` (`_detect_markers`). |
| stage2-79 | Exclusive brick masks, side-mask quality gate, occlusion-aware `SizePrior`, multi-side fusion ([#79](https://github.com/BluePineappleCake/lego-recognition-fhdo/pull/79), [#80](https://github.com/BluePineappleCake/lego-recognition-fhdo/pull/80)), and 79-part Stage 2 splits / configs / `part_sizes.csv`. |
| touching_v2 | 12 hand-corrected hard-shadow desk photos (`MIXED_desk_shadow_01..12`, pinned `train`), hard-shadow-robust YOLO-seg `touching_v2` (`1eb781`) as `models/bricks_yolo.pt`, and refitted `data/reference/part_sizes.csv` ([#85](https://github.com/BluePineappleCake/lego-recognition-fhdo/pull/85)). |
| touching_v2.1 | 15 more hand-corrected desk photos (`MIXED_desk_shadow_13..27`, 11 `train` / 4 `test`), YOLO-seg `touching_v2.1` (`8a3716`) as `models/bricks_yolo.pt`, refitted `data/reference/part_sizes.csv`, and `--sheet-camera` in `scripts/render_ldraw.py` ([#86](https://github.com/BluePineappleCake/lego-recognition-fhdo/pull/86)). |
| side outlines | `--side` compares the exact outlines of every part (`legorec.shape.outlines`, `data/reference/part_shapes.json`) instead of the size prior (branch `shape/side-outlines`). Without `--side` nothing changes. Current code. |

## 2026-12-30: Inventory: count per photo

**Question:** Step 5 of the pipeline is the inventory: count the bricks on a
photo per part (and later per colour). How often is the whole count of a
photo right, and where do the mistakes come from: finding (YOLO) or naming
(shape model)?

**Setup:** `legorec.inventory` (`count_bricks`, `compare_inventories`) on the
output of `find_and_name` (YOLO-seg `touching_v2.1`, shape model `805swy98`
with the size prior), `main` of 2026-12-30, run on Kaggle. Test photos of
`sheets.csv` that have a label file in `data/labels/sheets` (the truth for the
number of bricks): 28 of 54, the other 26 have no label file and are not
counted. The part comes from the folder; MIXED left out. No colour
yet (no colour labels per brick). `scripts/eval_count.py` does the same.

**Result** (28 test photos, 85 bricks):

| Level | Right |
|---|---|
| number of bricks right (`total`) | **28 / 28** (100 %) |
| count per part right (`parts`) | **17 / 28** (61 %) |
| bricks with the right part | 62 / 85 (73 %) |

The 11 wrong photos, all with the right number of bricks:

| Photo | Truth | Counted |
|---|---|---|
| 3001_IMG_3487 | 3001 × 4 | 3001 × 2, 3010 × 2 |
| 3003_IMG_3441 | 3003 × 6 | 3022 × 5, 3003 × 1 |
| 3003_IMG_3495 | 3003 × 6 | 3004 × 3, 3003 × 2, 44728 × 1 |
| 3004_IMG_3437 | 3004 × 5 | 3004 × 4, 3040b × 1 |
| 3004_IMG_3558 | 3004 × 5 | 3004 × 2, 3040b × 2, 3023 × 1 |
| 3009_IMG_3530 | 3009 × 1 | 3666 × 1 |
| 3009_IMG_8820 | 3009 × 1 | 15254 × 1 |
| 3010_IMG_8883 | 3010 × 2 | 3010 × 1, 3659 × 1 |
| 3021_IMG_8911 | 3021 × 3 | 3002 × 1, 3622 × 1, 3623 × 1 |
| 3022_IMG_8919 | 3022 × 3 | 3022 × 2, 11477 × 1 |
| 3622_IMG_8905 | 3622 × 3 | 3622 × 2, 3623 × 1 |

Two kinds of mistakes stand out: a brick named as the plate with the same
footprint (3003 → 3022, 3009 → 3666, 3622 → 3623; 5 photos) and parts that
are not on any of our photos (44728, 3040b, 15254, 3659, 11477; 6 photos).

**Conclusion:** counting itself is not the problem: YOLO finds every brick and
none twice on these 28 photos. All wrong counts come from the shape model.
A photo is only right if every brick is, so 73 % per brick becomes 61 % per
photo. Only 28 photos with one part each, so touching bricks and MIXED photos
are not tested.

**Open:** colour labels per brick for the test photos, then the `exact` level
(part and colour); MIXED photos need part labels per brick. Once the set to
build is chosen, allowing only its parts could remove the mistakes with parts
that are not on our photos.

## 2026-12-28: Exact outlines in `--side`

**Question:** Does the outline comparison of 2026-12-23 (3) keep its gain when
it is built into the pipeline, without a fixed focal length and without the
LDraw library on the computer?

**Setup:** the same 13 desk scenes (81 bricks, always the same 9 parts).
`legorec.shape.outlines` works like the test, with these differences:

- **Focal length:** not fixed to 25.8 mm any more, but the one that fits the
  markers of all photos of a scene best (13–80 mm). 11 of 13 scenes give
  25.5–26.6 mm, the other two 24.0 and 28.2 mm.
- **Shapes:** `data/reference/part_shapes.json` (62 KB) has the outer corners of
  all 79 parts. `scripts/size_check.py --ldraw` writes it.
- **Left and right:** the test script mirrored the parts, so a left wedge plate
  looked like the right one. Fixed; none of the 9 parts is affected.
- **Weights:** the outline score replaces the size prior, because the outline
  contains the size already. Keeping both was worse for all 7 models. The other
  settings hardly matter (default CNN 64–68 of 81).

**Result:** one run per checkpoint, right part names of 81.

| Shape model | `--side` before | `--side` with outlines |
|---|---:|---:|
| `805swy98` (default) | 61 | **66** (6 better, 1 worse) |
| Fine-tuned on own photos, 3 seeds | 62–63 | **75** (13–14 better, 1 worse) |
| Own photos + sheet renders, 3 seeds | 59 | **71–73** (15 better, 1–3 worse) |

`find_and_name` on the photos themselves gives the same 66 for the default. The
outlines alone, without a CNN, name 49. It takes about 0.3–0.6 s per brick.

**New pair on the A3 sheet (2026-12-30):** the first real photos on the printed
A3 sheet, taken after the code and its weights were fixed. The same 9 parts in a
new layout, side photo tilted by 41°, true names read off the photos. All 10
markers and all 9 bricks are found in both photos, with no false find.

| Shape model | Top only | `--side` before | `--side` with outlines |
|---|---:|---:|---:|
| `805swy98` (default) | 7/9 | 7/9 | **9/9** |
| Fine-tuned on own photos, 3 seeds | 6–7/9 | 8/9 | **9/9** |

The grey card is still missing on the sheet, so colours were not tested.

**Limits:** the weights were chosen on the 81 bricks. Chosen without the
layout they are tested on, the default CNN had 65 (2026-12-23 (3)). Confidences
are too low for the fine-tuned models (72 % on average, 93 % right).

**Conclusion:** `--side` uses the outlines from now on. Photos without `--side`
get the same answers as before.

**Open:** new photo pairs with other parts, taken with another phone; then
decide again whether a fine-tuned model becomes the default.

## 2026-12-23 (3): Height from a second photo (feasibility)

**Question:** Straight from above a brick looks like its plate. Can we measure
the height from the tilted `--side` photo, and does it improve the part names?

**Setup:** 13 desk scenes we already had (2026-12-20 to 2026-12-23), each with
one top photo and 1–3 tilted ones (32–62°): 81 bricks with a usable side view,
part and pose labelled by eye. Always the same 9 bricks, and some scenes show
the same layout (10 different layouts). The camera pose comes from all ArUco
corners; the focal length (25.8 mm, 35 mm equivalent) from the tilted photos,
because the files carry no EXIF data.

**Result 1: height.** A box fitted to both outlines gives the height with a
median error of 2.1 mm, mostly too low (tilt above 45°: 1.6 mm). At a threshold
of 8 mm, 41 of 47 flat-lying parts are correctly called plate or brick. Added to
the scores as a single number it does not help (3 names better, 3 worse).

**Result 2: exact shapes.** Every part (79) in 6 resting poses is fitted to the
outlines of all views, and the remaining error in mm is added to the scores.
Settings (weight, floor, share of the old size prior) were chosen without the
layout they are tested on:

| Shape model | Top only | Top + side today | Top + side + exact outlines |
|---|---:|---:|---:|
| `805swy98` (default) | 55 | 61 | **65** (6 better, 2 worse) |
| Fine-tuned on own photos, 3 seeds | 57–59 | 62–63 | **72–75** (11–14 better, 1–2 worse) |
| Own photos + sheet renders, 3 seeds | 56–57 | 59 | **69–71** (13–14 better, 2–3 worse) |

The outline alone, without any CNN, puts the true part first for 24 of 81 bricks
from the top photo and for 46 with the side photo.

**Limits:** few bricks, no part without own photos among them, no scene from
another phone. Wavy paper bends the geometry (one photo is off by up to 6 mm at
the markers). Parts with nearly the same outline stay open (`3002`/`6215`
upside down, `3023`/`85984`).

**Conclusion:** Feasible and worth building into `--side`. The tests so far are
scripts outside the repository.

**Open:** pipeline integration; a fresh set of photo pairs with other parts.

## 2026-12-23 (2): Renders from the sheet camera (no gain)

**Question:** Most wrong names on the desk photos are bricks on their side or
upright bricks taken for plates. The internet renders already show all poses,
but from very close: the camera of `render_ldraw.py` is about 3 brick radii
away, on our photos it is 20–30. Do renders from the real camera position help?

**Setup:**

- **Renders:** new option `--sheet-camera` in `scripts/render_ldraw.py`
  (straight down from 21.5–35 cm, brick up to 8 cm beside the point below the
  camera). 79 parts × 120 poses from the drop simulation × 2 views = 18,960
  images, scaled to 8 px/mm and cut out by `touching_v2.1`. 10 % of the poses
  (1,874 images) were held out.
  `--poses 120 --views 2 --sheet-camera --samples 32 --floors petrol grey white
  --trans-share 0.05 --seed 7`
- **Training:** short fine-tuning of `805swy98` as on 2026-12-22 (3 epochs, peak
  learning rate 3e-4, last epoch, seeds 0–2), always with the 13,646 internet
  photos. **C** (control): nothing else. **R**: + sheet renders. **O**: + own
  photos (the runs of 2026-12-22). **OR**: + own photos + sheet renders.

**Result 1: our photos,** whole pipeline with `SizePrior`, range over 3 seeds:

| Variant | 15 desk photos (135 bricks) | on their side (58) | Own `val` (87) | Own test (171) | Held-out renders, CNN only |
|---|---:|---:|---:|---:|---:|
| `805swy98` | 99 | 41 | 0.724 | 0.749 | 0.768 |
| C | 100–102 | 41–42 | 0.713–0.724 | 0.737–0.760 | 0.780–0.785 |
| **R** | 97–98 | 37 | 0.713–0.747 | 0.737 | 0.857–0.862 |
| O | **103–105** | 41–43 | 0.885–0.897 | 0.877–0.901 | 0.70–0.73 |
| OR | 98–100 | 39–40 | 0.897–0.920 | 0.901 | 0.855–0.860 |

**Result 2: do parts without own photos suffer?** CNN only, 60 parts without
own photos, range over 3 seeds:

| | `805swy98` | O | OR |
|---|---:|---:|---:|
| Held-out sheet renders: top-1 | 0.766 | 0.711–0.732 | 0.871–0.875 |
| … wrongly called one of the 19 parts with own photos | 7 % | 13–15 % | 3 % |
| `internet/val`: top-1 | 0.950 | 0.945–0.949 | 0.945–0.947 |

OR was trained on the same kind of renders, so these numbers favour it.

**Conclusion:** The renders improve renders, not photos. On our photos R is not
better than the control, on lying bricks it is slightly worse (a lying `3062b`
is now called `64288`). `805swy98` stays the default. The fine-tuned O models
forget parts without own photos, which explains why they should not become the
default either. Even on held-out renders the CNN only reaches 86 %: from
straight above, a `3003` on its side looks like a `3004`, and a brick like its
plate. More pictures from above do not fix that, a second view or the height can.

**Open:** height from the `--side` photo; own photos of more parts.

## 2026-12-23: Long shadows in YOLO training (`touching_v2.1`)

**Question:** On a new desk photo with very hard side light, `touching_v2`
outlined 6 shadows as bricks. Do more real desk photos fix that, or do the
synthetic shadows have to be longer? They were 14–36 px long, real ones on our
desk photos about 100–200 px.

**Setup:**

- **New photos:** 15 mixed desk photos (`MIXED_desk_shadow_13..27`, the same 9
  bricks in new layouts, 135 bricks), corrected by hand in CVAT. Split fixed
  before the first training: `16, 20, 24, 27` are `test`, the other 11 `train`.
- **Two trainings,** both with the `touching_v2` recipe (`yolo26n-seg.yaml`
  from scratch, 80 epochs, `imgsz=768`, seed 0): **A** adds only the 11 new
  train photos (23 desk sheets × 6), **B** also makes the synthetic hard
  shadows longer and softer (14–160 px, blur sigma 1.4–6.0).
- `data/reference/part_sizes.csv` was refitted for each model.

**Result 1: Finding the bricks.** IoU is the mean over all hand-labelled
bricks. Every model finds every brick on the test photos of this table.

| | `touching_v2` | A | **B = `touching_v2.1`** |
|---|---:|---:|---:|
| 4 new desk test photos (36 bricks): IoU / false finds | 0.917 / 2 | 0.929 / 0 | **0.932** / 1 |
| `cvat_A` test (29 photos, 88 bricks): IoU / false finds | 0.916 / 0 | 0.918 / 0 | **0.920** / 0 |
| `cvat_A` test: Box / Mask mAP50-95 | 0.887 / 0.832 | – | **0.897 / 0.848** |
| `cvat_A` val (14 photos): Box / Mask mAP50-95 | 0.902 / 0.865 | – | **0.925 / 0.870** |
| Problem photo + 2 side views + 1 more desk photo: false finds, counted by eye | 16 | 9 | **4** |

The mAP values of `touching_v2` were measured again with the same script, so
they differ slightly from the entry of 2026-12-22 (2). The four photos of the
last row gave us the idea for the longer shadows, so they are not an unbiased
test.

**Result 2: Naming the parts (`805swy98`).**

| | `touching_v2` | A | **`touching_v2.1`** |
|---|---:|---:|---:|
| 54 own test photos (171 bricks): `top1` / `photo_top1` | 0.749 / 0.852 | 0.754 / 0.833 | 0.749 / 0.852 |
| Own `val` (87 bricks): `top1` / `photo_top1` | 0.747 / 0.926 | 0.736 / 0.889 | 0.724 / 0.889 |
| 15 new desk photos, right parts per photo summed up | 101/135 | 104/135 | 102/135 |
| `pair14` / `pair13` / 4-brick cluster / `quad10`, all views | 7 / 8 / 4 / 7 | 7 / 8 / 4 / 6 | 6 / 8 / 4 / 5 |
| Sum of these four scenes | **26/31** | 25/31 | 23/31 |

**Where `touching_v2.1` is worse:** it misses a flash-lit white brick on
`quad10` (split into two finds with confidence 0.21 and 0.15, below our 0.25)
and a small dark `4073` on two steep side views that `touching_v2` finds; on a
third one it merges it with its neighbour.

**Result 3: What still goes wrong.** Every one of the 135 bricks was labelled
by eye with part and pose. `805swy98` names 99 of them right (73 %):

| Pose | Right | Typical mistakes |
|---|---:|---|
| Upright (studs up) | 11/25 | brick and plate mixed up (`3023`/`3004`, `3003`/`3022`, `3002`/`3021`) |
| Upside down | 47/52 | `3002` called `6215` |
| On its side or end | 41/58 | `3003` called `3004`, `3001` called `3010` |

**Result 4: The fine-tuned shape models on this new session.** The three runs
of 2026-12-22 have not seen these photos. They name 104, 105 and 103 of the 135
bricks right (`773ry4ov`, `mh7qjhqt`, `dabeovu1`), the default 99.

"Right parts" in Result 2 compares the list of named parts with the list of the
real parts per photo, so two swapped names go unnoticed. Counted brick by brick,
`touching_v2.1` gives 99/135, not 102.

**Calibration:** the 1-parameter fit on `val` gives 0.7458 (+0.007), so
`data/reference/calibration.json` stays at 0.7392.

**Conclusion:** Adopted B as `touching_v2.1` (`models/bricks_yolo.pt`, hash
`8a3716`): far fewer shadows, slightly better outlines, same part accuracy on
the 54 test photos. The price is a few missed bricks under flash and in steep
views. Only one seed per variant, and all new photos show the same 9 bricks.

**Open:** flash-lit and tilted photos in training; a second seed.

## 2026-12-22 (3): YOLO input size for the larger v3 sheets

**Question:** YOLO shrinks the whole brick area to 768 px. On the A3 sheet
(300 mm instead of 155 mm long) bricks are then only half as big as in
training. Does it still find them?

**Setup:** no photos on v3 sheets exist yet, so this is a simulation: the
warped brick areas of the 14 hand-corrected v2 `val` photos (40 bricks) pasted
into the middle of an empty area of the v3 size. `touching_v1`, no training.

**Result:** every brick is found in every setting, without false positives.

| Brick area | Input size | IoU ≥ 0.9 | Mean IoU |
|---|---:|---:|---:|
| v2 (as before) | 768 | 0.850 | 0.928 |
| v3 A4 | 768 | 0.825 | 0.927 |
| v3 A4 | 992 | 0.825 | 0.928 |
| v3 A3 | 768 | 0.700 | 0.908 |
| v3 A3 | 1504 | 0.850 | 0.930 |

**Conclusion:** the input size now grows with the brick area (`_imgsz_for` in
`bricks.py`), so bricks keep their training size: 768 on v2 (the answers for
all 258 photos are unchanged), 992 on v3 A4, 1504 on v3 A3. 40 bricks are few,
but the outline matters, because the size prior measures it.

**Open:** real photos on the v3 sheets. The camera is further away for A3, so
bricks look slightly smaller in mm: check `part_sizes.csv` on them.

## 2026-12-22 (2): Shadow-robust YOLO-seg (`touching_v2`)

**Question:** Under harsh directional desk lighting without flash, `touching_v1`
included attached cast shadows in brick masks. That inflated measured widths in
`SizePrior`, degraded CNN crops, and occasionally produced shadow false
positives (e.g. 10 masks for 9 bricks on `pair13`). Can adding a small set of
hand-corrected hard-shadow desk sheets plus synthetic hard directional shadows
fix shadow fringes without hurting isolated studio sheets or touching clusters?

**Setup:**

- **New real train photos (`data/splits/sheets.csv`, `data/labels/sheets/`):**
  12 mixed hard-shadow desk photos (`MIXED_desk_shadow_01..12`, 76 bricks
  total), corrected by hand in CVAT and pinned strictly as `train` (never
  `val` or `test`). That brings `sheets.csv` from 246 to 258 rows.
- **Synthetic touching + hard-shadow data (train-only, zero val/test
  leakage):** 550 synthetic sheets (3,629 pasted bricks: 263 hard directional
  shadow sheets + 287 soft shadow sheets) built from 593 brick cutouts across
  all 174 `train` sheets (`162` original + `12` hard-shadow). Clean Telea
  inpainted backgrounds came only from the 162 non-`desk_shadow` sheets to
  avoid large blurred ghost patches from dense shadows.
- **YOLO training (`touching_v2`):** `yolo26n-seg.yaml` from scratch
  (`pretrained=False`, 80 epochs, `imgsz=768`, `batch=16`, `cos_lr=True`,
  `flipud=0.5`, `fliplr=0.5`, `hsv_v=0.45`, `close_mosaic=15`, `seed=0`) on
  946 train images (`2 × 162` original + `6 × 12` hard-shadow + `550`
  synthetic). Model selection on the 14 real hand-corrected `cvat_A` `val`
  photos (best epoch 65: Box mAP50-95 `0.903`, Mask mAP50-95 `0.865`, P `0.999`,
  R `1.000`). Adopted as `models/bricks_yolo.pt` (hash `1eb781`).
- **Size prior refit:** rebuilt `data/reference/part_sizes.csv` (154 multipose
  rows, 79 parts) on `touching_v2` via `scripts/size_check.py --ldraw C:/ldraw`
  (`sd_long / sd_short` floor `0.050 / 0.071`).
- **Calibration check:** `scripts/calibrate.py --model models/shape.pt
  --shared-scale --check-test` (without `--save`) gave a 1-param fit of
  `0.7675` on `val` (`+0.0283` vs. existing `0.7392`, below our 0.03 update
  threshold), so `data/reference/calibration.json` stays at `0.7392`.

**Result 1: Real hand-corrected `cvat_A` test set (29 photos, 88 bricks):**

| Model | Val Mask mAP50-95 (14 photos) | Test Box mAP50-95 | Test Mask mAP50-95 | Mean / Med IoU | R@50 / R@75 / R@90 | Dark mean (`L<60`, n=71) | FP |
|---|---:|---:|---:|---:|---:|---:|---:|
| `touching_v1` | 0.869 | 0.887 | **0.842** | **0.923 / 0.933** | 88 / 88 / 68 | **0.922** | 0 |
| **`touching_v2`** | 0.865 | **0.891** | 0.838 | 0.916 / 0.925 | 88 / 87 / 63 | 0.914 | **0** |

**Result 2: Unseen live desk tests (all evaluated with calibrated 79-part `models/shape.pt`, `805swy98`):**

| Test set | `touching_v1` | **`touching_v2`** | Notes |
|---|---:|---:|---|
| `pair14` (hard side-shadow, no flash, 9 bricks) | 3/9 | **6/9** | Shadow fringes cleanly trimmed (`#1: 13.8×12.2→14.0×9.1`, `#2: 9.6×9.4→8.9×7.7`, `#3: 20.4×10.7→17.4×10.5`, `#4: 22.3×19.2→19.5×19.0`, `#7: 33.8×16.2→33.7×13.4`) |
| `pair13` (flash, 9 bricks) | 4/9 (10 masks, 1 FP) | **8/9 (9/9 masks, 0 FP)** | Shadow false positive gone |
| 4-brick touching cluster | 3/4 | **4/4** | Half-buried `3023` now recognised |
| `quad10` (4-view pile, 9 bricks) | 7/9 | **8/9** | Better mask separation |
| **Total** | **17/31 (55 %)** | **26/31 (84 %)** | **+29 pp** |

**Result 3: Whole pipeline on 54 held-out shadow-free test sheets (171 bricks, `805swy98`, refitted `part_sizes.csv`):**

| Model | `top1` | `top3` | `top1_k` | `photo_top1` | `macro_f1` |
|---|---:|---:|---:|---:|---:|
| `touching_v1` | 0.731 | 0.942 | – | 0.833 | – |
| **`touching_v2`** | **0.749** | **0.947** | **0.789** | **0.852** | **0.523** |

By session on `touching_v2`: `IMG_3415-3577` 0.75 (127 crops), `IMG_8817-8922`
0.75 (44 crops). On `val` (27 photos, 87 bricks, from `calibrate.py`):
`top1` **0.747** (vs. 0.713 on `touching_v1`), `top3` 0.966, `photo_top1`
**0.926** (vs. 0.889), uncalibrated NLL 0.805 / ECE 0.137, 1-param LOO-CV
(`0.768`) NLL 0.786 / ECE 0.085. On `test` (check only): uncalibrated NLL
1.014 / ECE 0.090, 1-param (`0.77`) NLL 0.944 / ECE 0.063.

**Conclusion:** Adopted `touching_v2` as `models/bricks_yolo.pt`. The small
trade-off on bright studio `cvat_A` test masks (−0.4 pp Mask mAP50-95, +0.4 pp
Box mAP50-95, −0.007 mean IoU) buys +29 pp on unseen real desk pairs under
harsh shadows, 0 shadow false positives, and even +1.8 pp top-1 / +1.9 pp
`photo_top1` on the 54 shadow-free test sheets after refitting `part_sizes.csv`.

**Open:** Remaining misses on `pair14` are top-down geometric ambiguities
(`3023` plate vs `3004` brick, `6215` slope) that need side height / `solvePnP`
or a better angled view. A formal hard-shadow test set on the A3 capture sheet
is still open.

## 2026-12-22: Fine-tuning on our own sheet photos

**Question:** The default model reaches 94.9 % on `internet/val` but only
about 73 % per brick on our own photos, and it has seen own photos of `4073`
only. How much does a short fine-tuning on our own train photos bring?

**Setup:** [`configs/shape_finetune_own.yaml`](../configs/shape_finetune_own.yaml)
with the new settings `init_from` (start from `805swy98`) and `own_repeat`.
Training images: 505 own bricks of 19 parts (158 train photos, 27x) and 13,646
internet photos (1x), so about half of every batch is ours. 3 epochs, peak
learning rate 3e-4, best epoch by macro-F1 on own `val`. Seeds 0–2:
`773ry4ov`, `mh7qjhqt`, `dabeovu1` (W&B offline). YOLO, `part_sizes.csv` and
the calibration are unchanged.

**Result 1: own `val` (27 photos, 87 bricks), whole pipeline.** The test split
was not used.

| Model | CNN only `top1` | With `SizePrior` `top1` / `top3` / `photo_top1` / `mF1` | `internet/val` top-1 |
|---|---:|---:|---:|
| `805swy98` (default) | 0.598 | 0.713 / 0.989 / 0.889 / 0.644 | 0.949 |
| `773ry4ov` (seed 0) | 0.874 | 0.862 / 1.000 / 0.963 / 0.874 | 0.942 |
| `mh7qjhqt` (seed 1) | 0.862 | 0.897 / 1.000 / 0.963 / 0.907 | 0.944 |
| `dabeovu1` (seed 2) | 0.885 | 0.874 / 1.000 / 1.000 / 0.879 | 0.941 |

- By session: `IMG_3415-3577` 0.65 → 0.88, `IMG_8817-8922` 0.88 → 0.88.
- Bricks gain most (`3001` and `3003` 0.33 → 0.83). Some plates lose
  (`3710` 1.00 → 0.86, `3623` 1.00 → 0.67), but with 2–7 crops each.
- Per photo, the difference is not significant (seed 0, McNemar 3/1,
  p = 0.625).

**Result 2: check across sessions** (trial version of the same idea: 600
steps, half own bricks, rare parts drawn more often, BatchNorm frozen;
trained on train + val of one session, evaluated on train + val of the other,
top-1 with `SizePrior`, range over 3 seeds):

| Trained on → evaluated on | All parts | Only parts with own photos in training |
|---|---|---|
| `IMG_3415-3577` → `IMG_8817-8922` | 0.799 → 0.736–0.761 (159 crops) | 0.800 → 0.800–0.833 (30 crops) |
| `IMG_8817-8922` → `IMG_3415-3577` | 0.598 → 0.596–0.607 (433 crops) | 0.586 → 0.929–0.957 (70 crops) |

**Conclusion:** Own photos help the parts that are on them, but parts without
own photos can get worse on the sheet: 60 of our 79 parts have none. The `val`
numbers are too optimistic, because train and `val` come from the same
sessions and probably show some of the same bricks. `805swy98` stays the
default. The fine-tuned models are a separate variant: they no longer answer
how far we get without own photos.

**Open:** a new session with other bricks and more of the 60 parts; fit the
calibration again (`scripts/calibrate.py --model`) if one of them is adopted.

## 2026-12-21: Stage 2 class expansion (41 → 79 parts) and `width=48` backbone

**Question:** The full TU Gdańsk dataset (`05 - dataset.zip`) contains 448 LEGO
parts (52,597 real photos + 567,481 renders), of which 41 are in Stage 1.
Which additional parts can we add cleanly without dragging down accuracy on our
core bricks, does doubling the class count (41 → 79) benefit from a wider
`SmallCNN` (`width=48` vs. `width=32`), and how much accuracy does it cost on
our 54 own test sheet photos and live multi-view desk piles?

**Setup:**

- **Part selection (38 new parts, 41 → 79 classes):** audited all 407 remaining
  parts in `05 - dataset.zip` against local LDraw `.dat` files and capture
  counts. Filtered out 143 sparse parts (`< 20` unique captures, including
  `3007`, `3008`, `3032`, `3034`, `3070b`, `98138`, Technic pins/axles),
  top-down-identical SNOT/Technic bricks (`3700`, `32000`, `32064a`, `3701`,
  `6541`, `2877`, `30136`, `30414`, `87087`, `4070`), inverted slopes
  (`3660`, `3665`), and oversized/niche parts. Added **38 well-populated parts**
  (≥ 30 captures, ≥ 108 photos, 9,118 photos + 54,789 renders total):
  - *Package A — classic system plates, jumpers, tiles, round/cones, slopes,
    arches (20):* `3460` plate 1×8, `2639` plate corner 4×4, `26601` plate 2×2
    without corner, `15573` jumper plate 1×2, `87580` jumper plate 2×2, `18674`
    round jumper 2×2, `60474` round plate 4×4, `63864` tile 1×3, `4162` tile
    1×8, `2412b` grille tile 1×2, `15535` round tile 2×2 with hole, `85080`
    corner round brick 2×2, `64288` cone 1×1, `3942c` cone 2×2×2, `30367c` dome
    cylinder 2×2, `43898` dish 3×3, `93273` curved slope 4×1 double, `11153`
    curved slope 4×1, `15254` arch 1×6×2, `3659` arch 1×4.
  - *Package B — clips, brackets, panels, window (9):* `61252` plate 1×1
    horizontal clip, `4081b` plate 1×1 clip light, `44728` bracket 1×2–2×2,
    `60475b` brick 1×1 vertical clip, `4865b` panel 1×2×1, `15207` panel 1×4×1,
    `87552` panel 1×2×2, `87544` panel 1×2×3, `60592` window 1×2×2.
  - *Package C — basic Technic beams and gears (9):* `60483` beam 2, `32523`
    beam 3, `32316` beam 5, `32524` beam 7, `32140` bent beam 2×4, `32526` bent
    beam 3×5, `60484` T-beam 3×3, `10928` gear 8t, `32198` gear 20t bevel.
- **Splits (`data/splits/internet.csv`, `internet_renders.csv`):** extended via
  `split_by_hash` (`0` pre-existing groups changed): `internet_photos`
  (`ebbf8097`) 13,646 train / 2,934 val / 3,152 test (6,043 capture groups);
  `internet_renders` (`1898f86f`) 122,232 train / 15,211 val / 15,372 test
  (133,942 pose groups). All 9 caches rebuilt on current `models/bricks_yolo.pt`
  (`touching_v1`, `2403de`) with `MASK_VERSION = 2` (236,232 training
  images/epoch at `real_repeat=8`).
- **Size prior (`data/reference/part_sizes.csv`):** rebuilt via
  `scripts/size_check.py --ldraw C:/ldraw` (154 multi-pose rows for all 79
  parts: 19 measured + 60 LDraw-calibrated `n = 0`).
- **Training (from scratch, seed 0, 30 epochs, OneCycle AdamW):**
  - Sanity check (`zzpd19l1`): 1-batch overfit loss `0.0159` (`width=32`).
  - `sy1qfo9s` ([`configs/shape_stage2.yaml`](../configs/shape_stage2.yaml),
    `width=32`, 1.19M params): exact Stage 1 capacity match.
  - `805swy98` ([`configs/shape_stage2_w48.yaml`](../configs/shape_stage2_w48.yaml),
    `width=48`, 2.66M params): wider backbone for 79 classes.

**Result 1: `internet/val` (all 79 parts, 2,934 imgs / 905 captures, `touching_v1` `m2` masks) and render test sets:**

| Run | Config | Params | `all 79` Top-1 | Top-3 | Capture Top-1 | Macro-F1 | `internet_renders/test` (15,372) | `own_renders/test` (600) | Stage-1 (41) | Pkg A (20) | Pkg B (9) | Pkg C (9) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `sy1qfo9s` | `shape_stage2` (`w=32`) | 1.19M | 94.1 % | **98.5 %** | 98.1 % | 0.937 | 87.6 % | 98.7 % | 93.2 % | 95.8 % | 93.8 % | 96.1 % |
| **`805swy98`** *(default)* | `shape_stage2_w48` (`w=48`) | 2.66M | **94.9 %** | 98.3 % | **98.5 %** | **0.943** | **89.9 %** | **99.0 %** | **94.0 %** | **96.8 %** | **94.5 %** | **96.5 %** |

- On the **41 shared Stage 1 parts** (`1,565` imgs / `409` captures, same
  `touching_v1` masks), `805swy98` reaches **94.0 %** top-1 (**95.0 %**
  `top1_k`, **98.3 %** capture top-1) vs. `cpdo6z5r` **90.8 %** / **98.3 %**
  capture (McNemar on 41-part captures: `2/2`, `p = 1.000`; also above
  `cpdo6z5r`'s original 93.7 % on `clean162_base` masks).
- All three new packages score higher (94.5–96.8 %) than the 41 Stage 1 parts
  (94.0 %). `width=48` outperforms `width=32` by +0.8 pp on `internet/val`
  (+0.6 pp macro-F1, capture McNemar `5/8` `p = 0.581`) and +2.3 pp on
  `internet_renders/test` (89.9 % vs. 87.6 %).

**Result 2: Own 54 test sheet photos (171 crops, 19 original parts, `touching_v1` YOLO):**

| Model | Classes | Width | Raw CNN `top1` / `top1_k` / `photo` | With `SizePrior` `top1` / `top3` / `top1_k` / `photo` | New-class FP (`A / B / C / st1`) |
|---|---:|---:|---|---|---|
| `cpdo6z5r` *(Stage 1 default, seed 0)* | 41 | 32 | `0.637 / 0.655 / 0.704` | **`0.789 / 0.959 / 0.813 / 0.833`** | 10 (`0 / 0 / 0 / 10`) |
| Stage 1 *(3-seed mean, `cpdo/vjre/empg`)* | 41 | 32 | `0.616 / 0.639 / 0.698` | `0.764 / 0.957 / 0.784 / 0.846` | 7.7 (`0 / 0 / 0 / 7.7`) |
| `sy1qfo9s` *(Stage 2, seed 0)* | 79 | 32 | `0.579 / 0.678 / 0.704` | `0.708 / 0.947 / 0.772 / 0.852` | 15 (`A=2, B=1, C=1, st1=11`) |
| **`805swy98`** *(Stage 2 default, seed 0)* | 79 | 48 | `0.608 / 0.673 / 0.741` | **`0.731 / 0.942 / 0.778 / 0.833`** | 13 (`A=1, B=4, C=1, st1=7`) |

- `photo_top1` is unchanged (`805swy98` 0.833 vs. `cpdo6z5r` 0.833, McNemar
  `2/2` `p = 1.000`; `sy1qfo9s` 0.852, McNemar `1/2` `p = 1.000`).
- Without `SizePrior`, both Stage 2 models beat all three Stage 1 seeds on
  `top1_k` (0.673–0.678 vs. 0.626–0.655, +3–4 pp), reflecting native
  `touching_v1` training masks and richer shape features.
- With `SizePrior`, only **6 of 171 crops (3.5 %)** in `805swy98` fall into any
  of the 38 new Stage 2 classes: Package A `1` (`3010 → 3659` arch 1×4),
  Package B `4` (`44728` bracket 2×, `87544` panel 1×, `60592` window 1×),
  Package C `1` (`3005 → 10928` gear 8t). **32 of 38 new parts cause 0/171 FP.**
  20 of 46 remaining errors (43 %) are still single-view brick-vs-plate pairs
  (`3003 → 3022`, `3004 → 3023`, `3009 → 3666`).
- **Live 4-view 9-brick desk pile (`quad10`):** `805swy98` matches `cpdo6z5r`
  at **7/9** right (recovers the half-buried `3023`, misses `3010 → 3659` and
  `3002 → 6215`); `sy1qfo9s` gets 6/9.
- **3-seed ensemble check on Stage 1 (deciding against extra seeds for now):**
  averaging logits of the three Stage 1 seeds (`cpdo6z5r`, `vjrecgoe`,
  `empgx48p`) on the 54 test photos lifts raw CNN top-1 from 0.616 mean to
  0.655 (+3.9 pp), but with `SizePrior` only gives 0.784 (`photo_top1` 0.833)
  vs. 0.789 for `cpdo6z5r` alone — `SizePrior` already filters most random
  single-seed CNN outliers while systematic brick-vs-plate errors remain.
- **Post-fusion confidence calibration (`scripts/calibrate.py`,
  `data/reference/calibration.json`):** the raw CNN is nearly calibrated on the
  27 `val` photos (mean conf 0.605 at 0.598 top-1), whereas adding
  `z_cnn + log_p_size` double-counts shared shape cues and pushes mean
  confidence to 0.824 at 0.713 top-1 (ECE 0.159). Fitting scale parameters by
  NLL with leave-one-photo-out CV on `val` (27 folds) shows that a **1-parameter
  shared temperature** (`cnn_scale = prior_scale = 0.7392`, fold range
  `[0.709, 0.780]`, $T \approx 1.35$) beats a 2-parameter `(a, b)` fit out of
  fold (val LOO-CV NLL **0.818** vs. 0.838, ECE **0.086** vs. 0.088, top-1
  **0.713** vs. 0.690). On the held-out 54 test photos (171 bricks), the
  val-fitted 1-parameter scale keeps top-1/top-3/`photo_top1` unchanged
  (0.731 / 0.942 / 0.833), lowers NLL **0.991 → 0.930** (vs. 0.957 for
  2-parameter), cuts ECE by 44 % (**0.107 → 0.060**), and brings mean
  confidence from 0.802 to **0.714** (close to the true 0.731 accuracy).

**Conclusion:**

- Expanding from 41 to 79 parts with `width=48` (`805swy98`, 2.66M params)
  reaches **94.9 % top-1 / 98.5 % capture top-1** on `internet/val` across all
  79 parts (94.5–96.8 % on the new groups) with zero `photo_top1` loss on our
  54 test photos (0.833, McNemar `p = 1.0`) and 7/9 on the live 4-view pile,
  at a −3.3 pp cost in unrestricted single-view per-crop top-1 against the
  Stage 1 mean (only 6/171 FP into the 38 new classes).
- Adopted **`805swy98`** as the new default `models/shape.pt` alongside the
  79-part splits and 154-row `data/reference/part_sizes.csv`.

## 2026-12-20 (3): Synthetic touching-brick YOLO (`touching_v1`) and ArUco fallback

**Question:** Live 2-view tests on David's desk showed two failure modes in
segmentation: (1) on a 4-brick cluster where bricks touch or slightly overlap,
`clean162_base` merged all four bricks into one blob (0/4 right) because all
162 real training sheets only show separated bricks; (2) on angled `--side`
photos where the far markers are slightly out of focus, OpenCV's default ArUco
detector found only 2 markers and aborted. Can synthetic touching-brick
copy-paste sheets teach YOLO-seg (from scratch) to separate touching clusters
without losing accuracy on isolated bricks, and does an unsharp + CLAHE
fallback recover the blurry `--side` markers?

**Setup:**

- **Synthetic touching-brick data (train-only, zero val/test leakage):**
  extracted the 517 hand-corrected brick cutouts from the 162 `train` sheets,
  removed bricks from those sheets with Telea inpainting to get real empty
  sheet backgrounds, and generated 500 synthetic sheets (3,527 bricks, mean
  7.1/sheet) with touching clusters, mild overlap (keeping ≥ 55 % of each
  underneath brick connected), 30 % same-colour touching bias, 1 px feathered
  edges, and soft cast shadows excluded from the labels.
- **YOLO training (`touching_v1`):** `yolo26n-seg` from scratch
  (`pretrained=False`, 80 epochs, `imgsz=768`, `batch=16`, `cos_lr=True`,
  `flipud=0.5`, `fliplr=0.5`, `hsv_v=0.4`, `close_mosaic=15`, `seed=0`) on
  824 train images (`2 × 162` real + `500` synthetic), model selection
  strictly on the 14 real hand-corrected `val` photos. Adopted as
  `models/bricks_yolo.pt` (hash `2403de`).
- **Size prior refit:** rebuilt `data/reference/part_sizes.csv` (82 multipose
  rows) on `touching_v1` via `scripts/size_check.py --ldraw C:/ldraw`
  (`sd_long / sd_short = 0.050 / 0.073`).
- **ArUco fallback (`src/legorec/segment/sheet.py`, `tests/test_segment.py`):**
  `_detect_markers()` runs the default detector first; only when `< 3` markers
  are found does it retry on an unsharp-masked + CLAHE greyscale image with
  relaxed `DetectorParameters` (keeping whichever finds more markers).

**Result 1: Real hand-corrected sheets (no synthetic images in val/test):**

| Model | Val Mask mAP50-95 (14 photos) | `cvat_A` Test Box mAP50-95 (29 photos, 88 bricks) | `cvat_A` Test Mask mAP50-95 | Mean / Med IoU | Recall@0.90 | FP |
|---|---:|---:|---:|---:|---:|---:|
| `clean162_base` | 0.850 | 0.846 | 0.837 | 0.915 / 0.925 | 65/88 (73 %) | 0 |
| **`touching_v1`** | **0.869** | **0.887** | **0.842** | **0.923 / 0.933** | **68/88 (77 %)** | **0** |

**Result 2: Whole pipeline on 54 held-out test sheets (171 bricks, refitted `part_sizes.csv`, existing `m2` CNNs without retraining):**

| Run | Seed | `clean162_base` `top1` / `top3` / `photo` / `mF1` | **`touching_v1` `top1` / `top3` / `photo` / `mF1`** |
|---|---:|---:|---:|
| **`cpdo6z5r`** *(default)* | 0 | 0.789 / 0.959 / 0.852 / 0.594 | **0.789 / 0.959 / 0.833 / 0.562** |
| `vjrecgoe` | 1 | 0.778 / 0.953 / 0.833 / 0.664 | **0.760 / 0.959 / 0.852 / 0.629** |
| `empgx48p` | 2 | 0.754 / 0.953 / 0.870 / 0.577 | **0.743 / 0.953 / 0.852 / 0.575** |
| *3-seed mean* | *0–2* | *0.774 / 0.955 / 0.852 / 0.612* | ***0.764 / 0.957 / 0.846 / 0.589*** |

**Result 3: Live 2-view desk pairs (`cpdo6z5r`, 4 bricks each, native ArUco fallback):**

| Desk pair | `clean162_base` (2-view) | `touching_v1` (2-view) | Notes |
|---|---|---|---|
| 1. Dark desk | 4 masks, 3/4 right | 4 masks, 3/4 right | `touching_v1` fixes `3062b` (100 %), misses `3023` (`11.5 mm` shadow edge → `3004`) |
| 2. Bright 3-marker | 4 masks, 4/4 right | 4 masks, 3/4 right | `3023` mask catches ~3 px more dark shadow (`10.9` vs `10.5 mm` → `3004` 51 %) |
| 3. Upside-down `6215` (blurry `--side`) | 4 masks, 4/4 right | 4 masks, 3/4 right | Previously crashed on `< 3` markers; new ArUco fallback recovers `[0, 1, 2]` |
| 4. 4-brick touching cluster | **1 merged blob, 0/4** | **4/4 masks, 2/4 right** | `3062b` (96 %) and `4073` (87 %) right; `6215` (`26.3×20.7 mm`) flips `6215`→`3002` (54 %) after refit; half-buried `3023` cleanly segmented (`4.7 mm` visible → `3069b`) |

**Result 4: `internet/val` sanity check (`cpdo6z5r` trained on `clean162_base` masks, no CNN retraining):**

- Capture top-1 rises slightly (**97.8 % → 98.3 %**), while per-image top-1
  drops **93.7 % → 90.8 %** (`mF1` 0.929 → 0.900; `brick_mask` fallbacks
  351 → 302).
- Checking the 70 regressions vs. `clean162_base`: because `touching_v1` saw
  partially occluded bricks in training, it occasionally outputs a tighter
  partial mask (52–73 % area) on steep-angled white-background photos (mainly
  L-brick `2357` and curved slope `11477`) instead of falling back to
  `brick_mask`. This does not affect sheet inference (`single.py` is only used
  for single-brick internet/render crops).

**Conclusion:**

- Synthetic copy-paste from train-only cutouts improves isolated brick
  segmentation on unseen real test sheets (+4.1 pp Box mAP50-95, +0.5 pp Mask
  mAP50-95, +0.8 pp median IoU, 0 FP) while enabling touching-cluster
  separation (1/4 merged blob → 4/4 masks) without hurting `cpdo6z5r` on our
  54 test photos (0.789 top-1 / 0.959 top-3 unchanged).
- The relaxed ArUco fallback fixes blurry angled `--side` photos with zero
  overhead when ≥ 3 markers are already detected.
- **Open:** collect a small real touching-brick / pile test set for formal
  mAP numbers on piles; if we retrain the shape CNN on `touching_v1` later,
  tighten the `_is_background_mask` coverage check in `single.py` (or keep
  retraining with `touching_v1` masks) so partial masks on angled white-bg
  internet photos fall back cleanly.

## 2026-12-20 (2): Multi-pose LDraw-calibrated `SizePrior`

**Question:** Looking at `data/reference/part_sizes.csv` after switching to
shadow-free `clean162_base` masks showed that bricks and edge-standing plates
each have two clusters: flat `(L, W)` and side-lying `(L, H)` (e.g. `3003` at
`18.0 × 17.4 mm` and `17.8 × 13.7 mm`; `3004` at `17.9 × 9.6 mm` and
`17.7 × 12.8 mm`; `3062b` at `9.4 × 9.0 mm` and `12.5 × 9.1 mm`). Fitting one
Gaussian per part stretched `sd` up to `0.168–0.223` (penalising bricks by
`−0.6` to `−1.2` log-likelihood through `−log(sd)` at the same measurement),
put medians between the two modes (`3009` `12.8 mm`, `3062b` `11.0 mm`), and
missed side/edge poses (causing `3003 → 3004`, `3002 → 3622`, and edge-on
plates leaking into tiles). How much do we recover by modelling flat and
side-lying poses as a two-mode mixture without retraining the CNN?

**Setup:**

- **Code (`src/legorec/shape/size_prior.py`, `scripts/size_check.py`):**
  - Added `physical_poses(L, W, H)` for the flat `(L, W)` pose and, when
    different by `> 1.5 mm`, the side-lying `(max(L, H), min(L, H))` pose.
  - Added `SizePrior.fit_multipose(dimensions_mm_per_part, nominal_mm)`: fits a
    shared linear law (`measured = 1.0223 * nominal + 0.1427 * thickness` on
    `train`, dropping touching-brick outliers with log-distance `> 0.25`,
    leaving 490/505 inliers with calibrated RMSE `sd_long = 0.046 → 0.050`,
    `sd_short = 0.071` instead of `0.138`), assigns train crops to their
    nearest pose, and pulls small clusters toward the LDraw estimate
    (`PRIOR_STRENGTH = 5.0`). All 41 parts (19 measured + 22 unmeasured
    `n = 0`) get both poses.
  - `SizePrior.save()` / `load()` keep the existing 8-column CSV schema with
    one row per pose (`82` rows in `data/reference/part_sizes.csv`), and
    `log_likelihood()` takes a uniform `logsumexp` over a part's poses (same as
    a single 2D normal when `K = 1`).
  - All design choices were picked on `sheets.csv` `train` (fit) and `val`
    (27 photos, 87 crops), never on `test`.

**Result 1: Held-out `val` (27 photos, 87 crops, 3-seed `m2` mean):**

| `SizePrior` variant | Top-1 | `photo_top1` | macro-F1 |
|---|---:|---:|---:|
| None (raw CNN) | 0.625 | 0.753 | 0.549 |
| Old unimodal `part_sizes.csv` | 0.690 | 0.827 | 0.588 |
| Pure LDraw multipose (`logsumexp`, calibrated RMSE) | 0.743 | 0.840 | 0.686 |
| **Shrunk multipose (`PRIOR_STRENGTH = 5`, adopted)** | **0.755** | **0.864** | **0.713** |

**Result 2: Held-out `test` (54 photos, 171 bricks, `clean162_base`, no CNN retraining):**

| Run | Seed | Unimodal `top1` / `photo` / `mF1` | **Multipose `top1` / `top3` / `photo` / `mF1`** | Delta `top1` / `photo` / `mF1` |
|---|---:|---:|---:|---:|
| **`cpdo6z5r`** *(default)* | 0 | 0.737 / 0.778 / 0.520 | **0.789 / 0.959 / 0.852 / 0.594** | **+5.2 / +7.4 / +7.4 pp** |
| `vjrecgoe` | 1 | 0.673 / 0.741 / 0.459 | **0.778 / 0.953 / 0.833 / 0.664** | **+10.5 / +9.2 / +20.5 pp** |
| `empgx48p` | 2 | 0.690 / 0.778 / 0.469 | **0.754 / 0.953 / 0.870 / 0.577** | **+6.4 / +9.2 / +10.8 pp** |
| *`m2` 3-seed mean* | *0–2* | *0.700 / 0.766 / 0.483* | ***0.774 / 0.955 / 0.852 / 0.612*** | ***+7.4 / +8.6 / +12.9 pp*** |
| *Old-mask 3-seed mean* | *0–2* | *0.651 / 0.741 / 0.458* | *0.743 / 0.959 / 0.858 / 0.578* | *+9.2 / +11.7 / +12.0 pp* |

- Across the 513 crops of the 3 `m2` seeds, total errors drop from 154 to 116
  (−25 %). False positives into the 22 new Stage 1 classes are cut in half
  (44 → 21, −52 %). Per-part gains match the bimodal parts: `3002`
  0.64 → 0.82, `3003` 0.41 → 0.53, `3004` 0.55 → 0.63, `3009` 0.00 → 0.22,
  `3623` 0.67 → 0.97, `3666` 0.67 → 1.00, `3710` 0.63 → 1.00, `6215`
  0.68 → 0.96.
- Remaining errors (116 of 513 crops): 61/116 (53 %) are upright
  same-footprint brick vs. plate (`55` brick→plate, `6` plate→brick). Outside
  those pairs, the 3-seed `m2` mean is 458/513 (89.3 %).
- Desk 2-view pairs (`cpdo6z5r`): bright 3-marker pair stays at 4/4 (`4073`
  100 %, `6215` 89 %, `3023` 48 %, `3062b` 93 %, up from 86 %); dark pair stays
  at 3/4.

**Conclusion:**

- Splitting flat and side-lying poses adds +7.4 pp top-1, +8.6 pp `photo_top1`,
  and +12.9 pp macro-F1 on unseen shadow-free test photos without retraining
  the CNN, and lifts single-view top-3 to 95.5–95.9 %.
- More than half of the remaining single-view errors (53 %) are upright brick
  vs. plate pairs, so measuring 3D height from `--side` (`solvePnP`) is the
  main next step.

## 2026-12-20: Background-mask guard in `single.py` and clean 3-seed Stage 1 retrain

**Question:** In the 2026-12-19 (2) entry, retraining Stage 1 on unguarded
`clean162_base` single-brick masks (`eg5qmg6p`) dropped `internet/val` from
93.7 % to 91.1 % because the shadow-free sheet YOLO occasionally mistook black
bricks on white `internet_photos` backgrounds for cast shadows and masked only
an adjacent white border strip. If we add a lightweight foreground-vs-border
guard in `legorec.segment.single` that falls back to `brick_mask` whenever a
YOLO mask mostly covers border-coloured background or misses obvious foreground
pixels, does retraining `configs/shape_stage1.yaml` (seeds 0–2) recover
`internet/val` while also closing the mask-mismatch gap on our own shadow-free
`clean162_base` sheet photos?

**Setup:**

- **Code (`src/legorec/segment/single.py`):** Bumped `MASK_VERSION = 2` (so
  caches get fresh `m2-..._yolo01872d.npz` filenames) and added
  `_is_background_mask(rgb, mask, thr=BRICK_MASK_THRESHOLD)`, rejecting any
  YOLO mask where `< 50 %` of masked pixels differ from border colour
  (`dist > thr`) or where the mask covers `< 50 %` of obvious foreground pixels.
  Verified on all 1,565 `internet_photos/val` images: catches **177/1,565
  (11.3 %)** broken background masks (total fallback 351/1,565 = 22.4 %;
  visual check confirmed 8/8 worst black- and white-brick failures are cleanly
  recovered by `brick_mask`). Unit test added in `tests/test_preprocess.py`.
- **Training:** Rebuilt all 9 `m2` caches with `clean162_base` (`yolo01872d`)
  and trained `configs/shape_stage1.yaml` (41 parts, 30 epochs, from scratch)
  for seeds 0, 1, 2: **`cpdo6z5r`**, **`vjrecgoe`**, **`empgx48p`**.
  Model selection follows the same rule as before: best seed on
  `internet/val` macro-F1 (no tuning on own test photos).

**Result 1: `internet/val` (41 parts, 1,565 photos / 409 captures, evaluated on current `m2` crops via `scripts/eval_internet.py`):**

| Run | Seed | Training masks | Top-1 | Top-3 | Capture | macro-F1 | Len err | Other |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `2oa5uies` | 0 | old `m1` (`fa4655`) | 90.9 % | 97.0 % | 96.6 % | 0.901 | 17 | 126 |
| `89lln462` | 1 | old `m1` (`fa4655`) | 90.2 % | 97.2 % | 97.1 % | 0.898 | 17 | 137 |
| `taz9jv2r` | 2 | old `m1` (`fa4655`) | 90.2 % | 96.5 % | 96.6 % | 0.893 | 15 | 139 |
| `eg5qmg6p` | 0 | unguarded `m1` (`01872d`) | 91.8 % | 97.0 % | 97.6 % | 0.917 | 16 | 112 |
| **`cpdo6z5r`** *(new default)* | 0 | **guarded `m2` (`01872d`)** | **93.7 %** | 98.3 % | 97.8 % | **0.929** (`0.9290`) | **12** | 87 |
| `vjrecgoe` | 1 | **guarded `m2` (`01872d`)** | **93.7 %** | **98.5 %** | **98.0 %** | **0.929** (`0.9289`) | 14 | **85** |
| `empgx48p` | 2 | **guarded `m2` (`01872d`)** | 93.3 % | 98.1 % | **98.0 %** | 0.924 (`0.9242`) | 16 | 89 |

- Guarded `m2` 3-seed mean: **93.6 %** top-1 (`[93.3, 93.7]`), **98.3 %** top-3,
  **97.9 %** capture top-1 (`[97.8, 98.0]`), **0.927** macro-F1 — fully
  restoring `internet/val` to the pre-`clean162` 41-part level (93.7 % / 98.0 %).
- Paired McNemar on images: every `m2` seed beats every old-mask seed
  (`p < 0.001`) and beats unguarded `eg5qmg6p` (`cpdo6z5r` `28/57 p = 0.002`,
  `vjrecgoe` `33/62 p = 0.004`, `empgx48p` `38/61 p = 0.027`).
- Render test sets: `internet_renders_test` 87.0–88.6 % top-1 (`top3` 97.9–98.1 %),
  `own_renders_test` 99.7–99.8 % top-1 (`0` length errors across all 3 seeds).

**Result 2: Own 54 test sheet photos (171 bricks, `clean162_base` + refitted `part_sizes.csv`):**

| Run | Seed | Training masks | Raw CNN top-1 / photo / mF1 | With `SizePrior` top-1 / top-3 / photo / mF1 |
|---|---:|---|---:|---:|
| `2oa5uies` | 0 | old `m1` (`fa4655`) | 0.579 / 0.704 / 0.380 | 0.643 / 0.918 / 0.778 / 0.450 |
| `89lln462` | 1 | old `m1` (`fa4655`) | 0.591 / 0.759 / 0.425 | 0.667 / 0.924 / 0.741 / 0.492 |
| `taz9jv2r` | 2 | old `m1` (`fa4655`) | 0.544 / 0.630 / 0.356 | 0.643 / 0.924 / 0.704 / 0.431 |
| *Old-mask 3-seed mean* | *0–2* | *old `m1`* | *0.571 / 0.698 / 0.387* | *0.651 / 0.922 / 0.741 / 0.458* |
| `eg5qmg6p` | 0 | unguarded `m1` (`01872d`) | 0.602 / 0.778 / 0.439 | 0.643 / 0.918 / 0.759 / 0.462 |
| **`cpdo6z5r`** *(new default)* | 0 | **guarded `m2` (`01872d`)** | **0.620** / **0.759** / **0.429** | **0.737** / **0.930** / **0.778** / **0.520** |
| `vjrecgoe` | 1 | **guarded `m2` (`01872d`)** | **0.620** / **0.759** / 0.414 | 0.673 / 0.912 / 0.741 / 0.459 |
| `empgx48p` | 2 | **guarded `m2` (`01872d`)** | 0.614 / 0.741 / 0.408 | 0.690 / 0.901 / **0.778** / 0.469 |
| ***Guarded `m2` 3-seed mean*** | ***0–2*** | ***guarded `m2`*** | ***0.618 / 0.753 / 0.417*** | ***0.700 / 0.914 / 0.766 / 0.483*** |

- **Zero overlap between old-mask and `m2` seeds:** every single `m2` seed beats
  every single old-mask seed both without `SizePrior` (**+4.7 pp** mean,
  `[0.614, 0.620]` vs. `[0.544, 0.591]`) and with `SizePrior` (**+4.9 pp** mean,
  `[0.673, 0.737]` vs. `[0.643, 0.667]`).
- Error breakdown on `cpdo6z5r` with `SizePrior` (45/171 errors, 73.7 % top-1):
  **23 of 45 errors (51 %)** are same-footprint brick vs. plate (`22`
  brick→plate, `1` plate→brick: `3003 → 3022`: 7, `3004 → 3023`: 7,
  `3005 → 3024`: 3, `3009 → 3666`: 3). Outside same-footprint brick vs. plate,
  `cpdo6z5r` gets 148/171 (86.5 %) right.

**Result 3: Live desk-lamp 2-view pairs under unseen lighting (4 bricks: `4073`, `6215`, `3023`, standing `3062b`):**

- **Bright 3-marker pair (2-view `--side`):** `cpdo6z5r` (`4073` 99 %, `6215`
  90 %, `3023` 47 %, `3062b` 86 %) and `empgx48p` (`4073` 100 %, `6215` 96 %,
  `3023` 36 %, `3062b` 83 %) both reach **4/4** (fixing `3004 → 3023` from
  top-only to 2-view; `89lln462`, `eg5qmg6p`, and `vjrecgoe` get 3/4).
- **Dark pair (`IMG_4108` + `IMG_4109`, 2-view `--side`):** all 3 `m2` seeds
  reach **3/4** (`4073`, `6215`, `3023` right; `empgx48p` again flips
  `3004 → 3023` with the side view; standing `3062b` remains `4073` because the
  2-view side crop still looks dark/compressed on that shot).

**Conclusion:**

- The `MASK_VERSION = 2` background-mask guard cleanly resolves the
  `clean162_base` failure on white-background `internet_photos` and closes the
  train/test mask-mismatch gap across all 3 seeds on both `internet/val`
  (**93.6 %** top-1, **97.9 %** capture) and our shadow-free sheet test set
  (**+4.7 pp** raw CNN, **+4.9 pp** with `SizePrior`, **4/4** on the live bright
  2-view desk pair).
- **`models/shape.pt` is updated to `cpdo6z5r`** (selected strictly by highest
  `internet/val` macro-F1 `0.9290` among the 3 `m2` seeds).
- Remaining single-view error on our old test photos is overwhelmingly
  same-footprint brick vs. plate (23/45 errors), confirming that reliable
  height discrimination requires the `--side` 2-view workflow.

## 2026-12-19 (2): All 162 hand-corrected YOLO train labels, 3-marker homography, and 2-view fusion

**Question:** Live desk-lamp photos (`IMG_4106`–`IMG_4109`) showed that our
previous `imgsz=768` YOLO model still painted harsh cast shadows into brick
masks (inflating a 1×2 plate `3023` to `19.2 × 13.2 mm` and a 1×1 round plate
`4073` to `15.3 × 9.4 mm`), breaking both `SizePrior` and angled-view CNN
crops under new lighting. How much does hand-correcting all 136 remaining
`train` photos (giving **162/162 shadow-free hand-corrected train labels**)
improve YOLO segmentation on unseen test data, how does it interact with the
existing shape CNN, and can a second angled photo (`--side`) recover brick
height?

**Setup:**

- **Labels (`data/labels/sheets/`):** Pre-cleaned all 136 uncorrected train
  drafts with a scale-invariant normalized-RGB shadow trimmer (boosting val
  median IoU `0.856 → 0.894`), then hand-refined all 136 photos in CVAT
  (460 bricks; 123/136 further tightened by median −12.9 % area; 1 stray nested
  stud polygon on `3004_IMG_3434` removed during audit). Combined with the 26
  previously corrected train photos, **162/162 train photos (100 %)** are now
  shadow-free hand ground truth.
- **YOLO-seg training (from scratch, `yolo26n-seg.yaml`, `pretrained=False`):**
  Trained two candidates on the 162 clean train photos and selected strictly on
  the **14 hand-corrected `val` photos** (40 bricks, excluding the 14
  uncorrected `cvat_B` draft val photos so early stopping never pulls back
  toward shadows):
  - `clean162_base`: `epochs=150`, `imgsz=768`, `batch=16`, `flipud=0.5`,
    `fliplr=0.5`, `cos_lr=True`, `close_mosaic=20`, `seed=0`.
  - `clean162_aug`: same + `copy_paste=0.3`, `hsv_v=0.6`, `hsv_h=0.02`,
    `erasing=0.2`.
- **Pipeline upgrades:**
  - `legorec.segment.sheet.sheet_homography()`: keeps exact 4-marker centre
    homography when all 4 markers are visible; falls back to the 12 corners
    (`3 × 4`, `MARKER_SIZE_MM = 30`) when exactly 3 markers are detected
    (verified accurate to ~0.15 mm on `IMG_4108`).
  - `legorec.segment.bricks.side_brick_crops()`,
    `ShapeClassifier.predict_multiview()`, `find_and_name(..., side_photo=...)`,
    and `scripts/find_bricks.py --side`: projects each top-down brick into the
    raw (unwarped) angled photo via `inv(H_side)`, fuses raw CNN logits 50/50,
    and applies `SizePrior` only to the top-down view.

**Result 1: Unseen `cvat_A` hand-corrected test (29 photos, 88 bricks) & val (14 photos, 40 bricks):**

| Model (all from scratch, `imgsz=768`) | Val Mask mAP50-95 (14) | Test Mask mAP50-95 (29) | Test Box mAP50-95 | Test Mean / Med IoU | Test R@0.75 | Test R@0.90 | Test FP |
|---|---:|---:|---:|---:|---:|---:|---:|
| `baseline` (old `bricks_yolo.pt`) | 0.695 | 0.634 | 0.694 | 0.825 / 0.830 | 68/88 (77 %) | 25/88 (28 %) | **0** |
| **`clean162_base`** *(adopted)* | 0.850 | **0.837 (+20.3 pp)** | 0.846 | **0.915 / 0.925** | 87/88 (99 %) | **64/88 (73 %)** | **0** |
| `clean162_aug` (`copy_paste=0.3`) | **0.860** | 0.830 | **0.859** | 0.913 / 0.921 | **88/88 (100 %)** | 62/88 (70 %) | 2 |

`clean162_base` achieves **+20.3 pp Mask mAP50-95**, **+9.5 pp Median IoU**,
and **73 % Recall@0.90** (up from 28 %) with **0 false positives** on both val
and test, and is adopted as the new `models/bricks_yolo.pt`.

**Result 2: Physical measurements & shadow-shortcut diagnosis on the 54 old test photos (171 bricks):**

Refitting `data/reference/part_sizes.csv` (`clean162_base` + LDraw calibration)
collapses measured train footprints to true physical LEGO dimensions (e.g.
`4073` `8.5×8.3 → 8.2×7.9 mm`, `3003` `20.0×18.2 → 17.9×17.1 mm` vs. `3022`
`17.7×17.2 mm`, `3004` `19.5×12.3 → 17.8×9.9 mm` vs. `3023` `17.1×8.9 mm`,
`3002` `30.1×19.4 → 26.6×16.3 mm` vs. `3021` `26.2×17.4 mm`).

Evaluating the *unretrained* shape CNNs on `clean162_base` crops:

| YOLO + refitted SizePrior | `ok1tq8ks` raw / +prior | `89lln462` raw / +prior | `stage1-41` 3-seed +prior (photo) | `old-19` 3-seed +prior (photo) |
|---|---:|---:|---:|---:|
| `baseline` (shadow-filled) | 0.678 / 0.854 | 0.649 / 0.877 | 0.821 (0.914) | 0.862 (0.907) |
| `clean162_base` (shadow-free, **old CNN**) | 0.614 / 0.731 | 0.591 / 0.667 | 0.651 (0.741) | 0.741 (0.753) |

Error diagnosis explains the entire drop cleanly:

1. **Train/test mask mismatch (−5.8 to −6.4 pp raw CNN):** Both CNNs were
   trained on crops cut by the old shadow-including YOLO; feeding tight
   shadow-free masks directly without retraining the CNN hurts raw accuracy.
2. **Removal of the shadow-width shortcut in `SizePrior`:** Under the old
   shadow-filled YOLO, tall bricks cast wider shadows than plates inside the
   same lighting session (`3004` `12.3 mm` vs. `3023` `9.3 mm`), so `SizePrior`
   inadvertently used shadow width as a height proxy. Removing shadows makes
   same-footprint bricks and plates physically identical from straight above,
   causing 25 one-directional `brick → plate` errors (`3003 → 3022`: 13,
   `3004 → 3023`: 7, `3009 → 3666`: 3, `3001 → 3020`: 1, `3002 → 3021`: 1).

**Result 3: Live desk-lamp 2-view pairs under new lighting (`89lln462` + `find_and_name`):**

Under unseen desk lighting (4 bricks: `4073`, `6215`, `3023`, standing `3062b`),
the old shadow-shortcut fails badly (`1/4` correct on the bright pair, `2/4` on
the dark pair), whereas the shadow-free models recover true mm sizes and jump
to **3/4** (`clean162_base`: `4073` `7.6×7.4 mm` 100 %, `6215` `26.5×18.9 mm`
90–99 %, `3023` `17.4×9.9 mm` 62 %, `3062b` `10.4×9.4 mm` 77 %) and **4/4**
(`clean162_aug` on the bright 3-marker pair).

**Result 4: Retraining the 41-part shape CNN on `clean162_base` crops (`eg5qmg6p`, seed 0 — negative result):**

To test whether retraining the CNN on `clean162_base` crops closes the gap on
the 54 old test photos, we rebuilt all 9 training caches with `clean162_base`
(`yolo01872d`) and trained `configs/shape_stage1.yaml` (seed 0, `eg5qmg6p`):

- On the 54 own test photos *without* `SizePrior`, `eg5qmg6p` improves over all
  3 old-mask Stage 1 seeds (`top1` **0.602** vs. 0.571 mean; `photo_top1`
  **0.778** vs. 0.698), confirming the mask-mismatch recovery.
- *With* `SizePrior`, `eg5qmg6p` stays at **0.643** (`photo_top1` 0.759 vs.
  `89lln462` 0.667 / 0.741). Exactly **26 of 61 errors (43 %) are purely
  one-directional `brick → plate`** (`26` brick→plate, `0` plate→brick;
  e.g. `3004 → 3023`: 10, `3003 → 3022`: 8): without shadows, same-footprint
  bricks and plates are physically indistinguishable from straight above.
- Surprisingly, `internet/val` dropped **93.7 % → 91.1 %** (`macro_f1`
  `0.934 → 0.913`) and `internet_renders/test` dropped **91.0 % → 88.6 %**,
  even though YOLO fallback rate on `internet_photos` fell from 24 % to 10.4 %.
  Visual inspection of the cached crops revealed why: because `clean162_base`
  was trained aggressively to reject dark shadows on coloured sheets, on unseen
  white-background `internet_photos` it occasionally misclassifies **black
  bricks themselves as cast shadows** and masks only the adjacent white border
  strip instead of falling back to `brick_mask`.
- We therefore stopped after seed 0, kept `models/shape.pt` on **`89lln462`**,
  and leave `clean162_base` strictly for sheet photos.

**Conclusion:**

- Hand-correcting all 162 train photos yields a dramatically better,
  shadow-free, lighting-robust YOLO-seg model (`0.837` test Mask mAP50-95,
  0 FP), which is now `models/bricks_yolo.pt` alongside the refitted
  `data/reference/part_sizes.csv`.
- Shadow-free top-down masks expose a physical limit of single top-down photos
  (same-footprint brick vs. plate = 26/26 one-directional errors once the
  fragile shadow-width shortcut is gone), which directly motivates the new
  `--side` 2-view mode and a dedicated multi-view validation set.
- Do not use `clean162_base` blindly as the single-brick masker for
  white-background `internet_photos` (it clips black bricks as shadows);
  `models/shape.pt` stays on `89lln462`.

## 2026-12-19: Stage 1 class expansion (19 → 41 parts) and LDraw size prior

**Question:** So far the classifier only knows the 19 parts from our own bag.
During the final evaluation, examiners may also test standard LEGO parts that
were not in our bag. If we expand the training set to **41 standard parts**
(Stage 1: our 19 original parts + 22 common basic bricks, plates, tiles and
slopes from the full TU Gdańsk dataset) using the exact same `SmallCNN`
architecture, (a) how well does the model classify all 41 parts on real
internet photos, (b) how much accuracy does it cost on our 54 own test sheet
photos, and (c) how do we extend `SizePrior` cleanly to unmeasured parts so
they are not penalised by the fallback distribution?

**Setup:**

- **22 new Stage 1 parts** extracted from the full TU Gdańsk dataset (`05 -
  dataset.zip`, 6,931 photos + 54,893 renders added; zero Technic/SNOT
  top-down look-alikes):
  - *Basic bricks & plates (9):* `3024` plate 1×1, `2357` brick corner 2×2,
    `2420` plate corner 2×2, `3941` round brick 2×2, `4032a` round plate 2×2,
    `2456` brick 2×6, `3795` plate 2×6, `3031` plate 4×4, `11212` plate 3×3.
  - *Tiles (6):* `3069b` tile 1×2, `3068b` tile 2×2 (dataset folder `3068`),
    `2431` tile 1×4, `87079` tile 2×4, `6636` tile 1×6, `14769` round tile 2×2.
  - *Slopes (7):* `54200` slope 30° 1×1, `85984` slope 30° 1×2, `3040b` slope
    45° 2×1, `3039` slope 45° 2×2, `3037` slope 45° 2×4, `11477` slope curved
    2×1, `15068` slope curved 2×2.
- **2 dataset aliases discovered for existing parts:**
  - `6141` (`Plate 1 x 1 Round`, 306 photos + 3,056 renders) is LDraw/LEGO's
    alias for `4073 round plate 1x1`, which previously had zero internet images
    and relied on 4 own sheet photos + own renders.
  - `3062` (1,104 renders) provides the missing internet renders for `3062b
    round brick 1x1` (its 134 photos were already present under `3062b`).
- **Splits (`data/splits/internet.csv`, `internet_renders.csv`):** extended via
  `load_or_create_split(..., extend=True)` (`split_by_hash`). Verified
  programmatically that **0 pre-existing groups** changed their split. New
  totals: 41 parts, `internet_photos` 7,316 train / 1,565 val / 1,733 test
  (`6fbba3ce`); `internet_renders` 78,313 train / 9,836 val / 9,877 test
  (`5c4b9daa`).
- **Training ([`configs/shape_stage1.yaml`](../configs/shape_stage1.yaml)):**
  exact same architecture and schedule as `shape_internet_own.yaml`
  (`SmallCNN`, `width=32`, 1.18M params, `size=96`, `epochs=30`, `real_repeat=8`,
  YOLO masks from `yolofa4655`, 141,673 training images/epoch), trained from
  scratch for **3 seeds (0, 1, 2)**: `2oa5uies`, `89lln462`, `taz9jv2r`
  (sanity check `qekvv3yq`: overfit loss `0.0130`).
- **LDraw size prior (`SizePrior.fill_from_nominal`, `scripts/size_check.py --ldraw`):**
  On the 19 empirically measured parts in `data/reference/part_sizes.csv`
  (`n > 0`), we fit a shared 2-parameter physical model mapping LDraw nominal
  bounding boxes `(long, short, height)` (`1 LDU = 0.4 mm`) to warped sheet
  measurements:

  `measured_mm = 0.9875 × nominal_mm + 0.3719 × height_mm`

  The `0.37 × height` term captures perspective magnification and side-wall
  projection cleanly across both plates (`h = 4.8 mm`) and bricks
  (`h = 11.2 mm`). Leave-one-part-out CV log-RMSE is `0.050` (long) and `0.104`
  (short). The 22 unmeasured parts are added with `n = 0` and conservative
  predictive spreads combining mean empirical spread and LOOCV RMSE in
  quadrature (`sd_long = 0.081`, `sd_short = 0.143`); all 19 measured rows
  remain bit-for-bit unchanged.

**Result 1: Internet validation (41 parts) and render test set (3 seeds):**

| Run | Seed | Config | Code | `internet/val` (41 parts, 1,565 imgs / 409 cap) Top-1 | Top-3 | Capture Top-1 | Macro-F1 | `internet_renders/test` (9,877) Top-1 | `own_renders/test` (600) Top-1 |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|
| `2oa5uies` | 0 | `shape_stage1` | structure | 93.7 % | 97.6 % | 98.3 % | 0.934 | 90.8 % | 99.5 % |
| `89lln462` | 1 | `shape_stage1` | structure | **94.1 %** | **97.9 %** | 98.0 % | **0.940** | **91.2 %** | 99.5 % |
| `taz9jv2r` | 2 | `shape_stage1` | structure | 93.4 % | 97.8 % | 97.8 % | 0.928 | 91.0 % | 99.3 % |
| **Mean** | 0–2 | `shape_stage1` | | **93.7 %** | **97.8 %** | **98.0 %** | **0.934** | **91.0 %** | **99.4 %** |

Breakdown of `internet/val` Top-1 (3-seed mean, unrestricted over all classes):

| Part group (`internet/val`) | Images | 19-part `internet+own` (3 seeds) | 41-part `stage1-41` (3 seeds) | Diff |
|---|---:|---:|---:|---:|
| 18 original internet parts | 502 | 94.5 % `[94.2, 94.8]` | 94.3 % `[93.8, 94.8]` | −0.2 pp |
| `4073` round plate 1×1 (`6141` alias) | 31 | 28.0 % `[25.8, 32.3]` | **92.5 %** `[90.3, 93.5]` | **+64.5 pp** |
| All 19 shared parts (`eval_internet.py`) | 533 | 90.6 % `[90.2, 91.2]` | **94.2 %** `[93.8, 94.7]` | **+3.6 pp** |
| 22 new Stage 1 parts (all) | 1,032 | — | **93.4 %** `[93.1, 93.7]` | — |
| ↳ 9 new basic bricks & plates | — | — | 94.0 % | — |
| ↳ 6 new tiles | — | — | 94.0 % | — |
| ↳ 7 new slopes | — | — | 92.6 % | — |

On `internet/val`, doubling the class count costs essentially nothing on the 18
original parts (−0.2 pp) while lifting `4073` by +64.5 pp (McNemar on 19 shared
parts vs `ok1tq8ks`: `0/6` captures `p = 0.031` for seeds 0 and 2, `1/6`
`p = 0.125` for seed 1). The weakest individual new part on `internet/val` is
`3024` plate 1×1 (66.7 %, only 9 val photos / 60 total photos, confused with
`3005` brick 1×1 without size information); the most frequent `internet/val`
confusions are scale-only pairs (`3069b ↔ 87079`, `2431 ↔ 3069b`, `2456 ↔ 3009`)
that the sheet size prior separates cleanly, plus `11477 ↔ 3069b`.

**Result 2: Whole pipeline on our own 54 test sheet photos (171 crops, 19 original parts):**

Evaluated with `scripts/eval_own.py` using the `imgsz=768` YOLO model and the
41-row LDraw-calibrated `data/reference/part_sizes.csv`:

| Variant (3 seeds each) | Size prior | Top-1 (crops) | Top-3 | `top1_k` (19 parts) | `photo_top1` (54 photos) | Macro-F1\* |
|---|---|---:|---:|---:|---:|---:|
| `internet+own` (19 parts) | off | 0.674 `[0.655, 0.690]` | 0.906 | 0.674 | 0.759 `[0.704, 0.815]` | 0.685 |
| `stage1-41` (41 parts) | off | 0.606 `[0.567, 0.649]` | 0.885 | **0.680** `[0.643, 0.713]` | **0.765** `[0.722, 0.833]` | 0.422 |
| `internet+own` (19 parts) | **on** | **0.862** `[0.854, 0.865]` | 0.969 | 0.862 | 0.907 `[0.889, 0.926]` | 0.862 |
| `stage1-41` (41 parts) | **on** | 0.821 `[0.789, 0.877]` | 0.946 | **0.866** `[0.848, 0.895]` | **0.914** `[0.889, 0.926]` | 0.627 |

Per-seed Stage 1 numbers with size prior:
- `2oa5uies` (seed 0): `top1 = 0.789`, `top1_k = 0.848`, `photo_top1 = 0.889` (McNemar vs `ok1tq8ks`: `2/2`, `p = 1.000`)
- `89lln462` (seed 1): **`top1 = 0.877`**, `top1_k = 0.895`, `photo_top1 = 0.926` (McNemar vs `64ufe2rs`: `0/0`, `p = 1.000`)
- `taz9jv2r` (seed 2): `top1 = 0.795`, `top1_k = 0.854`, `photo_top1 = 0.926` (McNemar vs `8837hoe4`: `0/1`, `p = 1.000`)

\*Note on `macro_f1`: `metrics.macro_f1` averages over `union(y_true, y_pred)`.
Because the 22 new parts never appear in `y_true` on our old test photos, every
new part predicted even once adds a `0.0` F1 class to the denominator,
mechanically pulling `macro_f1` from ~0.86 down to `0.627`. The honest
comparison on the 19 parts is `top1` (`0.862 → 0.821`), `top1_k` (`0.862 →
0.866`), and `photo_top1` (`0.907 → 0.914`).

**Result 3: Error diagnosis & size-prior ablation on our 54 test photos:**

Summing all errors across the 3 Stage 1 seeds with the 41-row size prior
(92 errors out of 513 crops; compare 71/513 for the 19-part baseline):

- **Errors within the 19 original parts:** 57/513 (actually *fewer* than the
  19-part baseline's 71/513; `top1_k` rises 0.862 → 0.866).
- **False positives into the 9 new basic bricks & plates:** **0 / 513** across
  all 3 seeds.
- **False positives into the 6 new tiles:** **7 / 513** (1.4 %).
- **False positives into the 7 new slopes:** **28 / 513** (5.5 %) — 80 % of all
  new-class errors! Almost all are standard bricks predicted as slopes of the
  *exact same footprint and height*: `3004 → 3040b` (8), `3001 → 3037` (4),
  `3003 → 3039` (4), `3005 → 54200` (3), `3022 → 11477` (3). From straight
  above, a 45° slope shares both footprint and height with the matching brick; on
  low-contrast crops where studs are faint, the CNN occasionally guesses the
  slope.

*Size-prior ablation (41-row LDraw prior vs. 19-row measured-only prior with
fallback for the 22 new parts):*

| Size prior table | `stage1-41` Top-1 (3 seeds) | `photo_top1` | False positives into new classes (per seed, sum) |
|---|---:|---:|---|
| 19 measured rows (`everything` fallback for new) | 0.850 `[0.825, 0.883]` | 0.938 | 9, 6, 6 (sum 21) |
| **41 rows (19 measured + 22 LDraw `n = 0`)** | 0.821 `[0.789, 0.877]` | 0.914 | 14, 6, 15 (sum 35) |

The 19-row table scores +2.9 pp higher on our old test photos *only* because
the `everything` fallback artificially suppresses all 22 new classes, which
happen to have zero ground-truth bricks in our old test set. That bias would
hurt real new parts during evaluation. We therefore keep the calibrated 41-row
table in `data/reference/part_sizes.csv` as the fair, unpenalised prior for
all 41 classes.

**Conclusion:**

- Expanding from 19 to 41 standard LEGO parts works cleanly with the existing
  `SmallCNN (width=32)` architecture: 93.7 % top-1 / 98.0 % capture top-1 on
  `internet/val`, no degradation on `photo_top1` (0.914 vs 0.907, McNemar
  `p = 1.0` on all 3 seeds), no degradation on `top1_k` (0.866 vs 0.862), and
  zero false positives from the 9 new basic bricks/plates.
- The real cost of adding 22 unseen parts is −4.1 pp unrestricted per-brick
  top-1 on our 19-part test set (`0.862 → 0.821`, with wider seed variance
  `[0.789, 0.877]`), overwhelmingly driven by same-footprint slopes
  (28 of 35 new-class errors).
- Seed 1 (`89lln462`) is the best Stage 1 checkpoint by our valid selection
  criterion (`internet/val` macro-F1 `0.940`, top-1 `94.1 %`) and also reaches
  `0.877` top-1 / `0.926` `photo_top1` on our test photos, though the honest
  expected performance of the variant is the 3-seed mean (`0.821`). It is now
  the default model (`models/shape.pt`). Next concrete gap: real sheet photos
  of Stage 1 parts so we can measure recall on the new parts directly instead
  of only on `internet/val`.

## 2026-12-18: Hand-corrected YOLO labels, imgsz=768 for 1×6 bricks, and TTA

**Question:** How accurate is YOLO-seg against real hand-corrected labels
instead of draft labels? Why does YOLO cut off the ends of `1×6` bricks
(`3009`, `3666`, `MIXED`), and does fixing the `1×6` train labels + changing
`imgsz` solve it? Does test-time augmentation (TTA) in the shape CNN help on
our photos?

**Setup:**

- Hand-corrected labels in CVAT (`data/labels/sheets/`, cast shadows excluded):
  - `cvat_A`: 42 val/test photos (14 val / 40 bricks, 28 test / 82 bricks;
    122 bricks total), kept strictly out of YOLO training.
  - `1×6` + `MIXED` train photos: all 19 train photos (`3009`, `3666`,
    `MIXED`), of which 11 had cut-off brick ends and `3666_IMG_3516` had a
    false-positive background blob (3 → 2 polygons).
- YOLO-seg trained from scratch (`yolo26n-seg.yaml`, `pretrained=False`,
  100 epochs, `batch=16`, `seed=0`, 162 train / 28 val photos).
- Whole-pipeline evaluation: the 3 team seeds of `shape_internet_own`
  (`ok1tq8ks`, `64ufe2rs`, `8837hoe4`) on `val` (87 bricks) and `test`
  (171 bricks), with and without `SizePrior` (refitted on `train` for the
  new YOLO model via `scripts/size_check.py`).

**Result 1: Draft vs. hand-corrected YOLO labels (`models/bricks_yolo.pt` old `1024` on `cvat_A`):**

Removing cast shadows shrank mask areas by −12.6 % (median). Scoring the old
`1024` YOLO against the hand labels vs. its own drafts:

| Subset (`cvat_A`) | Metric | vs. Draft | vs. Hand | Diff |
|---|---|---:|---:|---:|
| Test (28 photos, 82 bricks) | Precision / Recall @ 0.50 | 1.000 | **1.000** | ±0.000 |
| | Precision / Recall @ 0.75 | 1.000 | **0.720** | −0.280 |
| | Mask mAP50-95 | 1.000 | **0.604** | −0.396 |
| | Mean / Median IoU | 0.993 | **0.821** / 0.817 | −0.172 |
| All (42 photos, 122 bricks) | Mask mAP50-95 | 1.000 | **0.625** | −0.375 |
| | Mean IoU | 0.993 | **0.836** | −0.156 |

YOLO finds every single brick (122/122), but draft-based mAP50-95 was an
inflated self-comparison; real mask sharpness is lower mainly because YOLO
learned cast shadows from the old draft training masks.

**Result 2: Fixing `1×6` clipping — why `imgsz=768` beats `1024` and `640`:**

Retraining at `imgsz=1024` with the 19 fixed `1×6` train labels alone barely
helped (`test` mAP50-95 `0.604 → 0.614`): diagonal `1×6` bricks improved,
but strictly horizontal/vertical `1×6` bricks (`MIXED_IMG_8844`,
`MIXED_IMG_8847`, `3009_IMG_8820`, `3666_IMG_3524`) were still cut off with
a straight axis-aligned line. Cause: at `imgsz=1024`, a `1×6` brick is
~`317 × 50 px` — narrow enough to land on stride-8 P3, whose `reg_max=16`
box head caps box length at ~`240 px`. At `imgsz=768`, a `1×6` brick is
~`238 px` (fits inside P3) while preserving fine mask resolution:

| YOLO variant (from scratch, 100 ep) | Test P/R @ 0.50 | Test P/R @ 0.75 | Test mAP50-95 | 1×6+MIXED P/R @ 0.75 | 1×6+MIXED mAP50-95 | 1×6+MIXED Med IoU |
|---|---:|---:|---:|---:|---:|---:|
| Old `1024` (draft train) | 1.000 / 1.000 | 0.720 | 0.604 | 0.444 | 0.555 | 0.734 |
| New `1024` (fixed 1×6 train) | 1.000 / 1.000 | 0.732 | 0.614 | 0.556 | 0.563 | 0.759 |
| New `640` + `degrees=180` + `flipud=0.5` | 0.976 / 1.000 (2 FP) | 0.679 / 0.695 | 0.576 | 0.556 | 0.525 | 0.750 |
| **New `768` + `flipud=0.5`** | **1.000 / 1.000** | **0.756** | 0.588 | **0.778** | **0.598** | **0.783** |

Every single `1×6` / `MIXED` test photo improved with `768` (`3666_IMG_3524`
+0.087, `3009_IMG_3530` +0.057, `3009_IMG_8820` +0.029, `MIXED_IMG_8847`
+0.029, `3666_IMG_3428` +0.019; `MIXED_IMG_8844` clean 3/3 bricks unclipped;
inference 4.4 ms → 2.2 ms). Adopted as new `models/bricks_yolo.pt` with
`IMGSZ = 768` in `src/legorec/segment/bricks.py` and rebuilt
`data/reference/part_sizes.csv`.

**Result 3: Whole pipeline (3 seeds of `shape_internet_own`, with size prior) and TTA:**

| Variant (mean over 3 seeds, size prior ON) | Val Top-1 | Test Top-1 `[min, max]` | Test Macro-F1 | `3009` (1×6) | `3666` (1×6) |
|---|---:|---|---:|---:|---:|
| Old YOLO `1024` (baseline) | 0.866 | 0.844 [0.830, 0.860] | 0.837 | 0.56 | 0.83 |
| **New YOLO `768` (refitted size prior)** | 0.851 | **0.862 [0.854, 0.865]** | **0.862** | **0.67** | **1.00** |
| Old YOLO `1024` + TTA 4× | 0.866 | 0.862 [0.854, 0.865] | 0.855 | 0.67 | 0.83 |
| New YOLO `768` + TTA 4× (refitted prior) | 0.854 | 0.867 [0.860, 0.877] | 0.866 | 0.67 | 1.00 |

- Without the size prior, new `768` YOLO also beats `1024` on both splits
  (`val` 0.636 → 0.659, `test` 0.665 → 0.674).
- TTA (4× rotations / 8× dihedral) helps without size prior (+1.1–3.4 pp),
  but with size prior gives ±0.0 pp on `val` (McNemar p = 1.000) and
  non-significant gains on `test` (p = 0.125–1.000) at 4–8× compute cost.
  **Conclusion:** keep `768` YOLO; do not adopt TTA.

## 2026-11-21: Whole pipeline on our test photos, internet + own model, size prior

**Question:** How good is the whole pipeline (find bricks → shape CNN) on our
sheet photos that no model has seen? Does a model without Kaggle renders
(internet photos and renders + our renders) do better? And does the size of a
brick in mm, which the sheet gives us for free, fix the length errors?

**Setup:**

- Data: [`scripts/eval_own.py`](../scripts/eval_own.py) `--source yolo` on
  the **test split** of [`data/splits/sheets.csv`](../data/splits/sheets.csv)
  (fingerprint `73d77144` after the 3062 → 3062b rename): 54 photos,
  171 bricks of 19 parts, MIXED left out. The label of every brick is its
  part folder, so no hand labels are needed; every mask YOLO returns is
  counted (also a half brick). YOLO was trained on train / val, so only test
  is a fair number. Comparisons between models use only the parts that all
  of them know: 13 parts, 37 photos, 148 bricks for the Kaggle models.
- Old models: renders + internet, contrast stretch, seeds 0–2 (`rydhagpu`,
  `x32vqyv2`, `p29f3lck`).
- New model `mil3vhvf` (W&B `summer-glitter-27`, seed 0 only),
  [`configs/shape_internet_own.yaml`](../configs/shape_internet_own.yaml):
  no Kaggle renders. Internet photos (2,577 train, 8× per epoch), internet
  renders (34,465), our renders from `render_ldraw.py` (4,800: 3005, 3062b,
  4073), and for 4073 the bricks on our train sheet photos (only 4). 19
  classes; the best epoch is picked on the internet photos (val). New split
  files `internet_renders.csv` and `own_renders.csv` (80 / 10 / 10 by pose).
- Size prior ([`legorec.shape.size_prior`](../src/legorec/shape/size_prior.py)):
  the brick area is warped to 8 px/mm, so every crop has a size in mm. Per
  part, median and robust spread of log(long side) and log(short side) of
  the smallest rotated rectangle around the mask, measured on the **train**
  sheet photos ([`data/reference/part_sizes.csv`](../data/reference/part_sizes.csv),
  `scripts/size_check.py`). Added to the CNN scores as
  log P(size | part). No training, no tuning on test.

**Result 1: finding bricks is not the bottleneck** (old models, 13 parts,
37 test photos, mean [min, max] over 3 seeds):

| Crops | Top-1 per crop | Top-1 per photo |
|---|---|---|
| cut by hand (`own_crops`, same photos) | 0.562 [0.555, 0.575] | 0.694 |
| `find_bricks` (threshold) | 0.595 [0.574, 0.615] | 0.748 |
| YOLO | 0.556 [0.520, 0.581] | 0.721 |

Within the seed ranges: what goes wrong, goes wrong in the CNN.

**Result 2: the new model is not better without size** (YOLO crops, test):

| | `mil3vhvf` (internet + own) | old, 3 seeds |
|---|---|---|
| internet photos val (in training data) | 96.0 % (19 classes) | 93.4 % (13 parts) |
| our test photos, 13 common parts | 0.507 | 0.556 [0.520, 0.581] |
| our test photos, all 19 parts | 0.556, macro-F1 0.597 | – |

McNemar per photo, `mil3vhvf` vs `rydhagpu`: 4 / 8, p = 0.39. The new parts
(2654, 3666, 3710, 4073, 6215) are mostly right, but with 2–6 bricks each.
The errors are the same as before: brick → plate with the same footprint
(3003 → 3022, 3004 → 3023, 3001 → 3020: 28 of 76) and brick → smaller brick.
96 % on internet photos but 56 % on ours: the gap is between the internet
photos and our photos, not between renders and photos.

**Result 3: the size prior** (top-1 per crop, YOLO crops):

| Model | Split | No size | Long side only | Long + short side | Per photo (long + short) |
|---|---|---|---|---|---|
| `mil3vhvf` | val | 0.586 | 0.690 | **0.782** | 0.926 |
| `mil3vhvf` | test | 0.556 | 0.690 | **0.819** | 0.870 |
| old, 3 seeds | val | 0.500 | 0.699 | **0.787** | 0.895 |
| old, 3 seeds | test | 0.556 | 0.734 | **0.806** [0.797, 0.824] | 0.937 |

With both sides the errors of `mil3vhvf` on test drop from 76 to 31.
Left: brick → plate 14 (3003 → 3022: 8, 3004 → 3023: 6), 3003 → 3004: 4.
A brick measures ~8 % larger than a plate with the same footprint (its top
is closer to the camera), not enough to separate them.

**Result 4: masks from YOLO for the training images** (added the same day).
The CNN is trained on images that come without a mask (internet photos and
renders, our renders); so far `brick_mask` cut them out, which keeps the
shadow. On the sheet photos the CNN gets YOLO masks, without shadow. New
option `mask: yolo` in the training config: every training image is put on a
canvas at sheet scale, YOLO cuts it out like a sheet photo, `brick_mask` only
where YOLO finds nothing (16 % of the internet photos, 1 % of the renders).
`shape_internet_own`, seeds 0–2 each, YOLO crops of our sheet photos, top-1 per
brick, mean [min, max]:

| | `brick_mask` (`mil3vhvf`, `2or7y8hx`, `v31pj37r`) | YOLO mask (`ok1tq8ks`, `64ufe2rs`, `8837hoe4`) |
|---|---|---|
| val, no size | 0.575 [0.540, 0.598] | **0.636** [0.609, 0.678] |
| test, no size | 0.595 [0.556, 0.643] | **0.665** [0.637, 0.696] |
| val, size prior | 0.793 [0.782, 0.805] | **0.862** [0.851, 0.885] |
| test, size prior | 0.821 [0.819, 0.825] | **0.844** [0.836, 0.860] |
| test per photo, size prior | 0.895 | **0.920** |
| internet photos val (in training data) | 95.6–96.2 % | 94.6–95.0 % |

On the current code (after [#36](https://github.com/BluePineappleCake/lego-recognition-fhdo/pull/36),
measured 2026-11-21, the same with tag `v1-legacy` and with `main`),
`ok1tq8ks` gets 0.830 top-1 on test with the size prior (0.907 per photo),
one brick fewer than in the table, which was measured before #36.

YOLO masks are better in every row and every seed; with the size prior even
the worst YOLO seed beats the best `brick_mask` seed. McNemar per photo is not
significant (seed-matched, test with size prior: 3/1, 1/0, 2/1): only 1–8 of
the 54 test photos differ at all. `mask: yolo` is now the setting of
`configs/shape_internet_own.yaml`; the three `brick_mask` runs above were
trained with that file before this change.

**Side results:**

- The size-feature model `lydt7czi` on sheet crops (`real_scale` 1.28,
  render px per sheet px, median over 13 parts on the train photos, 1.16 to
  1.43 per part): 0.054, the same answers as the renders-only baselines
  (McNemar 0 / 0). Renders-only models fail on real photos before the size
  matters; this cannot tell whether the size feature helps.
- A part without a row in the size table first got 0 (no penalty). For the
  50-class models, answers then moved to parts without a size: test top-1
  went up but macro-F1 went down (0.496 → 0.400). Noticed on test; the fix
  (such parts get the size distribution of all parts) was then checked on
  val first (macro-F1 0.414 → 0.558) and gives 0.617 on test.

**Conclusion:**

- The sheet is not only for finding bricks: its 8 px/mm make the size of
  every brick known, and that is worth +23 to +26 pp top-1 on our test
  photos, without any training. This is the largest gain on real photos so
  far. The size prior is on by default in `scripts/find_bricks.py`.
- More internet data does not close the gap to our photos. With the size
  prior the old and the new model are about equal (0.806 vs 0.821, 3 seeds
  each).
- Training images cut out by YOLO, like the sheet photos, help a little but
  in every seed: 0.821 → 0.844 on test, 0.793 → 0.862 on val (size prior).
  Default model: `ok1tq8ks`, the best of the three on val (picked on val,
  not on test).
- The remaining large error is brick vs plate. From straight above both look
  alike and measure (almost) alike.

**Careful:**

- `sheets.csv` splits by photo, not by session: the size table and the test
  photos come from the same sessions (same camera height, same perspective).
  On a new session the numbers may be lower.
- 4073 in `mil3vhvf`: only 4 real training bricks, from the same sessions as
  its 2 test bricks.
- The model and the size prior were judged on 54 test photos: a difference
  of 2 pp is within what one new session could change.

**Open:**

- YOLO finds no brick on 16 % of the internet photos (mostly light bricks on
  a light background): new sheet photos of exactly that, then retrain YOLO,
  then `brick_mask` can go.
- Brick vs plate: photos at ~45° (side wall visible) or the width of the
  shadow.
- A new photo session (other day, other light) as a frozen test.
- More real photos of 4073 and of parts with few bricks (2654, 3009, 3010:
  7–8 train bricks each in the size table).

## 2026-11-20: Finding bricks with YOLO-seg (one class "brick")

**Question:** Can a YOLO segmentation model, trained by us on our own sheet
photos, find every brick? It should replace `find_bricks` (colour
threshold), which returns bricks that touch as one blob. YOLO only finds
bricks; which part a brick is stays the job of the shape CNN.

**Setup:**

- Photos: our 246 sheet photos in `data/raw/photos/` (the copy in
  `lego-real-photos/` is skipped as duplicates), warped to the brick area at
  8 px/mm (1080 × 1240 px). Split by photo, per part 70 / 15 / 15
  ([`data/splits/sheets.csv`](../data/splits/sheets.csv), fingerprint
  `3325911c`): 162 / 28 / 56 photos with 515 / 90 / 177 bricks.
- Labels: drafts from `find_bricks` with the new local background (next
  section), written by [`scripts/export_yolo.py`](../scripts/export_yolo.py).
  8 photos corrected by hand in CVAT
  ([`scripts/cvat_labels.py`](../scripts/cvat_labels.py), stored in
  `data/labels/sheets/`): 2 with two touching 2×4 bricks, 3 with a white
  brick on white paper, 3 with a dark brown brick on altrosa paper.
- Model: `yolo26n-seg.yaml` **from scratch, no COCO weights**, Ultralytics
  8.4.216, `imgsz=1024`, 100 epochs, everything else default. 8 min on the
  RTX 4080. Output: `runs/segment/train/weights/best.pt`.

**find_bricks: one background colour vs local background.** The first crops
(2026-11-16) compared every pixel with one colour, the median of the area's
border. Light gradients, dark corners and paper texture became "bricks".
Now the background colour is the median in a 41 × 41 mm window around every
pixel (`background="local"`, the default; the old method is still there as
`background="border"` and gives exactly the old crops). Checked against our
hand-checked crops, all 246 photos:

| | border (old) | local (new) |
|---|---|---|
| crops we had thrown away (shadows, gradients) still found | 175 of 175 | 0 of 175 |
| kept bricks found | – | 594 of 604 |
| mixed photos with the right number of bricks (`labels_mixed.csv`) | 5 of 7 | 7 of 7 |
| photos to check by hand (`review.csv`) | 111 | 16 (7 false alarms) |

The 10 "missed" kept bricks were merged with a shadow blob in the old crops;
the local method finds them on their own. Still weak: bricks that touch
(one mask), a white brick on white paper (only its shadow is found).

**Result** (`best.pt`, masks; boxes are almost the same):

| Split | Photos | Bricks | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|---|---|
| val | 28 | 90 | 0.998 | 1.000 | 0.995 | 0.924 |
| test | 56 | 177 | 0.993 | 1.000 | 0.995 | 0.916 |

Speed: about 5 ms per photo. The test split was evaluated once
(2026-11-20) and stays frozen until the model is final.

**Conclusion:**

- YOLO finds separated bricks as reliably as `find_bricks`: every brick of
  val and test, about one false alarm in 177. Val and test agree, so this is
  not tuned to the 28 val photos.
- No pretrained weights are needed for this step.
- In the pipeline (`segment.bricks_on_sheet`, `scripts/find_bricks.py`) a
  mask that lies more than half inside a surer one is dropped (the extra
  piece of a long 1×6 brick). With that, YOLO finds exactly 177 bricks on
  the test split, the same number as `find_bricks` on every test photo.
- **Not shown yet: that YOLO is better than `find_bricks`.** Apart from 8
  photos, all labels (val and test too) come from `find_bricks` itself, and
  touching bricks occur only on the 2 corrected train photos. The numbers
  measure "YOLO does what `find_bricks` does, on separated bricks".

**Open:**

- 10 new sheet photos with touching bricks and small piles, true count by
  hand. Compare the counting errors of YOLO and `find_bricks`. This decides
  whether YOLO replaces `find_bricks` in the pipeline.
- Pipeline: crops for the shape CNN from YOLO masks; check that they look
  like the crops of `find_bricks` (both include the shadow).

## 2026-11-19: Shape models on our own photos

**Question:** How good are the shape models on our own photos, and does
training with the internet photos help there too?

**Setup:**

- Data: [`scripts/eval_own.py`](../scripts/eval_own.py) on
  `photos_own_cutout`: 638 crops from 168 photos (cut with the old
  `find_bricks`, checked by hand), only the 13 parts that are render classes.
  6 of our 19 parts (2654, 3009, 3666, 3710, 4073, 6215) are not render
  classes: the model cannot answer them.
- All photos, no split yet: an exploration, not the final test.
- Crops of one photo are not independent (same part, same light): counted per
  crop and per photo (mean probability over the crops of a photo); McNemar
  per photo.
- Models: all checkpoints in `models/` except size feature.

**Result:**

| Variant | Runs | Top-1 per crop | Top-1 per photo |
|---|---|---|---|
| renders only, baseline | – | 6 % | 7 % |
| renders only, contrast stretch | 4 | 13 % | 17 % |
| renders + internet, contrast stretch | 3 (seeds 0–2) | 49 % | 61 % |

- The 3 seeds of renders + internet are within 0.5 pp of each other;
  renders + internet vs renders only: p < 0.001 for every seed pair
  (McNemar per photo).
- The most frequent errors are a brick and a plate with the same footprint:
  3003 → 3022 (34), 3004 → 3023 (33), 3001 → 3020 (20); 15–18 % of all
  crops. If all of them were fixed, top-1 per crop would be 64–67 %.
- AdaBN (BatchNorm statistics re-estimated on our crops, 2-fold by photo):
  +1–2 pp, within the noise.

**Conclusion:** Training with the internet photos helps on our own photos as
well (13 % → 49 % per crop), but half of the bricks are still wrong. The
largest single error is brick vs plate: on top-down photos the height of a
brick is hard to see.

**Careful:** most parts were photographed in only one session (one phone).
A model fine-tuned on these photos could learn the session instead of the
part; a frozen test set needs a new session with all parts on both phones.

**Open:**

- Class list renders ∪ internet: the internet photos and renders of 2654,
  3009, 3666, 3710 and 6215 are dropped at the moment (`only_parts` in
  `load_internet_data`).
- A/B test: the same bricks from above vs at ~45°, paired per photo; does the
  brick/plate error go down?
- Fine-tuning on our own photos, after a frozen test session exists.

## 2026-11-11: Seeds 0 to 3 for baseline and size feature

**Question:** Does the size feature really reduce length errors, or was the
difference between single runs luck? Open since 2026-10-23.

**Setup:** configs `shape_baseline` and `shape_size_feature`, seeds 0–3,
code mask2-pad (`main` at 3f46094), Kaggle GPU T4 x2, render test set.
Run by Sami with `WANDB_MODE=offline`: the runs are not in W&B yet, the
numbers are from the `[render test]` line of the script output.
Run ids (seeds 0–3): baseline `trpurok9`, `3o8pk2ul`, `7v5xgsk1`, `6xpj1iq9`;
size feature `xbzi8q4v`, `d1sq4h9f`, `yt6ml3qe`, `k1c17b38`.

**Result** (render test set, 4,000 images)

| Config | Seed | Top-1 | Top-3 | Length errors | Other errors |
|---|---|---|---|---|---|
| baseline | 0 | 94.55 % | 99.48 % | 78 | 140 |
| baseline | 1 | 95.03 % | 99.48 % | 80 | 119 |
| baseline | 2 | 94.40 % | 99.42 % | 75 | 149 |
| baseline | 3 | 94.40 % | 99.50 % | 82 | 142 |
| size feature | 0 | 95.43 % | 99.58 % | 72 | 111 |
| size feature | 1 | 94.50 % | 99.60 % | 83 | 137 |
| size feature | 2 | 95.05 % | 99.52 % | 68 | 130 |
| size feature | 3 | 95.45 % | 99.62 % | 57 | 125 |

Mean (min–max) over seeds 0–3:

| Config | Top-1 | Length errors | Other errors |
|---|---|---|---|
| baseline | 94.59 % (94.40–95.03) | 78.75 (75–82) | 137.5 (119–149) |
| size feature | 95.11 % (94.50–95.45) | 70.0 (57–83) | 125.75 (111–137) |

**Conclusion**

1. The size feature lowers the length errors on average from 78.75 to 70.0
   (about -11 %) and raises top-1 by about 0.5 pp.
2. The ranges overlap: size feature seed 1 has 83 length errors, more than
   every baseline run. The effect is probably real but small; 4 seeds are
   not enough to call it final.
3. On the current code the baseline is stable (75–82 length errors). The 115
   of `wobbly-feather-2` came from the first script.
4. Unexpected: the other errors also go down (137.5 → 125.75). The
   hypothesis was that the size only helps the length pairs.

**Open:** sync the offline runs to W&B; seeds 0–3 for contrast stretch; more
seeds or a paired test if a decision depends on the size feature; why do the
other errors go down?

- Handle shadows in `brick_mask`, check on renders with
  `scripts/check_preprocess.py`.
- Retrain on the current code (`mask2-pad`) before comparing further.

## 2026-11-18 (2): Training with renders + internet photos

**Question:** Do real photos in the training set close the render-to-real
gap? And what do they cost on renders?

**Setup:**

- Configs: [`configs/shape_contrast.yaml`](../configs/shape_contrast.yaml)
  (renders only) and
  [`configs/shape_contrast_internet.yaml`](../configs/shape_contrast_internet.yaml):
  the same plus the 1,901 photos of `internet/train` (13 parts), each used 8
  times per epoch (`real_repeat: 8`): 47,208 training images per epoch, about
  a third real photos.
- Code: `mask2-pad`, seeds 0, 1, 2 for each config. Model selection as
  always on the render val set.
- `internet/val` is now logged after every epoch (`internet_val/*` in W&B)
  for every run. Final numbers below with `scripts/eval_internet.py`.
- Speed on the RTX 4080: ~9 s per epoch renders only, ~11–14 s with photos.

**Result:**

| Run | Config | Seed | Render test top-1 | Length / other errors | Internet val top-1 | Top-3 | Per capture | Conf |
|---|---|---|---|---|---|---|---|---|
| `efgo8od0` | renders only | 0 | 92.03 % | 113 / 206 | 23.3 % | 38.8 % | 29.2 % | 0.43 |
| `czendws5` | renders only | 1 | 92.10 % | 120 / 196 | 24.2 % | 39.6 % | 31.2 % | 0.44 |
| `7igjkjkp` | renders only | 2 | 92.45 % | 113 / 189 | 28.1 % | 43.5 % | 32.3 % | 0.44 |
| `rydhagpu` | + internet | 0 | 91.80 % | 107 / 221 | 93.3 % | 98.3 % | 95.8 % | 0.83 |
| `x32vqyv2` | + internet | 1 | 92.47 % | 106 / 195 | 93.5 % | 98.0 % | 95.8 % | 0.82 |
| `p29f3lck` | + internet | 2 | 91.70 % | 105 / 227 | 93.5 % | 98.6 % | 97.9 % | 0.83 |

Mean (range) over the 3 seeds:

| Config | Render test top-1 | Length errors | Other errors | Internet val top-1 | Per capture |
|---|---|---|---|---|---|
| renders only | 92.2 % (92.0–92.5) | 115 | 197 | 25.2 % (23.3–28.1) | 30.9 % |
| + internet | 92.0 % (91.7–92.5) | 106 | 214 | 93.4 % (93.3–93.5) | 96.5 % |

- McNemar on captures, every renders-only model vs every mixed model: 0 vs
  61–66 captures, p < 0.001. Between seeds of the same config: p ≥ 0.5.
- Image-level McNemar is misleading here: two renders-only seeds differ with
  p = 0.02 on images but p = 0.55 on captures. Only use the capture test.
- Macro-F1 on internet val (0.81–0.92 for the mixed models) is not reliable
  with 13 parts: one stray prediction of a part that is not in the photos
  adds a class with F1 = 0 to the average. Use top-1 per capture.

**Curves:** renders-only models jump between 4 % and 31 % on internet val from
epoch to epoch; the transfer is luck, not learned. With photos, internet val
rises steadily to ~93 % by epoch 20 and stays there, so model selection on
render val also picks a good epoch for the photos.

**Conclusion:**

1. Real photos in training close the gap on the internet photos almost
   completely (25 % → 93 %) and make the confidences sensible again (0.83 at
   93 %).
2. Cost on renders: none measurable. Top-1 -0.2 pp, within the seed range;
   fewer length errors, slightly more other errors.
3. This is an upper bound: train and val photos come from the same rig (same
   light, background, cropping, partly the same bricks). The model may have
   learned the rig rather than real bricks. The real test is our own photos.
4. `models/shape.pt` stays `56b289he` until that test is done.

**Open:**

- Our own photos: freeze `test.csv`, evaluate all six models.
- Fewer repeats (`real_repeat: 2, 4`) and fewer photos: how many real photos
  are needed?

## 2026-11-18: Internet photos, first large real-photo evaluation

**Question:** How large is the render-to-real gap on many real photos? How
much of it comes from the preprocessing and how much from the model?

**Setup:**

- Data: internet photos ([data/README.md](../data/README.md), section 2b),
  split `data/splits/internet.csv` (`e4434e94`), **val**, only the 13 parts
  that are also render classes: 356 photos from 96 captures (one capture = one
  brick, seen by 2–6 cameras).
- Models: `hki5v89j` (baseline, mask2), `o8jomt0u` (baseline, repo before
  #13), `56b289he` (contrast stretch, mask2). `lydt7czi` skipped: size
  feature, and the photos are tightly cropped, so the brick size in pixels
  says nothing.
- Preprocessing: current code (`mask2-pad`), although the checkpoints were
  trained with older versions (open item `PREPROCESS_VERSION`).
- Script: `scripts/eval_internet.py`.

**Result** (internet val, 356 photos / 96 captures):

| Run | Config | Top-1 | Top-3 | Top-1 among the 13 | Top-1 per capture | Conf | Length errors | Other errors |
|---|---|---|---|---|---|---|---|---|
| `hki5v89j` | baseline | 2.5 % | 9.3 % | 12.4 % | 3.1 % | 0.58 | 2 | 345 |
| `o8jomt0u` | baseline | 1.7 % | 8.1 % | 12.1 % | 2.1 % | 0.56 | 2 | 348 |
| `56b289he` | contrast stretch | 25.8 % | 40.4 % | 38.2 % | 28.1 % | 0.46 | 45 | 219 |

- *Top-1 among the 13:* best guess among the parts that occur in these
  photos. *Per capture:* one answer per capture, mean probability over its
  cameras.
- McNemar `hki5v89j` vs `56b289he`: images 2 / 85, captures 0 / 24
  (only baseline right / only contrast right), p < 0.001 for both. The test on
  captures is the honest one: cameras of one capture are not independent.
- `hki5v89j` vs `o8jomt0u`: no difference (captures 2 / 1, p = 1.0).

Mask threshold `thr` of `brick_mask` (exploration on val, not a setting we
keep):

| `thr` | 12 (default) | 20 | 30 | 45 |
|---|---|---|---|---|
| `56b289he` | 25.8 % | 30.6 % | 31.7 % | 28.1 % |
| `hki5v89j` | 2.5 % | 2.5 % | 3.1 % | 3.4 % |

**What the model sees** (one photo per capture, photo | 96 × 96 crop,
green = right):
[crops 1](figures/2026-11-18_internet_val_crops_1.jpg),
[crops 2](figures/2026-11-18_internet_val_crops_2.jpg)

1. In most crops the brick is found, but about half show a light halo: the
   shadow is counted as brick and the stretch makes it bright. The renders
   have no shadows.
2. About 8 of 96 crops are unusable: white or beige bricks on a light
   background, only fragments of the brick are left.
3. Many errors are on clean crops: 3005 (brick 1×1) is wrong in all 57 photos,
   mostly as 3063 (curved brick); 3062 (round brick 1×1) 0 / 18; 3003 → 99301
   / 3046 (roof tiles); dark green 3021 → 3020.
4. 3020 (plate 2×4) is right 22 / 22, but it is also the most frequent answer
   (65 times): partly a bias, not only recognition.

**Conclusion:**

1. The gap is huge: ~92 % on renders vs 25.8 % on real photos for the default
   model. Without the contrast stretch the model is at chance level.
2. Contrast stretch is clearly the better default on real photos, now on
   enough photos for a significant paired test.
3. The preprocessing explains a part (+6 pp with a stricter threshold), most
   of the gap remains: the model itself does not transfer.
4. Limits: the internet photos are not our setup (tightly cropped, other
   camera, other light). They show the size of the problem, the number that
   counts stays the one on our own photos. `internet/test` is untouched.

**Open:**

- Train with renders + `internet/train` (new config), evaluate on
  `internet/val` and on our own photos.
- Handle shadows in `brick_mask`, check on renders with
  `scripts/check_preprocess.py`.
- Retrain on the current code (`mask2-pad`) before comparing further.

## 2026-11-05: Model files, first real photos, default model

### Which checkpoint file belongs to which run?

The run ids were confirmed from the config that is stored in each checkpoint.

| File | Run | Config | Code |
|---|---|---|---|
| `shape_o8jomt0u.pt` | `o8jomt0u` | baseline | repo before #13 |
| `shape_hki5v89j.pt` | `hki5v89j` | baseline | mask2 |
| `shape_56b289he.pt` | `56b289he` | contrast stretch | mask2 |
| `shape_lydt7czi.pt` | `lydt7czi` | size feature | after #13, before the contrast option |

- `lydt7czi` was missing from this log. It is now in the table of 2026-10-29
  (render test results still tbd). Its W&B tag `size-feature` is missing.
- `shape.pt` was a byte-identical copy of `hki5v89j`.

### First real photos

Exploration only: these photos are **not** the frozen test set.

| Model | Top-1 | n photos |
|---|---|---|
| baseline `hki5v89j` | tbd | tbd |
| contrast stretch `56b289he` | tbd | tbd |

**Result:** contrast stretch is better than the baseline on real photos,
although it is worse on renders (-2.1 pp). This fits the hypothesis of
2026-10-29: in greyscale, coloured bricks are too dark.

**Not checked yet:** a paired comparison (McNemar test), which colours the
gain comes from, more than one seed.

### Default model

`models/shape.pt` = `56b289he` (W&B name `valiant-pond-9`, artifact
`shape-cnn:v2` with the alias `default`; contrast stretch, seed 0, mask2).
This is provisional until seeds 0–3 and a real val set confirm it.
Previous default: `hki5v89j` (baseline).

### Open

- Checkpoints do not store `PREPROCESS_VERSION`. So models trained with
  `mask2` silently run with the newer preprocessing since
  [#18](https://github.com/BluePineappleCake/lego-recognition-fhdo/pull/18).
  Store it and warn on a mismatch.
- Retrain baseline and contrast stretch on the current code, seeds 0–3.

## 2026-10-29: Robust brick mask, contrast stretch, run-to-run variation

### Robust brick mask ([#14](https://github.com/BluePineappleCake/lego-recognition-fhdo/pull/14))

**Problem:** the old brick detection counted every pixel whose grey value
differed from the background. A thin dark line at the edge of a catalog image
made the "brick" as wide as the whole image.

**Change** (`preprocess.brick_mask`): brick = the largest region whose colour
differs from the background, measured in Lab colour space, after a
morphological closing (which fills small gaps in the mask).

**Result:**

- Renders: 5,000 images checked with `scripts/check_preprocess.py`. None
  changes the measured size by more than 2 % (max. 1.3 %), so nothing got
  worse on renders.
- The catalog image with the thin dark line at the bottom edge: measured size
  652 px (= image width) before, 305 px now (the same as for the cropped
  image).
- The name of the training cache now contains `PREPROCESS_VERSION` (`mask2`),
  so an old cache is not reused by mistake.

### All render results so far

| Run | Config | Code | Top-1 | Length errors | Other errors |
|---|---|---|---|---|---|
| `wobbly-feather-2` | baseline | first script | 93.70 % | 115 | 137 |
| `silver-fog-4` | size feature | first script | 94.80 % | 70 | 138 |
| `o8jomt0u` | baseline | repo before #13 | 94.60 % | 81 | 135 |
| `lydt7czi` | size feature | after #13 | tbd | tbd | tbd |
| `hki5v89j` | baseline | mask2 | 94.45 % | 83 | 139 |
| `56b289he` | contrast stretch | mask2 | 92.35 % | 113 | 193 |

All seed 0, render test set (4,000 images). `hki5v89j` is confirmed in W&B.
`o8jomt0u` and `56b289he` were first inferred from the order of the export and
confirmed from the checkpoint configs on 2026-11-05. `lydt7czi` was added on
2026-11-05.

> **Correction of finding 5 from 2026-10-23.** Three baseline runs with the
> same config made 115, 81 and 83 length errors: runs of one config differ by
> up to 34 length errors (and ~0.9 pp top-1). The "-39 % length errors"
> compared the size feature against the worst of them. Against the newer
> baselines it is closer to -15 %. The size feature probably helps, but how
> much is open until several seeds per config have been run.

### Contrast stretch (`contrast: stretch`, [#15](https://github.com/BluePineappleCake/lego-recognition-fhdo/pull/15))

**Why:** in greyscale a red brick is almost black.

**Change:** the grey values inside the (slightly shrunk) brick mask are
stretched to 0..255, the background is set to 128. Config:
[`configs/shape_contrast.yaml`](../configs/shape_contrast.yaml).

**Result:**

- Renders: 92.35 % vs 94.45 % for the baseline (-2.1 pp, 84 more errors).
  Both error types go up. A new frequent confusion is tile 1×2 vs roof tile
  1×2 (3069 / 85984). Hypothesis: the network recognises slopes by the shading
  of their faces, and the stretch per crop changes this shading.
- One catalog image of a red brick 2×3 (3002): the baseline predicts 3001
  (52 %, wrong). The contrast model predicts 3002 (22 %, right, but 3001 at
  21 %). All three top candidates of the contrast model are plausible bricks
  or plates; the baseline's are not.

**Decision:** keep it as an option (default `none`) and decide on real
photos. → [2026-11-05](#2026-11-05-model-files-first-real-photos-default-model):
better on the first real photos, now the default model.

### Open

- First real photo set (exploration, not the frozen test set): compare
  baseline, contrast stretch and size feature on the same photos.
  → Partly done on 2026-11-05 (baseline and contrast stretch).
- Seeds 0–3 for `shape_baseline` and `shape_size_feature` on the current code.
  The results go into this table:

| Config | Top-1 (mean ± range) | Length errors (mean ± range) |
|---|---|---|
| baseline | tbd | tbd |
| size feature | tbd | tbd |

**Speed:** since #13 (no mixed precision) one epoch takes ~8.5 s, one run
~4.5 min.

## 2026-10-23: Shape classifier v0 on renders

**Question:** how well does a small CNN, trained from scratch on renders,
recognise the 50 parts? And what kind of mistakes does it make?

**Setup:**

- Config: [`configs/shape_baseline.yaml`](../configs/shape_baseline.yaml)
- Input: greyscale crops, 96 × 96 pixels
- Model: small CNN from scratch, 4 conv blocks, 1.2 M parameters
- Training: 30 epochs, AdamW + OneCycle, label smoothing 0.1, augmentation
  (rotation, scale, light)
- Data: split by pose ([`data/splits/renders.csv`](../data/splits/renders.csv)):
  32,000 / 4,000 / 4,000 images for train / val / test, 80 test images per
  class
- Speed: about 6 s per epoch on an RTX 4080

**Result** (render test set, seed 0, one run each):

| Run (W&B) | Config | Top-1 | Top-3 | Length errors | Other errors |
|---|---|---|---|---|---|
| `wobbly-feather-2` | baseline | 93.7 % | 99.5 % | 115 | 137 |
| `silver-fog-4` | size feature | 94.8 % | 99.6 % | 70 | 138 |

**Findings:**

1. Top-3 is almost 100 %. When the model is wrong, the right part is nearly
   always among its three best guesses: the errors are confusions between
   similar parts.
2. The look-alikes we expected (round tile 4150 vs 27925, roof tiles with
   different slopes, plate/tile/jumper 1×2, brick vs Technic brick) cause
   almost no errors (0–2 each).
3. Almost half of the errors (115 of 252) are the same part type in a
   different length: 1×4 vs 1×3, 2×4 vs 2×3, 1×2 vs 1×1 …
4. Cause: cropping and resizing to 96 × 96 removes the absolute size – a 1×3
   and a 1×4 brick both fill the crop. `scripts/size_check.py` shows that the
   renders keep the true size (median size ratios 1.22 / 1.24 / 1.55 vs.
   1.24 / 1.30 / 1.58 from the geometry), so the render camera distance is
   constant.
5. Feeding the measured size as an extra input (`size_feature: true`, 5 %
   noise during training) cuts length errors by 39 % (115 → 70); all other
   errors stay the same (137 → 138). The effect appears exactly where the
   hypothesis predicts.
   **Overstated, see the
   [correction on 2026-10-29](#2026-10-29-robust-brick-mask-contrast-stretch-run-to-run-variation):**
   single runs of the same config differ by up to 34 length errors.
6. The model is underconfident (mean confidence 0.81 at 94.8 % accuracy),
   probably because of label smoothing.

**Open:**

- Repeat both configs with seeds 1 and 2 before calling the size effect
  final. → Still open, now planned as seeds 0–3 (see 2026-10-29).
- Size on real photos needs a calibration (`real_scale` = render px/mm ÷
  photo px/mm), e.g. from the grey card with a fixed camera.
- Renders show random 3D poses, real bricks lie flat: the size distribution
  on photos will differ.
- Largest remaining pair: plate 2×2 vs plate 2×2 with 2 studs (13 errors,
  same size) → try `size: 128`.
- Calibrate the confidences (temperature scaling on val) before using them to
  flag unsure bricks.

**Slides:**
[`docs/presentations/2026-11-19_progress_shape_v0.pptx`](presentations/2026-11-19_progress_shape_v0.pptx)
– first called `2026-10-23_progress_shape_v0.pptx`; slide 6 was updated on
2026-10-29 with the correction.

## How to add an entry

Put new entries at the top, directly below the code-version table in
[How to read this log](#how-to-read-this-log). Use this template:

```markdown
## YYYY-MM-DD: Short title

**Question:** What did we want to find out, and why?

**Setup:** config, code version (PR), seeds, data (renders or real photos),
W&B run ids

**Result:** a table with the numbers; say on which data

**Conclusion:** what we learned or decided, and how sure we are

**Open:** what comes next
```

Then update [Where we stand](#where-we-stand). Never delete or quietly change
old results: add a correction instead.
