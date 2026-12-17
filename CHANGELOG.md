# Changelog

All notable changes to EXTRAITS. The format follows
[Keep a Changelog](https://keepachangelog.com); versions follow
[Semantic Versioning](https://semver.org).

## [Unreleased]

## [0.2.0] - 2026-12-17

### Changed
- Models v0.2.0 (Hugging Face Hub, pinned in `src/extraits/models.yaml`): the pose
  ensemble of v0.1.0, the validity classifiers retrained on predicted keypoints (see
  below), and no scale-bar detector any more.
- Scale bar: the bar is found by analysing the image rows and columns (a long, thin,
  straight band of uniform colour, horizontal or vertical), without any trained
  model, and is kept only if its label holds a value with a unit, little else, and the
  same value on two OCR reads. On a visual check of 300 museum images, bars were read
  on 80 of the 96 images bearing one (21 before), 56 of 69 on bee images (4 before),
  all with the right value, and none was found on the 121 images bearing a ruler.
  The models folder and `extraits download-models` no longer have a `scale_bar/`
  component.
- `extraits train validity` trains the classifiers on the keypoints predicted by the
  pose ensemble (out-of-fold predictions of each member, `--keypoints predicted`, the
  new default; `validity.keypoints` in run files). Classifiers trained on annotated
  keypoints kept 37% invalid measurements among those they accepted on predicted
  keypoints, against 11% now. `--keypoints annotated` restores the old behaviour.
  The released validity models are retrained accordingly (models v0.2.0).
- Hawaii worked example (`examples/hawaii_worked_example.py`): a 2 mm scale bar is
  drawn on each crop from the dataset's scale, the whole pipeline runs with
  `--scale auto`, and crops whose specimen or group photograph was used for training
  are excluded (816 images).

### Fixed
- Ruler: the confidence threshold (`RULER_CONF_THRESHOLD`) is raised from 0.03 to 0.05,
  the value maximising Youden's J on 157 annotated ruler images and 346 images without a
  ruler (`paper/scripts/ruler_threshold.py`). Periodic textures such as elytral striae
  were read as rulers just above the old threshold.
- Ruler: the period was sometimes taken at the second harmonic of the graduations
  (half the true spacing, scale off by a factor of two). A peak at half the dominant
  frequency, at least half as high, is now taken as the fundamental.
- Scale bar: a label read without a unit is now rejected (the ruler is then tried)
  instead of being assumed to be in micrometres. Bare numbers were misreads ('3 3',
  catalogue numbers) giving absurd scales: on 22,178 museum images, 116 bar reads had no
  unit, including 107 of the 122 with implausible values (< 5 or > 1,000 px/mm).

## [0.1.0] - 2026-11-22

First public version.

### Added
- `extraits process`: 42 keypoints by an ensemble of 5 YOLO-pose models, 27
  measurements in pixels and millimetres, scale from a scale bar (row and column analysis + EasyOCR) or a
  ruler (Fourier analysis), per-measurement validity classifiers, confidences, one CSV
  row per image; local folders or Hugging Face datasets.
- `extraits analyze`: figures and summary of a results CSV, real errors against an
  annotation table.
- `extraits download-models`: official models from the Hugging Face Hub, pinned
  revision, checksums verified (models v0.1.0).
- `extraits finetune`: fine-tune the pose ensemble on your own images (Label Studio
  exports or CSV), or estimate the gain first (`--evaluate`).
- `extraits train pose` / `extraits train validity`, `extraits report`, and
  `extraits pose <verb>` for every step of the training framework.
- `extraits annotate`: Label Studio launcher and import of external exports,
  conversion to CSV, measurement-validation desktop app, merged annotation table and
  its checks.
- `extraits run`: the whole chain from one settings file.
- Workspace folder for every data and model (`--workspace`, `EXTRAITS_WORKSPACE`).
- Docker images (CPU and CUDA), GitHub Actions (tests, images on GHCR).
- `research/`: the approaches and comparisons of the paper.
