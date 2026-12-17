"""Worked example of the manuscript (Section 4): elytra of held-out Hawaiian beetles.

EXTRAITS is run on the images of the Imageomics Hawaii-beetles dataset that were never
annotated (hence never used for training), and its fore-wing measurements are compared
with the elytra measurements of the dataset, made by hand with TORAS.

Correspondence of the definitions (checked by `defcheck` on the annotated images):
    elytral length  <->  mean of the left and right fore wing lengths
    elytral width   <->  sum of the left and right fore wing widths

Scale: the individual images are crops, without resizing, of group images whose 1 cm
scale bar was annotated by the dataset authors (`coords_scalebar`). As for the Hawaiian
images used for training (hawaii_beetles_scalebar.ipynb), `prepare` draws that scale
on each crop as a 2 mm scale bar (1 mm when 2 mm does not fit), so that the whole
pipeline runs, scale reading included. Left out: specimens whose group image has no
scale bar (`cm_scalebar` = 0), and crops sharing their specimen (photographed twice)
or their group photograph with an annotated image.

Run from the workspace (or with $EXTRAITS_WORKSPACE set):

    python examples/hawaii_worked_example.py prepare [--limit N]   # images + scale bars
    extraits process -i worked_example/hawaii_heldout_scalebar \
        -o results/worked_example/hawaii_heldout.csv --scale auto --group coleoptera
    python examples/hawaii_worked_example.py analyse
    python examples/hawaii_worked_example.py defcheck              # needs the annotation table

`analyse` reports the agreement twice: with the scale read by EXTRAITS (the full
pipeline) and with the reference scale (keypoints only). Images go to
<workspace>/worked_example/hawaii_heldout[_scalebar]/, outputs to
<workspace>/results/worked_example/. `defcheck` needs the (private) annotation table;
`prepare` and `analyse` only need the public dataset.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from extraits import workspace
from extraits.kp_infos import MEAS_TO_KP

REPO_ID = "imageomics/Hawaii-beetles"
ANNOTATION_CSV = workspace.annotation_table()
IMAGE_DIR = workspace.workspace_dir() / "worked_example" / "hawaii_heldout"
SCALEBAR_DIR = workspace.workspace_dir() / "worked_example" / "hawaii_heldout_scalebar"
OUT_DIR = workspace.results_dir() / "worked_example"
REFERENCE_CSV = OUT_DIR / "hawaii_reference.csv"
PIPELINE_CSV = OUT_DIR / "hawaii_heldout.csv"

# IMG_0093_specimen_1_MECKON_NEON.BET.D20.000001.png -> group image, position, individualID
NAME_PATTERN = re.compile(r"^(IMG_\d+)_specimen_(\d+)_[A-Z]+_(.+)\.png$")

# (trait, EXTRAITS columns, how they are combined, reference column in cm)
TRAITS = [
    ("Elytral length", ["left fore wing length", "right fore wing length"], "mean",
     "cm_elytra_max_length"),
    ("Elytral width", ["left fore wing width", "right fore wing width"], "sum",
     "cm_elytra_max_width"),
]


def image_key(names: pd.Series) -> pd.Series:
    parts = names.str.extract(NAME_PATTERN)
    return parts[0] + "|" + parts[1] + "|" + parts[2]


def load_reference() -> pd.DataFrame:
    from huggingface_hub import hf_hub_download

    ref = pd.read_csv(hf_hub_download(REPO_ID, "trait_annotations.csv", repo_type="dataset"))
    group_image = ref.groupImageFilePath.str.extract(r"([^/]+)\.png$")[0]
    ref["key"] = group_image + "|" + ref.BeetlePosition.astype(str) + "|" + ref.individualID
    # cm_scalebar = 0: no scale bar on the group image, no scale.
    ref["px_per_mm"] = (ref.px_scalebar / (10.0 * ref.cm_scalebar)).where(ref.cm_scalebar > 0)
    return ref


def annotated_hawaii() -> pd.DataFrame:
    ann = pd.read_csv(ANNOTATION_CSV, low_memory=False)
    ann = ann[(ann.group == "coleoptera") & ann.image_name.str.match(NAME_PATTERN)].copy()
    ann["key"] = image_key(ann.image_name)
    return ann


def polyline_length(frame: pd.DataFrame, measure: str) -> pd.Series:
    kps = MEAS_TO_KP[measure]
    total = 0.0
    for p, q in zip(kps[:-1], kps[1:]):
        total = total + np.hypot(frame[f"{p}_x"] - frame[f"{q}_x"],
                                 frame[f"{p}_y"] - frame[f"{q}_y"])
    return total


def combine(frame: pd.DataFrame, columns: list[str], how: str) -> pd.Series:
    values = frame[columns]
    return values.mean(axis=1) if how == "mean" else values.sum(axis=1, min_count=len(columns))


def agreement(pred: pd.Series, ref: pd.Series) -> dict:
    ok = pred.notna() & ref.notna() & (pred > 0) & (ref > 0)
    pred, ref = pred[ok], ref[ok]
    rel = (pred - ref).abs() / ref
    return {
        "N": int(ok.sum()),
        "MAE (mm)": float((pred - ref).abs().mean()),
        "median relative error (%)": float(100 * rel.median()),
        "Pearson r": float(np.corrcoef(pred, ref)[0, 1]) if ok.sum() > 2 else np.nan,
        "bias (mm)": float((pred - ref).mean()),
    }


def draw_scale_bar(img_bgr: np.ndarray, px_per_mm: float) -> tuple[np.ndarray, int] | None:
    """The scale bar of hawaii_beetles_scalebar.ipynb (the one of the training images):
    black bar and "<n> mm" label in the bottom-left corner, sizes relative to the image.

    2 mm, or 1 mm when 2 mm does not fit (never a truncated bar, whose label would lie).
    Returns (image, bar length in mm), or None if even 1 mm does not fit.
    """
    import cv2

    out = img_bgr.copy()
    h, w = out.shape[:2]
    bar_thick = max(2, int(round(h * 0.008)))
    margin = max(8, int(round(min(h, w) * 0.04)))
    length_mm = next((mm for mm in (2, 1) if margin + px_per_mm * mm <= w - margin), None)
    if length_mm is None:
        return None
    label = f"{length_mm} mm"
    font, font_thick = cv2.FONT_HERSHEY_SIMPLEX, max(1, bar_thick // 2)
    target_font_h = max(20, int(round(h * 0.04)))
    font_scale = next((fs / 10 for fs in range(3, 50)
                       if cv2.getTextSize(label, font, fs / 10, font_thick)[0][1] >= target_font_h),
                      0.1)
    (_, text_h), baseline = cv2.getTextSize(label, font, font_scale, font_thick)
    x1 = margin
    x2 = x1 + int(round(px_per_mm * length_mm))
    y = h - margin - text_h - baseline - bar_thick - margin // 2
    cv2.rectangle(out, (x1, y), (x2, y + bar_thick), (0, 0, 0), -1)
    cv2.putText(out, label, (x1, y + bar_thick + baseline + text_h), font, font_scale,
                (0, 0, 0), font_thick, cv2.LINE_AA)
    return out, length_mm


# --------------------------------------------------------------------------- #
def cmd_defcheck(_args) -> None:
    """Annotated keypoints vs reference, in pixels: do the definitions match?"""
    ref = load_reference()
    ann = annotated_hawaii()
    measures = [m for _, columns, _, _ in TRAITS for m in columns]
    measures += ["abdomen length", "abdomen width", "thorax width"]
    ann = pd.concat([ann, pd.DataFrame({m: polyline_length(ann, m) for m in measures})], axis=1)
    joined = ann.merge(ref, on="key")
    candidates = [
        ("fore wing length, mean L/R", combine(joined, TRAITS[0][1], "mean"), "px_elytra_max_length"),
        ("abdomen length", joined["abdomen length"], "px_elytra_max_length"),
        ("fore wing width, sum L+R", combine(joined, TRAITS[1][1], "sum"), "px_elytra_max_width"),
        ("abdomen width", joined["abdomen width"], "px_elytra_max_width"),
        ("thorax width", joined["thorax width"], "px_basal_pronotum_width"),
    ]
    rows = []
    for name, values, ref_col in candidates:
        ok = values.notna() & (values > 0) & (joined[ref_col] > 0)
        ratio = values[ok] / joined.loc[ok, ref_col]
        rows.append({"EXTRAITS measurement": name, "reference": ref_col, "N": int(ok.sum()),
                     "median ratio": ratio.median(),
                     "Pearson r": np.corrcoef(values[ok], joined.loc[ok, ref_col])[0, 1],
                     "median |ratio - 1|": (ratio - 1).abs().median()})
    print(f"annotated Hawaii images: {len(ann)}, matched to the reference: {len(joined)}")
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print(f"held-out individuals (never annotated): {len(set(ref.key) - set(ann.key))}")


def cmd_prepare(args) -> None:
    """Download the held-out individual images, draw their scale bar, write the
    reference table."""
    import cv2
    from huggingface_hub import HfApi, hf_hub_download

    ref = load_reference()
    annotated = annotated_hawaii().key.str.split("|", expand=True)
    files = [f for f in HfApi().list_repo_files(REPO_ID, repo_type="dataset")
             if f.startswith("individual_specimens/") and f.endswith(".png")]
    names = pd.Series([Path(f).name for f in files])
    table = pd.DataFrame({"repo_path": files, "image_name": names, "key": image_key(names)})
    table = table[table.key.notna()]
    parts = table.key.str.split("|", expand=True)
    # Held out = nothing in common with the training images: neither the specimen (some
    # were photographed twice, on two group images) nor the group photograph.
    seen = parts[2].isin(set(annotated[2])) | parts[0].isin(set(annotated[0]))
    print(f"{int(seen.sum())} crops left out: specimen or group photograph used for training")
    table = table[~seen]
    table = table.merge(ref[["key", "px_per_mm", "cm_elytra_max_length", "cm_elytra_max_width"]],
                        on="key")
    no_scale = int(table.px_per_mm.isna().sum())
    table = table[table.px_per_mm.notna()].sort_values("image_name")
    if args.limit:
        table = table.head(args.limit)

    for folder in (IMAGE_DIR, SCALEBAR_DIR, OUT_DIR):
        folder.mkdir(parents=True, exist_ok=True)
    drawn = []
    for i, row in enumerate(table.itertuples(), 1):
        target = IMAGE_DIR / row.image_name
        if not target.exists():
            local = hf_hub_download(REPO_ID, row.repo_path, repo_type="dataset")
            target.write_bytes(Path(local).read_bytes())
        result = draw_scale_bar(cv2.imread(str(target)), row.px_per_mm)
        if result is not None:
            cv2.imwrite(str(SCALEBAR_DIR / row.image_name), result[0])
        drawn.append(result[1] if result is not None else np.nan)
        if i % 50 == 0:
            print(f"{i}/{len(table)} images")
    table["scale_bar_mm"] = drawn
    # The folder `extraits process` reads holds exactly this selection (an earlier run may
    # have drawn more); the downloads in IMAGE_DIR are kept.
    for stale in set(p.name for p in SCALEBAR_DIR.glob("*.png")) - set(table.image_name):
        (SCALEBAR_DIR / stale).unlink()
    table.drop(columns="repo_path").to_csv(REFERENCE_CSV, index=False)
    print(f"{len(table)} held-out images in {IMAGE_DIR} ({no_scale} left out: no scale bar on "
          f"their group image)\n{int(table.scale_bar_mm.notna().sum())} with a scale bar in "
          f"{SCALEBAR_DIR} ({int((table.scale_bar_mm == 1).sum())} at 1 mm, "
          f"{int(table.scale_bar_mm.isna().sum())} too narrow)\nreference table: {REFERENCE_CSV}")


def cmd_analyse(args) -> None:
    """Agreement statistics, output excerpt and Figure 6."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = pd.read_csv(args.results)
    ref = pd.read_csv(REFERENCE_CSV)
    data = out.merge(ref, on="image_name")
    print(f"pipeline rows: {len(out)}, matched to the reference: {len(data)}")

    # Scale read by EXTRAITS against the scale drawn on the image.
    read = data["scale_px_per_mm"] if "scale_px_per_mm" in data else pd.Series(np.nan, data.index)
    rel = (read / data.px_per_mm - 1).abs()
    print(f"scale read on {int(read.notna().sum())}/{len(data)} images; within 2%: "
          f"{int((rel <= 0.02).sum())}, within 5%: {int((rel <= 0.05).sum())}, "
          f"median relative error {100 * rel.median():.2f}%")
    if "scale_method" in data:
        print("scale methods:", data["scale_method"].value_counts(dropna=False).to_dict())

    rows, points = [], {}
    for scale_label, px_per_mm in (("EXTRAITS", read), ("reference", data.px_per_mm)):
        for trait, columns, how, ref_col in TRAITS:
            px = data[[c + " [px]" for c in columns]]
            valid = data[[c + " [valid_pred]" for c in columns]]
            reference = 10.0 * data[ref_col]
            for label, kept in (("unfiltered", px), ("filtered", px.where(valid.to_numpy() == 1))):
                if how == "sum":   # a width is only defined when both elytra are kept
                    pred_px = kept.sum(axis=1, min_count=len(columns))
                else:
                    pred_px = kept.mean(axis=1)
                pred = pred_px / px_per_mm
                rows.append({"scale": scale_label, "trait": trait, "filter": label,
                             **agreement(pred, reference)})
                points[(scale_label, trait, label)] = (reference, pred)

    stats = pd.DataFrame(rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stats.to_csv(OUT_DIR / "agreement.csv", index=False)
    print(stats.round(3).to_string(index=False))

    excerpt_cols = ["image_name", "left fore wing length [px]", "right fore wing length [px]",
                    "left fore wing length [valid_pred]", "right fore wing length [valid_pred]",
                    "overall_pose_confidence"]
    print("\nOutput excerpt:")
    print(out[[c for c in excerpt_cols if c in out.columns]].head(5).round(3).to_string(index=False))

    # Figure 6: (a) EXTRAITS vs reference, (b) Bland-Altman, filtered measurements, scale
    # read by EXTRAITS (the paper version: paper/scripts/figure6_hawaii.py).
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(10, 4.5))
    colors = {"Elytral length": "#1f77b4", "Elytral width": "#d62728"}
    lim = 0.0
    for trait, _, _, _ in TRAITS:
        ref_mm, pred_mm = points[("EXTRAITS", trait, "filtered")]
        ok = ref_mm.notna() & pred_mm.notna()
        ref_mm, pred_mm = ref_mm[ok], pred_mm[ok]
        ax_a.scatter(ref_mm, pred_mm, s=10, alpha=0.6, color=colors[trait], label=trait)
        lim = max(lim, ref_mm.max(), pred_mm.max())
        mean, diff = (ref_mm + pred_mm) / 2, pred_mm - ref_mm
        bias, sd = diff.mean(), diff.std()
        ax_b.scatter(mean, diff, s=10, alpha=0.6, color=colors[trait], label=trait)
        for y, style in ((bias, "-"), (bias - 1.96 * sd, "--"), (bias + 1.96 * sd, "--")):
            ax_b.axhline(y, color=colors[trait], linestyle=style, linewidth=1)
    ax_a.plot([0, lim * 1.05], [0, lim * 1.05], color="black", linewidth=1)
    ax_a.set(xlabel="Reference (mm)", ylabel="EXTRAITS (mm)", title="(a)")
    ax_b.axhline(0, color="grey", linewidth=0.5)
    ax_b.set(xlabel="Mean of EXTRAITS and reference (mm)",
             ylabel="EXTRAITS - reference (mm)", title="(b)")
    ax_a.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "figure6_hawaii.png", dpi=300)
    print(f"\nwritten: {OUT_DIR / 'agreement.csv'}, {OUT_DIR / 'figure6_hawaii.png'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("defcheck", help="check the definitions on the annotated images")
    prepare = sub.add_parser("prepare", help="download the held-out images, draw their scale bar")
    prepare.add_argument("--limit", type=int, default=None, help="first N images only")
    analyse = sub.add_parser("analyse", help="statistics and Figure 6")
    analyse.add_argument("--results", type=Path, default=PIPELINE_CSV)
    args = parser.parse_args()
    {"defcheck": cmd_defcheck, "prepare": cmd_prepare, "analyse": cmd_analyse}[args.command](args)


if __name__ == "__main__":
    main()
