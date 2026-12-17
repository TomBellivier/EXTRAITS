"""Out-of-fold keypoints of the pose ensemble: what the validity classifiers learn from.

`extraits process` feeds the classifiers with PREDICTED keypoints, including the ones
the model places on hidden parts (a hind wing under the elytra still gets a position).
Classifiers trained on the annotated keypoints never see such points (an invisible
point is simply absent from an annotation) and transfer poorly. They are therefore
trained on predicted keypoints, and to be honest these must come from a model that did
not see the image: the test-fold predictions of the cross-validated members of the
ensemble,

    <models>/pose/ensemble.json                        members (one run per fold)
    <workspace>/runs/<member>/predictions/test_fold<k>.parquet

Each annotated image is predicted once, by the member trained without it. Members
without test predictions (a model fitted on all the images) are ignored.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from extraits import workspace
from extraits.kp_infos import KEYPOINT_NAMES

ENSEMBLE_NAME = "ensemble.json"


def image_key(group: pd.Series, image_name: pd.Series) -> pd.Series:
    """'<order>/<file name without extension>': the image id of the pose framework."""
    stem = image_name.astype(str).str.rsplit("/", n=1).str[-1].str.rsplit(".", n=1).str[0]
    return group.astype(str).str.lower() + "/" + stem


def oof_keypoints(models_dir: str | Path, workspace_dir: str | Path) -> pd.DataFrame:
    """One row per annotated image: `key` plus `<point>_x`, `<point>_y`, `<point>_conf`.

    Raises SystemExit with the way out when the runs of the ensemble are not available.
    """
    card = Path(models_dir) / workspace.POSE_SUBDIR / ENSEMBLE_NAME
    if not card.is_file():
        raise SystemExit(
            f"No ensemble description at {card}: the out-of-fold keypoints come from the "
            "cross-validation runs of the pose ensemble (`extraits train pose`). Without "
            "them, train on the annotated keypoints: --keypoints annotated.")
    members = json.loads(card.read_text())["members"]
    runs = Path(workspace_dir) / "runs"
    frames = []
    for member in members:
        files = sorted((runs / member / "predictions").glob("test_fold*.parquet"))
        frames.extend(pd.read_parquet(f) for f in files)
    if not frames:
        raise SystemExit(
            f"None of the {len(members)} members of {card} has test predictions under "
            f"{runs}/<member>/predictions/. Train the pose ensemble in this workspace, or "
            "use --keypoints annotated.")
    pred = pd.concat(frames, ignore_index=True)
    # Single-instance images: keep the best detection of each image.
    pred = (pred.sort_values("bbox_score", ascending=False)
                .drop_duplicates("image_id").reset_index(drop=True))

    n = len(KEYPOINT_NAMES)
    xy = np.stack(pred["kpts_xy"].to_numpy()).reshape(len(pred), -1, 2)[:, :n]
    conf = np.stack(pred["kpts_score"].to_numpy())[:, :n]
    columns = {"key": pred["image_id"].str.lower().to_numpy()}
    for i, point in enumerate(KEYPOINT_NAMES):
        columns[f"{point}_x"] = xy[:, i, 0]
        columns[f"{point}_y"] = xy[:, i, 1]
        columns[f"{point}_conf"] = conf[:, i]
    return pd.DataFrame(columns)


def use_predicted_keypoints(frame: pd.DataFrame, x_columns: dict, y_columns: dict,
                            predicted: pd.DataFrame) -> pd.DataFrame:
    """`frame` (annotation table) with its keypoint coordinates replaced by `predicted`.

    Images without an out-of-fold prediction (not in the pose training set, or no
    specimen detected) are left out: they have no honest predicted geometry.
    """
    keys = image_key(frame["group"], frame["image_name"]).str.lower()
    found = keys.isin(set(predicted["key"]))
    missing = int((~found).sum())
    if missing:
        print(f"{missing} labelled image(s) without an out-of-fold prediction left out "
              f"({int(found.sum())} kept)")
    frame = frame.loc[found].reset_index(drop=True)
    rows = predicted.set_index("key").loc[keys[found].to_numpy()]
    for point, column in x_columns.items():
        frame[column] = rows[f"{point}_x"].to_numpy()
    for point, column in y_columns.items():
        frame[column] = rows[f"{point}_y"].to_numpy()
    return frame
