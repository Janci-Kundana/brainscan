"""Unit tests verifying cross-class cleaned Kaggle splits and hashes."""

from __future__ import annotations

from typing import cast

import pandas as pd
import pytest

from src.data.splitting import assert_no_group_overlap
from src.utils.config import get_project_root
from src.utils.io import read_json, sha256_file


def _clean_artifacts():
    root = get_project_root()
    manifest_path = root / "data/manifests/dataset_manifest.csv"
    hashes_path = root / "data/manifests/splits_kaggle_clean_hashes.json"
    removed_path = root / "data/manifests/kaggle_cross_class_removed.csv"
    if not manifest_path.exists() or not hashes_path.exists() or not removed_path.exists():
        pytest.skip("Clean Kaggle split manifests not generated yet.")
    manifest = pd.read_csv(manifest_path, dtype={"patient_id": str})
    hashes = read_json(hashes_path)
    removed = pd.read_csv(removed_path)
    return root, manifest, hashes, removed


def test_kaggle_clean_split_hashes_match() -> None:
    root, _, hashes, _ = _clean_artifacts()
    assert set(hashes.keys()) == {
        "splits_kaggle_grouped_clean.csv",
        "splits_kaggle_official_clean_nocc.csv",
    }
    for fname, expected_sha in hashes.items():
        fp = root / "data/manifests" / fname
        assert fp.exists(), f"Missing clean Kaggle split file: {fp}"
        assert sha256_file(fp) == expected_sha


@pytest.mark.parametrize(
    "fname,expected_rows",
    [
        ("splits_kaggle_grouped_clean.csv", 7187),
        ("splits_kaggle_official_clean_nocc.csv", 6481),
    ],
)
def test_kaggle_clean_splits_have_zero_overlap_and_no_removed_ids(fname: str, expected_rows: int) -> None:
    root, manifest, _, removed = _clean_artifacts()
    sp = pd.read_csv(root / "data/manifests" / fname)
    assert len(sp) == expected_rows
    assert len(removed) == 13

    removed_ids = set(removed["image_id"].astype(str).tolist())
    assert set(sp["image_id"].astype(str).tolist()).isdisjoint(removed_ids)

    kag = cast(pd.DataFrame, manifest.loc[manifest["dataset"] == "kaggle", ["image_id", "label", "group_id"]])
    merged = sp.merge(kag, on="image_id", how="left")
    assert bool(merged["label"].notna().all())
    assert_no_group_overlap(merged, split_col="split", group_col="group_id")

    for split_name in ("train", "val", "test"):
        part = cast(pd.DataFrame, merged.loc[merged["split"] == split_name])
        assert len(part) > 0
        assert int(cast(pd.Series, part["label"]).nunique()) == 4
