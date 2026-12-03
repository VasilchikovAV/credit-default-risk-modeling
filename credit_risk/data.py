"""Data integrity and the original group-stratified split."""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from .features import RAW_FEATURES, canonical_columns
from .utils import sha256

DATA_URL = "https://archive.ics.uci.edu/static/public/350/data.csv"
DATA_SHA256 = "45bcf4df62ff2e237a74eb155cabfb4bbbc171219a0637daef44fdad07503dd0"


def load_dataset(path):
    if sha256(path) != DATA_SHA256:
        raise ValueError("Unexpected UCI file hash; check the dataset source and version")
    frame = canonical_columns(pd.read_csv(Path(path)))
    if len(frame) != 30000 or not frame["ID"].is_unique:
        raise ValueError("Expected 30000 observations with unique IDs")
    if set(frame["DEFAULT"].unique()) != {0, 1}:
        raise ValueError("DEFAULT must contain both binary classes")
    return frame


def make_split(frame, seed=42):
    keys = pd.util.hash_pandas_object(frame[RAW_FEATURES], index=False)
    groups = pd.DataFrame({"group": keys, "y": frame["DEFAULT"]}).groupby("group")["y"].max()
    train, rest = train_test_split(
        groups.index, test_size=0.40, random_state=seed, stratify=groups,
    )
    validation, rest = train_test_split(
        rest, test_size=0.625, random_state=seed + 1, stratify=groups.loc[rest],
    )
    calibration, test = train_test_split(
        rest, test_size=0.60, random_state=seed + 2, stratify=groups.loc[rest],
    )
    parts = {
        name: frame.index[keys.isin(group_ids)]
        for name, group_ids in [
            ("train", train), ("validation", validation),
            ("calibration", calibration), ("test", test),
        ]
    }
    group_sets = {name: set(keys.loc[index]) for name, index in parts.items()}
    names = list(group_sets)
    for i, name in enumerate(names):
        for other in names[i + 1:]:
            if group_sets[name] & group_sets[other]:
                raise AssertionError("Input groups overlap across splits")
    if sum(map(len, parts.values())) != len(frame):
        raise AssertionError("Split does not cover the dataset")
    return parts, keys

