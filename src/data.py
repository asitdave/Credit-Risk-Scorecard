"""One entry point for every notebook: raw -> validated -> cleaned -> features -> split."""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import SEED, TARGET, TEST_SIZE, VALID_SIZE
from src.data_validation import clean, validate
from src.download_data import download
from src.features import add_features


@dataclass
class Splits:
    train: pd.DataFrame
    valid: pd.DataFrame
    test: pd.DataFrame

    def summary(self) -> dict:
        return {name: {"n": len(d), "defaults": int(d[TARGET].sum()), "default_rate": round(float(d[TARGET].mean()), 4)}
                for name, d in [("train", self.train), ("validation", self.valid), ("test", self.test)]}


def load_model_frame() -> pd.DataFrame:
    raw = download()
    validate(raw)
    return add_features(clean(raw))


def make_splits(df: pd.DataFrame, seed: int = SEED) -> Splits:
    """Stratified 60/20/20. The data has no application date, so the split is random, not out-of-time."""
    rest, test = train_test_split(df, test_size=TEST_SIZE, stratify=df[TARGET], random_state=seed)
    train, valid = train_test_split(rest, test_size=VALID_SIZE / (1 - TEST_SIZE), stratify=rest[TARGET],
                                    random_state=seed)
    return Splits(train.reset_index(drop=True), valid.reset_index(drop=True), test.reset_index(drop=True))
