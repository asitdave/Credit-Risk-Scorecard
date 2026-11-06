"""Download the Taiwan 'Default of Credit Card Clients' dataset (Yeh & Lien 2009, CC BY 4.0
on UCI / OpenML id 42477) and verify it before anything else touches it.

Checks: 30,000 rows, 25 expected columns, 6,636 defaults, and a SHA-256 over a canonical
CSV rendering of the data (so the check is independent of which mirror served the file).

    python -m src.download_data            # download if missing, then verify
    python -m src.download_data --force    # re-download
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import zipfile
from datetime import datetime, timezone

import pandas as pd
import requests

from src.config import DATA_RAW, RAW_CSV, TARGET

SOURCES = [
    ("openml_arff", "https://openml.org/data/v1/download/21854402/default-of-credit-card-clients.arff"),
    ("uci_zip", "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"),
]

COLUMNS = (
    ["ID", "LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE"]
    + ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
    + [f"BILL_AMT{i}" for i in range(1, 7)]
    + [f"PAY_AMT{i}" for i in range(1, 7)]
    + [TARGET]
)
EXPECTED_ROWS = 30_000
EXPECTED_DEFAULTS = 6_636
EXPECTED_SHA256 = "f6c131c25f5ea6716c1439d986550832a5ba1ed218fbbfc3013bb92bb78dcee2"
PROVENANCE = DATA_RAW / "provenance.json"


def canonical_sha256(df: pd.DataFrame) -> str:
    """Hash of the data as int64 CSV in the canonical column order."""
    payload = df[COLUMNS].astype("int64").to_csv(index=False).encode()
    return hashlib.sha256(payload).hexdigest()


def _parse_arff(raw: bytes) -> pd.DataFrame:
    text = raw.decode("utf-8")
    body = text[text.upper().index("@DATA") + len("@DATA"):]
    return pd.read_csv(io.StringIO(body), header=None, names=COLUMNS, comment="%")


def _parse_uci_zip(raw: bytes) -> pd.DataFrame:
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        name = next(n for n in zf.namelist() if n.endswith(".xls"))
        df = pd.read_excel(zf.open(name), header=1, engine="xlrd")
    return df.rename(columns={"default payment next month": TARGET})[COLUMNS]


PARSERS = {"openml_arff": _parse_arff, "uci_zip": _parse_uci_zip}


def verify(df: pd.DataFrame) -> str:
    assert list(df.columns) == COLUMNS, f"unexpected columns: {list(df.columns)}"
    assert len(df) == EXPECTED_ROWS, f"expected {EXPECTED_ROWS} rows, got {len(df)}"
    n_def = int(df[TARGET].sum())
    assert n_def == EXPECTED_DEFAULTS, f"expected {EXPECTED_DEFAULTS} defaults, got {n_def}"
    digest = canonical_sha256(df)
    if EXPECTED_SHA256 != "__FILL__":
        assert digest == EXPECTED_SHA256, f"checksum mismatch: {digest}"
    return digest


def download(force: bool = False) -> pd.DataFrame:
    if RAW_CSV.exists() and not force:
        df = pd.read_csv(RAW_CSV)
        verify(df)
        return df
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    errors = []
    for name, url in SOURCES:
        try:
            resp = requests.get(url, timeout=120)
            resp.raise_for_status()
            df = PARSERS[name](resp.content).astype("int64")
            digest = verify(df)
        except Exception as exc:  # try the next mirror
            errors.append(f"{name}: {exc}")
            continue
        df.to_csv(RAW_CSV, index=False)
        PROVENANCE.write_text(json.dumps({
            "source": name, "url": url, "downloaded_utc": datetime.now(timezone.utc).isoformat(),
            "file_sha256": hashlib.sha256(resp.content).hexdigest(), "canonical_sha256": digest,
            "rows": len(df), "defaults": int(df[TARGET].sum()),
        }, indent=2))
        print(f"downloaded from {name}: {len(df):,} rows, sha256={digest}")
        return df
    raise RuntimeError("all sources failed:\n" + "\n".join(errors))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    df = download(force=ap.parse_args().force)
    print(f"verified: {len(df):,} rows, default rate {df[TARGET].mean():.4f}")
