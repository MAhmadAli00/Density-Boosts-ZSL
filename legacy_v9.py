#!/usr/bin/env python3
""" 
DB-ZSL V9 FINAL EXPERIMENT EXECUTOR (SERVER) - DOUBLE-AUDITED
============================================

Purpose
-------
A reproducible end-to-end experimental executor for the CICMalDroid2020
470-feature dataset. It combines:
  1. Raw-data integrity and feature/duplicate audits (no global row deletion).
  2. Six malware-only 2-seen/2-unseen strict-ZSL partitions.
  3. Four Benign-aware 3-seen/2-unseen partitions.
  4. A matched 2x2 SMOTE x Density-Augmentation factorial ablation.
  5. SDBT training with matched cosine and SCST inference rules.
  6. Linear ZSL baselines: Ridge-projection, ESZSL, DEVISE, SJE and ALE.
  7. Per-class metrics, confusion matrices, predictions, OOD metrics,
     split/seed summaries, paired comparisons and integrity manifests.

IMPORTANT SCIENTIFIC STATUS
---------------------------
The built-in 10-dimensional V7/V8 prototypes are historical and unvalidated.
They are included only to reproduce and extend the existing exploratory
candidate. Results produced with them MUST NOT be described as an independently
validated semantic representation or as confirmatory results.

For a reviewed prototype file, supply --prototype-csv and
--confirm-prototype-review. The script checks that evidence metadata is filled
and marked APPROVED; it cannot independently authenticate the cited sources or
replace domain-expert review.

The original V7/V8 unseen-class test outcomes have already been inspected.
Re-running the same dataset and class partitions estimates reproducibility and
sensitivity; it does NOT create a new independent confirmatory test set.

Leakage controls
----------------
- No global label-aware cleaning is applied before class partitioning.
- Within each split, conflicting and repeated feature vectors are curated
  using SEEN rows and SEEN labels only.
- Unseen rows are preserved unchanged for final prediction/evaluation.
- Scaler statistics, SMOTE, density estimation, model fitting, early stopping
  and SCST weights use seen-training/seen-validation information only.
- Unseen labels are used only after prediction to calculate test metrics.
- Cross seen/unseen identical-feature matches are audited and reported; they
  are not used to modify training data or model selection.

Recommended execution
--------------------
1) Audit:
   python DBZSL_V9_Final_Server_VERIFIED.py --csv DATA.csv --mode audit
2) Pilot (one split, one seed; requires TensorFlow):
   python DBZSL_V9_Final_Server_VERIFIED.py --csv DATA.csv --mode pilot \
       --task primary --allow-historical-prototypes
3) Full suite (six primary + four Benign-aware partitions, five seeds):
   python DBZSL_V9_Final_Server_VERIFIED.py --csv DATA.csv --mode full \
       --task both --allow-historical-prototypes

Use the exact original CSV whose SHA-256 is recorded below.
"""
from __future__ import annotations

# Set deterministic environment flags before importing TensorFlow.
import os
os.environ.setdefault("TF_DETERMINISTIC_OPS", "1")
os.environ.setdefault("TF_CUDNN_DETERMINISTIC", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import argparse
import gc
import hashlib
import itertools
import json
import platform
import random
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import t as student_t, wilcoxon
from threadpoolctl import threadpool_limits
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

try:
    from imblearn.over_sampling import SMOTE
except Exception:
    SMOTE = None

try:
    import tensorflow as tf
except Exception:
    tf = None


# =============================================================================
# 1. LOCKED DATASET AND EXPERIMENT CONFIGURATION
# =============================================================================

EXPECTED_SHA256 = "f345df28987fe6e3fb54cc711317dd1057a249b71ceb55f9a16cfadaee23f59d"
EXPECTED_SHAPE = (11598, 471)
EXPECTED_RAW_COUNTS = {1: 1253, 2: 2100, 3: 3904, 4: 2546, 5: 1795}
CLASS_NAMES = {
    1: "Adware",
    2: "Banking",
    3: "SMS_Malware",
    4: "Riskware",
    5: "Benign",
}
MALWARE_IDS = [1, 2, 3, 4]
ALL_CLASS_IDS = [1, 2, 3, 4, 5]
SEEDS = [42, 43, 44, 45, 46]

ATTRIBUTE_NAMES_V7V8 = [
    "displays_ads",
    "revenue_focused",
    "user_tracking",
    "network_heavy",
    "encryption",
    "file_modification",
    "privilege_escalation",
    "stealth_behavior",
    "data_exfiltration",
    "remote_control",
]

# Historical hand-authored class prototypes from V7/V8.
# These are NOT independently validated semantic ground truth.
HISTORICAL_PROTOTYPES_V7V8 = {
    1: [1.0, 1.0, 0.9, 0.8, 0.0, 0.2, 0.2, 0.3, 0.4, 0.0],
    2: [0.0, 1.0, 0.7, 0.9, 0.4, 0.4, 0.7, 0.8, 1.0, 0.5],
    3: [0.0, 0.8, 0.5, 0.8, 0.1, 0.2, 0.5, 0.7, 0.7, 0.2],
    4: [0.4, 0.6, 0.6, 0.7, 0.2, 0.5, 0.6, 0.5, 0.5, 0.3],
    5: [0.1, 0.1, 0.2, 0.3, 0.0, 0.1, 0.0, 0.0, 0.0, 0.0],
}

# Fixed settings; no unseen-test tuning is performed.
DEFAULT_SETTINGS = {
    "validation_fraction_of_trainval": 0.20,
    "seen_test_fraction": 0.20,
    "smote_k": 5,
    "max_epochs": 50,
    "batch_size": 32,
    "learning_rate": 1e-3,
    "semantic_loss_weight": 0.50,
    "density_k": 5,
    "density_percentile": 30.0,
    "feature_fraction": 0.15,
    "scst_variance_floor": 0.01,
    "ood_validation_quantile": 0.95,
    "ridge_alpha": 1.0,
    "eszsl_gamma": 1.0,
    "eszsl_lambda": 1.0,
    "ranking_regularization": 1e-3,
    "ranking_margin": 1.0,
    "ranking_maxiter": 100,
    "early_stopping_patience": 10,
    "lr_patience": 5,
}

NEURAL_ARMS = {
    "NoSMOTE_NoDB": {"use_smote": False, "use_density": False},
    "SMOTE_NoDB": {"use_smote": True, "use_density": False},
    "NoSMOTE_DB": {"use_smote": False, "use_density": True},
    "SMOTE_DB": {"use_smote": True, "use_density": True},
}
LINEAR_METHODS = ["Ridge_Cosine", "ESZSL", "DEVISE_Linear", "SJE_Linear", "ALE_Linear"]


def utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def log(*items: Any) -> None:
    now = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
    print(now, *items, flush=True)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_dump(obj: Any, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")
    tmp.replace(path)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    if tf is not None:
        tf.keras.utils.set_random_seed(seed)
        try:
            tf.config.experimental.enable_op_determinism()
        except Exception:
            pass


def require_tensorflow() -> None:
    if tf is None:
        raise RuntimeError(
            "TensorFlow is required for neural pilot/full runs. Install the TensorFlow "
            "version supported by your Python/CUDA environment, then rerun. "
            "The audit and --mode linear-only do not require TensorFlow."
        )
    if SMOTE is None:
        raise RuntimeError(
            "imbalanced-learn is required for the factorial SMOTE ablation. "
            "Install it with: python -m pip install imbalanced-learn"
        )


# =============================================================================
# 2. PARTITIONS
# =============================================================================


def build_partitions(task: str) -> list[dict[str, Any]]:
    parts: list[dict[str, Any]] = []
    if task in {"primary", "both"}:
        for i, seen in enumerate(itertools.combinations(MALWARE_IDS, 2), start=1):
            unseen = [c for c in MALWARE_IDS if c not in seen]
            parts.append({
                "task": "malware_only_strict_zsl",
                "split_id": f"S{i:02d}",
                "seen": list(seen),
                "unseen": unseen,
            })
    if task in {"benign", "both"}:
        benign_splits = [
            ("B01", [2, 3, 4], [1, 5]),
            ("B02", [1, 3, 4], [2, 5]),
            ("B03", [1, 2, 4], [3, 5]),
            ("B04", [1, 2, 3], [4, 5]),
        ]
        for split_id, seen, unseen in benign_splits:
            parts.append({
                "task": "benign_aware_strict_zsl",
                "split_id": split_id,
                "seen": seen,
                "unseen": unseen,
            })
    return parts


# =============================================================================
# 3. DATASET AUDIT — NO GLOBAL CLEANING OR FEATURE SELECTION
# =============================================================================


def duplicate_conflict_audit(df: pd.DataFrame, feature_cols: list[str]) -> dict[str, Any]:
    X = df[feature_cols]
    raw_rows = df.drop(columns=["_row_id"], errors="ignore")
    feature_hash = pd.util.hash_pandas_object(X, index=False).astype("uint64")
    grouped = pd.DataFrame({"feature_hash": feature_hash, "Class": df["Class"].to_numpy()})
    label_cardinality = grouped.groupby("feature_hash")["Class"].nunique()
    ambiguous_hashes = label_cardinality[label_cardinality > 1].index
    ambiguous_mask = grouped["feature_hash"].isin(ambiguous_hashes)
    after_conflict = X.loc[~ambiguous_mask]
    same_label_duplicate_rows = int(after_conflict.duplicated(keep="first").sum())
    return {
        "rows_original": int(len(df)),
        "full_duplicate_rows": int(raw_rows.duplicated(keep="first").sum()),
        "duplicate_feature_rows": int(X.duplicated(keep="first").sum()),
        "ambiguous_feature_vector_groups": int(len(ambiguous_hashes)),
        "rows_in_ambiguous_feature_vector_groups": int(ambiguous_mask.sum()),
        "same_label_duplicate_rows_after_ambiguous_groups": same_label_duplicate_rows,
        "note": (
            "Audit only. No rows are removed globally. Split-level curation uses only "
            "the current seen subset and its labels; unseen rows remain unchanged."
        ),
    }


def build_feature_inventory(X: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name in X.columns:
        s = X[name]
        rows.append({
            "feature_name": str(name),
            "nonzero_count": int((s != 0).sum()),
            "zero_count": int((s == 0).sum()),
            "zero_percentage": float((s == 0).mean() * 100.0),
            "unique_values": int(s.nunique(dropna=False)),
            "minimum": float(s.min()),
            "median": float(s.median()),
            "mean": float(s.mean()),
            "std": float(s.std(ddof=1)),
            "maximum": float(s.max()),
            "constant_feature": bool(s.nunique(dropna=False) <= 1),
        })
    return pd.DataFrame(rows).sort_values(
        ["zero_percentage", "feature_name"], ascending=[False, True]
    ).reset_index(drop=True)


def make_feature_annotation_template(feature_cols: list[str]) -> pd.DataFrame:
    return pd.DataFrame({
        "feature_name": feature_cols,
        "candidate_semantic_attribute": "",
        "official_feature_definition": "",
        "documentation_source_title": "",
        "source_url": "",
        "evidence_excerpt_or_paraphrase": "",
        "mapping_rationale": "",
        "evidence_quality": "",
        "mapping_decision": "UNREVIEWED",
        "reviewer": "",
        "review_date": "",
        "review_notes": "",
    })


def make_prototype_review_template() -> pd.DataFrame:
    rows = []
    for class_id in ALL_CLASS_IDS:
        for attribute, value in zip(
            ATTRIBUTE_NAMES_V7V8, HISTORICAL_PROTOTYPES_V7V8[class_id]
        ):
            rows.append({
                "class_id": class_id,
                "class_name": CLASS_NAMES[class_id],
                "attribute_name": attribute,
                "value_0_to_1": value,
                "source_title": "",
                "source_url": "",
                "evidence_excerpt_or_paraphrase": "",
                "mapping_rationale": "",
                "reviewer": "",
                "review_date": "",
                "approval_status": "UNREVIEWED",
            })
    return pd.DataFrame(rows)


def load_and_validate_dataset(csv_path: Path, allow_hash_mismatch: bool = False):
    csv_path = Path(csv_path).expanduser().resolve()
    if not csv_path.is_file():
        raise FileNotFoundError(f"Dataset CSV not found: {csv_path}")
    raw_sha = sha256_file(csv_path)
    if raw_sha != EXPECTED_SHA256 and not allow_hash_mismatch:
        raise ValueError(
            "Dataset SHA-256 does not match the previously audited CICMalDroid2020 file.\n"
            f"Expected: {EXPECTED_SHA256}\nObserved: {raw_sha}\n"
            "Do not bypass this check unless you independently verified the dataset."
        )
    df = pd.read_csv(csv_path)
    if df.shape != EXPECTED_SHAPE:
        raise ValueError(f"Expected data shape {EXPECTED_SHAPE}; observed {df.shape}")
    if not df.columns.is_unique or "Class" not in df.columns:
        raise ValueError("CSV must have unique column names and a 'Class' column")
    feature_cols = [c for c in df.columns if c != "Class"]
    if len(feature_cols) != 470:
        raise ValueError(f"Expected 470 features; observed {len(feature_cols)}")
    if df.isna().any().any():
        raise ValueError("Missing values detected; do not impute silently")
    y = pd.to_numeric(df["Class"], errors="raise").astype(int)
    counts = y.value_counts().sort_index().to_dict()
    if counts != EXPECTED_RAW_COUNTS:
        raise ValueError(f"Class-count mismatch. Expected {EXPECTED_RAW_COUNTS}; observed {counts}")
    X = df[feature_cols].apply(pd.to_numeric, errors="raise")
    values = X.to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("Non-finite feature values detected")
    if (values < 0).any():
        raise ValueError("Negative feature values detected; log1p preprocessing is not valid")
    df = df.copy()
    df["Class"] = y
    df["_row_id"] = np.arange(len(df), dtype=np.int64)
    return df, feature_cols, raw_sha


def run_audit(csv_path: Path, output_root: Path, allow_hash_mismatch: bool = False) -> Path:
    df, feature_cols, raw_sha = load_and_validate_dataset(csv_path, allow_hash_mismatch)
    run_dir = Path(output_root).expanduser().resolve() / f"V9_Audit_{utc_stamp()}"
    run_dir.mkdir(parents=True, exist_ok=False)
    inventory = build_feature_inventory(df[feature_cols])
    duplicates = duplicate_conflict_audit(df, feature_cols)
    annotation = make_feature_annotation_template(feature_cols)
    prototype_template = make_prototype_review_template()
    inventory.to_csv(run_dir / "01_feature_inventory.csv", index=False)
    annotation.to_csv(run_dir / "02_feature_annotation_template_BLANK.csv", index=False)
    prototype_template.to_csv(run_dir / "03_semantic_prototype_review_template.csv", index=False)
    pd.DataFrame([
        {"class_id": cid, "class_name": CLASS_NAMES[cid], "count": int((df.Class == cid).sum())}
        for cid in ALL_CLASS_IDS
    ]).to_csv(run_dir / "04_class_distribution.csv", index=False)
    json_dump(duplicates, run_dir / "05_duplicate_conflict_audit.json")
    manifest = {
        "stage": "V9 integrated raw-data audit",
        "dataset_path": str(Path(csv_path).resolve()),
        "dataset_sha256": raw_sha,
        "rows": len(df),
        "feature_count": len(feature_cols),
        "class_counts": {CLASS_NAMES[k]: int(v) for k, v in counts_dict(df).items()},
        "overall_zero_percentage": float((df[feature_cols].to_numpy() == 0).mean() * 100.0),
        "global_cleaning_applied": False,
        "feature_selection_applied": False,
        "semantic_attributes_auto_assigned": False,
        "prototype_status": "historical V7/V8 prototypes unvalidated; review template only",
        "output_dir": str(run_dir),
    }
    json_dump(manifest, run_dir / "06_audit_manifest.json")
    log("AUDIT COMPLETE:", run_dir)
    return run_dir


def counts_dict(df: pd.DataFrame) -> dict[int, int]:
    return {int(k): int(v) for k, v in df["Class"].value_counts().sort_index().items()}


# =============================================================================
# 4. SEMANTIC PROTOTYPES AND EVIDENCE GATE
# =============================================================================


def load_prototypes(prototype_csv: Path | None, allow_historical: bool, confirm_review: bool):
    if prototype_csv is None:
        if not allow_historical:
            raise ValueError(
                "No reviewed semantic prototype CSV was supplied. For an explicitly "
                "exploratory reproduction using historical V7/V8 values, add "
                "--allow-historical-prototypes. For a reviewed run, fill the generated "
                "semantic_prototype_review_template.csv and pass --prototype-csv plus "
                "--confirm-prototype-review."
            )
        proto = {k: np.asarray(v, dtype=np.float64) for k, v in HISTORICAL_PROTOTYPES_V7V8.items()}
        return ATTRIBUTE_NAMES_V7V8.copy(), proto, "historical_unvalidated_V7V8"

    if not confirm_review:
        raise ValueError(
            "A prototype file was supplied, but --confirm-prototype-review is missing. "
            "Only pass this flag after checking every cited source and value."
        )
    p = Path(prototype_csv).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(p)
    frame = pd.read_csv(p, keep_default_na=False)
    required = {
        "class_id", "class_name", "attribute_name", "value_0_to_1", "source_title",
        "source_url", "evidence_excerpt_or_paraphrase", "mapping_rationale", "reviewer",
        "review_date", "approval_status",
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Prototype CSV is missing columns: {sorted(missing)}")
    frame["class_id"] = pd.to_numeric(frame["class_id"], errors="raise").astype(int)
    frame["value_0_to_1"] = pd.to_numeric(frame["value_0_to_1"], errors="raise")
    if not frame["class_id"].isin(ALL_CLASS_IDS).all():
        raise ValueError("Prototype CSV contains unknown class_id values")
    if not frame["value_0_to_1"].between(0.0, 1.0).all():
        raise ValueError("Prototype values must lie in [0, 1]")
    if frame.duplicated(["class_id", "attribute_name"]).any():
        raise ValueError("Duplicate class_id/attribute_name rows in prototype CSV")
    attrs = sorted(frame["attribute_name"].astype(str).unique().tolist())
    expected_pairs = {(c, a) for c in ALL_CLASS_IDS for a in attrs}
    observed_pairs = set(zip(frame["class_id"], frame["attribute_name"].astype(str)))
    if observed_pairs != expected_pairs:
        raise ValueError("Every class must have exactly one value for every attribute")
    text_cols = [
        "source_title", "source_url", "evidence_excerpt_or_paraphrase",
        "mapping_rationale", "reviewer", "review_date",
    ]
    for col in text_cols:
        if frame[col].astype(str).str.strip().eq("").any():
            raise ValueError(f"Prototype evidence field '{col}' contains blank entries")
    if not frame["approval_status"].astype(str).str.upper().eq("APPROVED").all():
        raise ValueError("Every prototype row must have approval_status=APPROVED")
    proto = {}
    for cid in ALL_CLASS_IDS:
        block = frame[frame.class_id == cid].set_index("attribute_name").reindex(attrs)
        if block["class_name"].astype(str).ne(CLASS_NAMES[cid]).any():
            raise ValueError(f"class_name mismatch for class_id={cid}")
        proto[cid] = block["value_0_to_1"].to_numpy(dtype=np.float64)
    return attrs, proto, "user_reviewed_documented_not_independently_verified"


def prototype_matrix(proto: dict[int, np.ndarray], class_ids: list[int]) -> np.ndarray:
    return np.vstack([proto[int(c)] for c in class_ids]).astype(np.float64)


# =============================================================================
# 5. SPLIT-SAFE CURATION AND PREPROCESSING
# =============================================================================


def prepare_split(df: pd.DataFrame, feature_cols: list[str], part: dict[str, Any], seed: int, settings: dict[str, Any]):
    seen = list(part["seen"])
    unseen = list(part["unseen"])
    seen_pool = df[df["Class"].isin(seen)].copy()
    unseen_test = df[df["Class"].isin(unseen)].copy()  # untouched; no curation

    if seen_pool.empty or unseen_test.empty:
        raise ValueError(f"Empty seen or unseen subset for {part['split_id']}")

    # Curation uses only current seen rows and their labels.
    seen_hash = pd.util.hash_pandas_object(seen_pool[feature_cols], index=False).astype("uint64")
    grouped = seen_pool.assign(_feature_hash=seen_hash.to_numpy())
    cardinality = grouped.groupby("_feature_hash")["Class"].nunique()
    conflict_hashes = set(cardinality[cardinality > 1].index.tolist())
    conflict_mask = grouped["_feature_hash"].isin(conflict_hashes)
    n_conflict_rows = int(conflict_mask.sum())
    seen_after_conflicts = grouped.loc[~conflict_mask].copy()
    n_exact_duplicates = int(seen_after_conflicts.duplicated(subset=feature_cols, keep="first").sum())
    seen_curated = seen_after_conflicts.drop_duplicates(subset=feature_cols, keep="first").copy()

    class_counts = seen_curated["Class"].value_counts().reindex(seen, fill_value=0)
    if (class_counts < 10).any():
        raise ValueError(f"Insufficient seen examples after split-safe curation: {class_counts.to_dict()}")

    # 64% train / 16% validation / 20% seen-test from curated seen samples.
    trainval_idx, seen_test_idx = train_test_split(
        np.arange(len(seen_curated)),
        test_size=settings["seen_test_fraction"],
        random_state=seed + 7000,
        stratify=seen_curated["Class"].to_numpy(),
    )
    train_idx, val_idx = train_test_split(
        trainval_idx,
        test_size=settings["validation_fraction_of_trainval"],
        random_state=seed,
        stratify=seen_curated.iloc[trainval_idx]["Class"].to_numpy(),
    )
    train_df = seen_curated.iloc[train_idx].copy()
    val_df = seen_curated.iloc[val_idx].copy()
    seen_test_df = seen_curated.iloc[seen_test_idx].copy()

    scaler = StandardScaler()
    x_train_raw = train_df[feature_cols].to_numpy(dtype=np.float64)
    scaler.fit(np.log1p(x_train_raw))
    transform = lambda frame: scaler.transform(np.log1p(frame[feature_cols].to_numpy(dtype=np.float64))).astype("float32")

    x_train = transform(train_df)
    x_val = transform(val_df)
    x_seen_test = transform(seen_test_df)
    x_unseen_test = transform(unseen_test)

    y_train = train_df["Class"].to_numpy(dtype=np.int64)
    y_val = val_df["Class"].to_numpy(dtype=np.int64)
    y_seen_test = seen_test_df["Class"].to_numpy(dtype=np.int64)
    y_unseen_test = unseen_test["Class"].to_numpy(dtype=np.int64)

    train_hashes = pd.util.hash_pandas_object(train_df[feature_cols], index=False).astype(str).to_numpy()
    val_hashes = pd.util.hash_pandas_object(val_df[feature_cols], index=False).astype(str).to_numpy()
    seen_test_hashes = pd.util.hash_pandas_object(seen_test_df[feature_cols], index=False).astype(str).to_numpy()
    unseen_hashes = pd.util.hash_pandas_object(unseen_test[feature_cols], index=False).astype(str).to_numpy()

    split_audit = {
        "task": part["task"],
        "split_id": part["split_id"],
        "seen_ids": seen,
        "unseen_ids": unseen,
        "seen_conflicting_feature_rows_removed": n_conflict_rows,
        "seen_exact_duplicate_rows_removed": n_exact_duplicates,
        "seen_rows_after_curation": int(len(seen_curated)),
        "seen_train_rows": int(len(train_df)),
        "seen_validation_rows": int(len(val_df)),
        "seen_test_rows": int(len(seen_test_df)),
        "unseen_test_rows_preserved": int(len(unseen_test)),
        "unseen_test_duplicate_feature_rows_preserved": int(unseen_test.duplicated(subset=feature_cols, keep="first").sum()),
        "scaler_fit_scope": "seen_training_only",
        "global_label_aware_cleaning": False,
        "unseen_rows_modified_or_removed": False,
    }

    return {
        "X_original": x_train,
        "y_original": y_train,
        "X_val": x_val,
        "y_val": y_val,
        "X_seen_test": x_seen_test,
        "y_seen_test": y_seen_test,
        "X_test": x_unseen_test,
        "y_test": y_unseen_test,
        "seen": seen,
        "unseen": unseen,
        "scaler": scaler,
        "train_hashes": train_hashes,
        "val_hashes": val_hashes,
        "seen_test_hashes": seen_test_hashes,
        "test_hashes": unseen_hashes,
        "train_row_ids": train_df["_row_id"].to_numpy(dtype=np.int64),
        "val_row_ids": val_df["_row_id"].to_numpy(dtype=np.int64),
        "seen_test_row_ids": seen_test_df["_row_id"].to_numpy(dtype=np.int64),
        "test_row_ids": unseen_test["_row_id"].to_numpy(dtype=np.int64),
        "audit": split_audit,
    }


def make_training_fit_data(split: dict[str, Any], seed: int, use_smote: bool):
    X = np.asarray(split["X_original"], dtype=np.float32)
    y = np.asarray(split["y_original"], dtype=np.int64)
    if not use_smote:
        return X.copy(), y.copy(), {"used": False, "input_rows": len(y), "output_rows": len(y)}
    if SMOTE is None:
        raise RuntimeError("imbalanced-learn is not installed")
    counts = pd.Series(y).value_counts()
    min_count = int(counts.min())
    k = min(DEFAULT_SETTINGS["smote_k"], min_count - 1)
    if k < 1:
        raise ValueError("SMOTE requires at least two training samples per seen class")
    sampler = SMOTE(random_state=seed, k_neighbors=k)
    X_res, y_res = sampler.fit_resample(X, y)
    return np.asarray(X_res, dtype=np.float32), np.asarray(y_res, dtype=np.int64), {
        "used": True,
        "k_neighbors": int(k),
        "class_counts_before": {str(k): int(v) for k, v in counts.items()},
        "class_counts_after": {str(k): int(v) for k, v in pd.Series(y_res).value_counts().items()},
        "input_rows": len(y),
        "output_rows": len(y_res),
        "fit_scope": "seen_training_only",
    }


# =============================================================================
# 6. DENSITY AUGMENTATION — FIT ONLY ON ORIGINAL SEEN TRAINING ROWS
# =============================================================================


class OriginalTrainingDensityAugmenter:
    def __init__(self, k_neighbors: int = 5, percentile: float = 30.0, feature_fraction: float = 0.15):
        self.k_neighbors = int(k_neighbors)
        self.percentile = float(percentile)
        self.feature_fraction = float(feature_fraction)
        self.pools: dict[int, np.ndarray] = {}
        self.audit: dict[str, Any] = {}

    def fit(self, X_original: np.ndarray, y_original: np.ndarray):
        X_original = np.asarray(X_original, dtype=np.float32)
        y_original = np.asarray(y_original, dtype=np.int64)
        for cls in sorted(np.unique(y_original)):
            Xc = X_original[y_original == cls]
            k = min(self.k_neighbors, len(Xc) - 1)
            if k < 1:
                raise ValueError(f"Not enough samples to estimate density for class {cls}")
            nn = NearestNeighbors(n_neighbors=k + 1, metric="euclidean", n_jobs=-1).fit(Xc)
            distances, _ = nn.kneighbors(Xc)
            density = 1.0 / (distances[:, 1:].mean(axis=1) + 1e-8)
            threshold = float(np.percentile(density, self.percentile))
            sparse = Xc[density <= threshold]
            if len(sparse) == 0:
                sparse = Xc
            self.pools[int(cls)] = sparse
            self.audit[CLASS_NAMES[int(cls)]] = {
                "original_seen_training_samples": int(len(Xc)),
                "sparse_pool_samples": int(len(sparse)),
                "density_threshold": threshold,
                "mean_density": float(density.mean()),
            }
        return self

    def transform(self, X: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.int64)
        out = X.copy()
        n_replace = max(1, int(round(out.shape[1] * self.feature_fraction)))
        n_replace = min(n_replace, out.shape[1])
        for i, cls in enumerate(y):
            pool = self.pools[int(cls)]
            feature_idx = rng.choice(out.shape[1], n_replace, replace=False)
            donor_idx = rng.integers(0, len(pool), size=n_replace)
            out[i, feature_idx] = pool[donor_idx, feature_idx]
        return out


# =============================================================================
# 7. DNN + SEMANTIC HEAD
# =============================================================================


def encode_labels(y: np.ndarray, ordered_classes: list[int]) -> np.ndarray:
    mapping = {int(cls): i for i, cls in enumerate(ordered_classes)}
    return np.asarray([mapping[int(v)] for v in y], dtype=np.int64)


def build_sdbt(input_dim: int, n_classes: int, semantic_dim: int, embedding_dim: int = 64):
    require_tensorflow()
    reg = tf.keras.regularizers.l2(1e-3)
    inputs = tf.keras.layers.Input(shape=(input_dim,))
    x = tf.keras.layers.Dense(512, activation="relu", kernel_regularizer=reg)(inputs)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Dropout(0.25)(x)
    x = tf.keras.layers.Dense(256, activation="relu", kernel_regularizer=reg)(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Dropout(0.30)(x)
    x = tf.keras.layers.Dense(128, activation="relu", kernel_regularizer=reg)(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Dropout(0.20)(x)
    embedding = tf.keras.layers.Dense(
        embedding_dim, activation="relu", kernel_regularizer=reg, name="embedding"
    )(x)
    class_head = tf.keras.layers.Dense(
        n_classes, activation="softmax", kernel_regularizer=reg, name="class_head"
    )(embedding)
    semantic_head = tf.keras.layers.Dense(
        semantic_dim, activation=None, kernel_regularizer=reg, name="semantic_head"
    )(embedding)
    model = tf.keras.Model(inputs, [class_head, semantic_head])
    extractor = tf.keras.Model(inputs, embedding)
    semantic_extractor = tf.keras.Model(inputs, semantic_head)
    return model, extractor, semantic_extractor


def semantic_cosine_loss(y_true, y_pred):
    true = tf.math.l2_normalize(tf.cast(y_true, tf.float32), axis=1)
    pred = tf.math.l2_normalize(tf.cast(y_pred, tf.float32), axis=1)
    return 1.0 - tf.reduce_sum(true * pred, axis=1)


def train_sdbt(
    split: dict[str, Any],
    seed: int,
    arm: str,
    settings: dict[str, Any],
    proto: dict[int, np.ndarray],
):
    require_tensorflow()
    if arm not in NEURAL_ARMS:
        raise ValueError(f"Unknown neural arm: {arm}")
    tf.keras.backend.clear_session()
    gc.collect()
    seed_everything(seed)

    arm_settings = NEURAL_ARMS[arm]
    X_fit, y_fit, smote_audit = make_training_fit_data(split, seed, arm_settings["use_smote"])
    y_fit_encoded = encode_labels(y_fit, split["seen"])
    y_val_encoded = encode_labels(split["y_val"], split["seen"])

    model, extractor, semantic_extractor = build_sdbt(
        X_fit.shape[1], len(split["seen"]), len(next(iter(proto.values())))
    )
    optimizer = tf.keras.optimizers.Adam(settings["learning_rate"])
    ce = tf.keras.losses.SparseCategoricalCrossentropy(reduction="none")

    augmenter = None
    if arm_settings["use_density"]:
        augmenter = OriginalTrainingDensityAugmenter(
            settings["density_k"], settings["density_percentile"], settings["feature_fraction"]
        ).fit(split["X_original"], split["y_original"])

    dataset = tf.data.Dataset.from_tensor_slices((X_fit, y_fit, y_fit_encoded))
    dataset = dataset.shuffle(
        buffer_size=len(X_fit), seed=seed, reshuffle_each_iteration=True
    ).batch(settings["batch_size"])
    options = tf.data.Options()
    options.experimental_deterministic = True
    dataset = dataset.with_options(options)

    best_weights = None
    best_val_loss = np.inf
    early_wait = 0
    lr_wait = 0
    rng = np.random.default_rng(seed + 20000)
    history = []
    proto_lookup = {int(k): np.asarray(v, dtype=np.float32) for k, v in proto.items()}

    for epoch in range(int(settings["max_epochs"])):
        epoch_losses = []
        epoch_class_losses = []
        epoch_sem_losses = []
        correct = 0
        total = 0
        for xb, y_global, y_encoded in dataset:
            x_np = xb.numpy().astype(np.float32)
            yg_np = y_global.numpy().astype(np.int64)
            ye_np = y_encoded.numpy().astype(np.int64)
            # Fair 2x2 factorial: all four arms use the same effective batch size.
            # NoDB duplicates the original batch; DB substitutes its augmented
            # counterpart for the second copy. This avoids confounding density
            # augmentation with a doubling of batch size / dropout / BN sampling.
            x_aug = augmenter.transform(x_np, yg_np, rng) if augmenter is not None else x_np.copy()
            x_used = np.concatenate([x_np, x_aug], axis=0)
            y_used = np.concatenate([ye_np, ye_np], axis=0)
            y_sem = np.vstack([proto_lookup[int(c)] for c in np.concatenate([yg_np, yg_np])])

            with tf.GradientTape() as tape:
                class_pred, semantic_pred = model(tf.convert_to_tensor(x_used, tf.float32), training=True)
                class_loss = tf.reduce_mean(ce(y_used, class_pred))
                semantic_loss = tf.reduce_mean(semantic_cosine_loss(y_sem, semantic_pred))
                loss = class_loss + settings["semantic_loss_weight"] * semantic_loss
                if model.losses:
                    loss += tf.add_n(model.losses)
            gradients = tape.gradient(loss, model.trainable_variables)
            optimizer.apply_gradients(zip(gradients, model.trainable_variables))

            epoch_losses.append(float(loss.numpy()))
            epoch_class_losses.append(float(class_loss.numpy()))
            epoch_sem_losses.append(float(semantic_loss.numpy()))
            correct += int(tf.reduce_sum(tf.cast(
                tf.argmax(class_pred, axis=1, output_type=tf.int64) == y_used, tf.int32
            )).numpy())
            total += len(y_used)

        val_sem_targets = np.vstack([proto_lookup[int(c)] for c in split["y_val"]]).astype(np.float32)
        val_class_pred, val_sem_pred = model(split["X_val"], training=False)
        val_class_loss = tf.reduce_mean(ce(y_val_encoded, val_class_pred))
        val_sem_loss = tf.reduce_mean(semantic_cosine_loss(val_sem_targets, val_sem_pred))
        val_objective = val_class_loss + settings["semantic_loss_weight"] * val_sem_loss
        if model.losses:
            val_objective += tf.add_n(model.losses)
        val_total = float(val_objective.numpy())
        val_accuracy = float(np.mean(np.argmax(val_class_pred.numpy(), axis=1) == y_val_encoded))
        current_lr = float(tf.keras.backend.get_value(optimizer.learning_rate))

        history.append({
            "epoch": epoch + 1,
            "train_loss": float(np.mean(epoch_losses)),
            "train_class_loss": float(np.mean(epoch_class_losses)),
            "train_semantic_loss": float(np.mean(epoch_sem_losses)),
            "train_accuracy": float(correct / max(total, 1)),
            "validation_loss": val_total,
            "validation_accuracy": val_accuracy,
            "learning_rate": current_lr,
        })

        if val_total < best_val_loss - 1e-6:
            best_val_loss = val_total
            best_weights = [w.numpy().copy() for w in model.weights]
            early_wait = 0
            lr_wait = 0
        else:
            early_wait += 1
            lr_wait += 1

        if lr_wait >= int(settings["lr_patience"]):
            optimizer.learning_rate.assign(max(current_lr * 0.5, 1e-6))
            lr_wait = 0
        if early_wait >= int(settings["early_stopping_patience"]):
            break

    if best_weights is None:
        raise RuntimeError("Training did not produce a valid checkpoint")
    for variable, value in zip(model.weights, best_weights):
        variable.assign(value)

    return model, extractor, semantic_extractor, pd.DataFrame(history), {
        "smote": smote_audit,
        "density_augmentation": {} if augmenter is None else augmenter.audit,
        "density_fit_scope": "original_seen_training_only" if augmenter is not None else "not_used",
        "best_validation_loss": float(best_val_loss),
        "matched_effective_batch_design": "all_arms_2x_original_plus_second_copy;_NoDB_identity_DB_density_augmented",
        "validation_objective_includes_regularization": True,
        "epochs_completed": int(len(history)),
    }


# =============================================================================
# 8. INFERENCE, SCST AND OOD SCORING
# =============================================================================


def normalize_rows(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    norms = np.linalg.norm(a, axis=1, keepdims=True)
    return a / np.maximum(norms, 1e-12)


def cosine_inference(semantic_extractor, X_test: np.ndarray, unseen: list[int], proto: dict[int, np.ndarray]):
    z = semantic_extractor.predict(X_test, batch_size=256, verbose=0)
    targets = prototype_matrix(proto, unseen)
    scores = cosine_similarity(z, targets)
    return scores, z


def scst_inference(
    semantic_extractor,
    split: dict[str, Any],
    settings: dict[str, Any],
    proto: dict[int, np.ndarray],
    attribute_names: list[str],
):
    z_val = normalize_rows(semantic_extractor.predict(split["X_val"], batch_size=256, verbose=0))
    y_val_sem = normalize_rows(prototype_matrix(proto, split["y_val"]))
    residual_mse = np.mean((z_val - y_val_sem) ** 2, axis=0)

    seen_proto = normalize_rows(prototype_matrix(proto, split["seen"]))
    contrast = np.ptp(seen_proto, axis=0)
    raw_weights = (contrast ** 2) / (residual_mse + float(settings["scst_variance_floor"]))
    raw_weights[contrast < 1e-10] = 0.0
    total = float(raw_weights.sum())
    fallback = not np.isfinite(total) or total <= 1e-12
    weights = np.ones_like(raw_weights) / len(raw_weights) if fallback else raw_weights / total

    z_test = normalize_rows(semantic_extractor.predict(split["X_test"], batch_size=256, verbose=0))
    unseen_proto = normalize_rows(prototype_matrix(proto, split["unseen"]))
    root_w = np.sqrt(weights)
    scores = cosine_similarity(z_test * root_w[None, :], unseen_proto * root_w[None, :])

    centered = seen_proto - seen_proto.mean(axis=0, keepdims=True)
    rank = int(np.linalg.matrix_rank(centered))
    weight_table = pd.DataFrame({
        "attribute": attribute_names,
        "seen_prototype_range": contrast,
        "seen_validation_residual_mse": residual_mse,
        "raw_weight": raw_weights,
        "normalized_weight": weights,
    })
    audit = {
        "scorer": "SCST_support_calibrated_weighted_cosine",
        "weight_source": "seen_class_prototype_range_and_seen_validation_semantic_residuals_only",
        "unseen_samples_used_for_weight_fitting": False,
        "unseen_labels_used_for_weight_fitting": False,
        "seen_prototype_centered_rank": rank,
        "seen_class_count": len(split["seen"]),
        "semantic_dimension": len(attribute_names),
        "nonzero_attribute_weights": int(np.count_nonzero(weights > 0)),
        "uniform_fallback_used": bool(fallback),
        "weight_sum": float(weights.sum()),
        "variance_floor": float(settings["scst_variance_floor"]),
    }
    return scores, z_test, weight_table, audit


def embedding_ood_metrics(extractor, split: dict[str, Any], settings: dict[str, Any]):
    z_train = extractor.predict(split["X_original"], batch_size=256, verbose=0)
    z_val = extractor.predict(split["X_val"], batch_size=256, verbose=0)
    z_seen_test = extractor.predict(split["X_seen_test"], batch_size=256, verbose=0)
    z_unseen_test = extractor.predict(split["X_test"], batch_size=256, verbose=0)
    centroids = {
        int(cls): z_train[split["y_original"] == cls].mean(axis=0)
        for cls in split["seen"]
    }

    def min_distance(z):
        return np.min(np.stack([
            np.linalg.norm(z - centroids[int(cls)], axis=1) for cls in split["seen"]
        ], axis=1), axis=1)

    val_scores = min_distance(z_val)
    seen_scores = min_distance(z_seen_test)
    unseen_scores = min_distance(z_unseen_test)
    threshold = float(np.quantile(val_scores, settings["ood_validation_quantile"]))
    labels = np.concatenate([np.zeros(len(seen_scores), dtype=int), np.ones(len(unseen_scores), dtype=int)])
    scores = np.concatenate([seen_scores, unseen_scores])
    return {
        "ood_auroc": float(roc_auc_score(labels, scores)),
        "ood_auprc": float(average_precision_score(labels, scores)),
        "ood_fpr_seen_at_validation_threshold": float(np.mean(seen_scores >= threshold)),
        "ood_tpr_unseen_at_validation_threshold": float(np.mean(unseen_scores >= threshold)),
        "ood_threshold": threshold,
        "ood_score_definition": "minimum Euclidean distance to seen-training embedding centroids",
    }


# =============================================================================
# 9. METRICS AND PREDICTION TABLES
# =============================================================================


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray, unseen: list[int]):
    labels = list(unseen)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "macro_precision": float(precision_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)) if len(np.unique(y_true)) > 1 and len(np.unique(y_pred)) > 1 else 0.0,
        "prediction_collapse": bool(len(np.unique(y_pred)) < len(labels)),
    }
    report = classification_report(
        y_true, y_pred, labels=labels, output_dict=True, zero_division=0
    )
    per_class = []
    for cid in labels:
        key = str(cid)
        per_class.append({
            "class_id": cid,
            "class_name": CLASS_NAMES[cid],
            "precision": float(report.get(key, {}).get("precision", 0.0)),
            "recall": float(report.get(key, {}).get("recall", 0.0)),
            "f1": float(report.get(key, {}).get("f1-score", 0.0)),
            "support": int(report.get(key, {}).get("support", 0)),
            "predicted_rate": float(np.mean(y_pred == cid)),
        })
    cm_df = pd.DataFrame(
        cm,
        index=[CLASS_NAMES[c] for c in labels],
        columns=[CLASS_NAMES[c] for c in labels],
    )
    return out, pd.DataFrame(per_class), cm_df


def make_prediction_frame(
    split: dict[str, Any], scores: np.ndarray, method: str, configuration: str,
    task: str, split_id: str, seed: int, scorer: str = "native",
):
    unseen = split["unseen"]
    pred_ids = np.asarray(unseen, dtype=int)[np.argmax(scores, axis=1)]
    frame = pd.DataFrame({
        "task": task,
        "split_id": split_id,
        "seed": seed,
        "configuration": configuration,
        "method": method,
        "scorer": scorer,
        "sample_row_id": split["test_row_ids"],
        "true_class_id": split["y_test"],
        "pred_class_id": pred_ids,
    })
    for j, cid in enumerate(unseen):
        frame[f"score_{CLASS_NAMES[cid]}"] = scores[:, j]
    return frame


def save_eval(
    run_dir: Path,
    split: dict[str, Any],
    scores: np.ndarray,
    method: str,
    configuration: str,
    task: str,
    split_id: str,
    seed: int,
    extra_metrics: dict[str, Any] | None = None,
    scorer: str = "native",
):
    scores = np.asarray(scores, dtype=float)
    if scores.shape != (len(split["y_test"]), len(split["unseen"])):
        raise ValueError(f"Invalid score array shape for {split_id} {method}: {scores.shape}")
    if not np.isfinite(scores).all():
        raise ValueError(f"Non-finite class scores for {split_id} {method}")
    predictions = make_prediction_frame(split, scores, method, configuration, task, split_id, seed, scorer)
    metrics, per_class, cm = calculate_metrics(
        split["y_test"], predictions["pred_class_id"].to_numpy(), split["unseen"]
    )
    if extra_metrics:
        metrics.update(extra_metrics)
    metrics.update({
        "task": task,
        "split_id": split_id,
        "seed": seed,
        "seen_categories": "+".join(CLASS_NAMES[c] for c in split["seen"]),
        "unseen_categories": "+".join(CLASS_NAMES[c] for c in split["unseen"]),
        "configuration": configuration,
        "method": method,
        "scorer": scorer,
    })
    run_dir.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(run_dir / "predictions.csv", index=False)
    per_class.to_csv(run_dir / "per_class_metrics.csv", index=False)
    cm.to_csv(run_dir / "confusion_matrix.csv")
    json_dump(metrics, run_dir / "metrics.json")
    return metrics, predictions, per_class


# =============================================================================
# 10. LINEAR ZERO-SHOT BASELINES
# =============================================================================


def fit_eszsl(X: np.ndarray, y: np.ndarray, seen: list[int], proto: dict[int, np.ndarray], gamma: float, lam: float):
    """Closed-form ESZSL compatibility matrix using seen classes only."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=int)
    S = prototype_matrix(proto, seen)
    Y = np.column_stack([(y == c).astype(np.float64) for c in seen])
    d = X.shape[1]
    a = S.shape[1]
    lhs = X.T @ X + gamma * np.eye(d)
    rhs = (X.T @ Y) @ S
    A = np.linalg.solve(lhs, rhs)
    W = A @ np.linalg.solve(S.T @ S + lam * np.eye(a), np.eye(a))
    return W


def fit_linear_ranking(
    X: np.ndarray,
    y: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    seen: list[int],
    proto: dict[int, np.ndarray],
    method: str,
    regularization: float,
    margin: float,
    max_epochs: int,
    seed: int,
):
    """Linear ranking-based semantic compatibility baselines with mini-batch Adam.

    DEVISE_Linear: pairwise hinge ranking loss.
    SJE_Linear: structured hinge using the most-violating incorrect class.
    ALE_Linear: pairwise hinge weighted by semantic distance between prototypes.

    These are transparent linear implementations, not claims of byte-identical
    reproduction of every published codebase or hyperparameter protocol.
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=int)
    X_val = np.asarray(X_val, dtype=np.float64)
    y_val = np.asarray(y_val, dtype=int)
    S = prototype_matrix(proto, seen)
    n, d = X.shape
    a = S.shape[1]
    seen_map = {int(c): i for i, c in enumerate(seen)}
    y_idx = np.asarray([seen_map[int(v)] for v in y], dtype=int)
    y_val_idx = np.asarray([seen_map[int(v)] for v in y_val], dtype=int)
    n_seen = len(seen)
    if n_seen < 2:
        raise ValueError("Ranking baseline requires at least two seen classes")

    pair_weights = np.zeros((n_seen, n_seen), dtype=np.float64)
    for i in range(n_seen):
        for j in range(n_seen):
            if i != j:
                pair_weights[i, j] = float(np.linalg.norm(S[i] - S[j]))
    positive = pair_weights[pair_weights > 0]
    mean_dist = float(positive.mean()) if positive.size else 1.0
    pair_weights = np.where(pair_weights > 0, pair_weights / max(mean_dist, 1e-12), 0.0)

    def loss_and_gradient(Xb, yb_idx, W, need_gradient=True):
        nb = len(Xb)
        scores = Xb @ W @ S.T
        violations = margin + scores - scores[np.arange(nb), yb_idx][:, None]
        violations[np.arange(nb), yb_idx] = -np.inf
        active = violations > 0
        if method == "SJE_Linear":
            max_j = np.argmax(violations, axis=1)
            max_v = violations[np.arange(nb), max_j]
            coeff = np.zeros_like(violations, dtype=np.float64)
            rows_active = max_v > 0
            coeff[np.arange(nb)[rows_active], max_j[rows_active]] = 1.0
        elif method == "ALE_Linear":
            coeff = active.astype(np.float64) * pair_weights[yb_idx]
            active_count = np.maximum(active.sum(axis=1), 1)
            row_mean = coeff.sum(axis=1) / active_count
            coeff = np.divide(
                coeff, row_mean[:, None], out=np.zeros_like(coeff), where=row_mean[:, None] > 0
            )
        else:  # DEVISE_Linear
            coeff = active.astype(np.float64)
        safe_violations = np.where(np.isfinite(violations), violations, 0.0)
        loss = float(np.sum(coeff * safe_violations) / max(nb, 1))
        loss += 0.5 * regularization * float(np.sum(W * W))
        if not need_gradient:
            return loss, None
        wrong_semantic_sum = coeff @ S
        coeff_sum = coeff.sum(axis=1)
        correct_semantic_sum = coeff_sum[:, None] * S[yb_idx]
        grad = (Xb.T @ (wrong_semantic_sum - correct_semantic_sum)) / max(nb, 1)
        grad += regularization * W
        return loss, grad

    W = np.zeros((d, a), dtype=np.float64)
    m = np.zeros_like(W)
    v = np.zeros_like(W)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    learning_rate = 0.01
    batch_size = min(512, n)
    rng = np.random.default_rng(seed + 991)
    best_W = W.copy()
    best_val = np.inf
    best_epoch = 0
    patience = 15
    wait = 0
    step = 0

    with threadpool_limits(limits=1):
        for epoch in range(1, int(max_epochs) + 1):
            order = rng.permutation(n)
            for start in range(0, n, batch_size):
                idx = order[start:start + batch_size]
                _, grad = loss_and_gradient(X[idx], y_idx[idx], W, need_gradient=True)
                step += 1
                m = beta1 * m + (1.0 - beta1) * grad
                v = beta2 * v + (1.0 - beta2) * (grad * grad)
                m_hat = m / (1.0 - beta1 ** step)
                v_hat = v / (1.0 - beta2 ** step)
                W -= learning_rate * m_hat / (np.sqrt(v_hat) + eps)

            val_loss, _ = loss_and_gradient(X_val, y_val_idx, W, need_gradient=False)
            if val_loss < best_val - 1e-7:
                best_val = val_loss
                best_W = W.copy()
                best_epoch = epoch
                wait = 0
            else:
                wait += 1
            if wait >= patience:
                break

    if not np.isfinite(best_W).all():
        raise RuntimeError("ALE-style optimizer returned non-finite weights")
    return best_W, {
        "optimizer": "mini_batch_Adam",
        "optimizer_success": bool(best_epoch > 0),
        "epochs_completed": int(epoch),
        "best_epoch": int(best_epoch),
        "best_seen_validation_ranking_loss": float(best_val),
        "early_stopped": bool(epoch < int(max_epochs)),
        "batch_size": int(batch_size),
        "learning_rate": learning_rate,
        "regularization": regularization,
        "ranking_loss": (
            "structured_max_violation_hinge" if method == "SJE_Linear" else
            "semantic_distance_weighted_pairwise_hinge" if method == "ALE_Linear" else
            "pairwise_hinge"
        ),
        "test_samples_used_for_early_stopping": False,
    }


def run_linear_baselines(
    split: dict[str, Any], part: dict[str, Any], seed: int, settings: dict[str, Any],
    proto: dict[int, np.ndarray], output_dir: Path,
):
    records = []
    prediction_frames = []
    Xtr = split["X_original"]
    ytr = split["y_original"]
    Xte = split["X_test"]
    unseen_proto = prototype_matrix(proto, split["unseen"])

    # 1) Ridge projection + cosine compatibility.
    ridge = Ridge(alpha=settings["ridge_alpha"], fit_intercept=True)
    ridge.fit(Xtr, np.vstack([proto[int(c)] for c in ytr]))
    ridge_sem = ridge.predict(Xte)
    ridge_scores = cosine_similarity(ridge_sem, unseen_proto)
    method_specs = [("Ridge_Cosine", ridge_scores, {"model": "sklearn_Ridge_projection"})]

    # 2) ESZSL.
    W_eszsl = fit_eszsl(
        Xtr, ytr, split["seen"], proto,
        settings["eszsl_gamma"], settings["eszsl_lambda"],
    )
    eszsl_scores = Xte @ W_eszsl @ unseen_proto.T
    method_specs.append(("ESZSL", eszsl_scores, {"model": "ESZSL_closed_form"}))

    # Linear ranking baselines. With two seen classes, DEVISE and SJE have only
    # one incorrect class and reduce to the same ranking objective, so SJE is
    # omitted in the primary 2-seen task. The 3-seen Benign-aware task includes all.
    ranking_methods = ["DEVISE_Linear"] if len(split["seen"]) == 2 else [
        "DEVISE_Linear", "SJE_Linear", "ALE_Linear"
    ]
    for method in ranking_methods:
        W, opt_audit = fit_linear_ranking(
            Xtr, ytr, split["X_val"], split["y_val"], split["seen"], proto, method,
            settings["ranking_regularization"], settings["ranking_margin"],
            settings["ranking_maxiter"], seed,
        )
        scores = Xte @ W @ unseen_proto.T
        method_specs.append((method, scores, opt_audit))

    for method, scores, method_audit in method_specs:
        run_dir = output_dir / part["task"] / part["split_id"] / f"seed{seed}" / "linear" / method
        if (run_dir / "metrics.json").is_file() and (run_dir / "predictions.csv").is_file():
            metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
            pred = pd.read_csv(run_dir / "predictions.csv")
            records.append(metrics)
            prediction_frames.append(pred)
            continue
        metrics, pred, per_class = save_eval(
            run_dir, split, scores, method, "NoSMOTE_NoDB", part["task"],
            part["split_id"], seed, scorer="native",
        )
        metrics["prototype_status"] = PROTOTYPE_STATUS
        metrics["evaluation_status"] = "repeated_same_dataset_partitions_exploratory"
        metrics["optimizer_success"] = method_audit.get("optimizer_success", True)
        json_dump(method_audit, run_dir / "method_audit.json")
        json_dump(metrics, run_dir / "metrics.json")
        records.append(metrics)
        prediction_frames.append(pred)
    return records, prediction_frames


# =============================================================================
# 11. NEURAL ARM EXECUTION
# =============================================================================

PROTOTYPE_STATUS = "not_loaded"


def run_neural_arm(
    split: dict[str, Any], part: dict[str, Any], seed: int, arm: str,
    settings: dict[str, Any], proto: dict[int, np.ndarray], attribute_names: list[str],
    output_root: Path, save_models: bool,
):
    run_dir = output_root / part["task"] / part["split_id"] / f"seed{seed}" / "neural" / arm
    run_dir.mkdir(parents=True, exist_ok=True)
    complete_path = run_dir / "complete.json"
    if complete_path.is_file():
        complete = json.loads(complete_path.read_text(encoding="utf-8"))
        if complete.get("arm") == arm and int(complete.get("seed", -1)) == int(seed):
            cosine_run_dir = run_dir / "Cosine"
            scst_run_dir = run_dir / "SCST"
            if all((d / "metrics.json").is_file() and (d / "predictions.csv").is_file() for d in [cosine_run_dir, scst_run_dir]):
                return (
                    [json.loads((cosine_run_dir / "metrics.json").read_text(encoding="utf-8")),
                     json.loads((scst_run_dir / "metrics.json").read_text(encoding="utf-8"))],
                    [pd.read_csv(cosine_run_dir / "predictions.csv"),
                     pd.read_csv(scst_run_dir / "predictions.csv")],
                )
    model, extractor, semantic_extractor, history, train_audit = train_sdbt(
        split, seed, arm, settings, proto
    )
    history.to_csv(run_dir / "training_history.csv", index=False)
    json_dump(train_audit, run_dir / "training_audit.json")

    # Cosine inference.
    cosine_scores, _ = cosine_inference(semantic_extractor, split["X_test"], split["unseen"], proto)
    cosine_run_dir = run_dir / "Cosine"
    cosine_extra = embedding_ood_metrics(extractor, split, settings)
    cosine_metrics, cosine_pred, _ = save_eval(
        cosine_run_dir, split, cosine_scores, "SDBT", arm, part["task"],
        part["split_id"], seed, cosine_extra, scorer="Cosine",
    )
    cosine_metrics["scorer"] = "Cosine"
    cosine_metrics["prototype_status"] = PROTOTYPE_STATUS
    cosine_metrics["evaluation_status"] = "repeated_same_dataset_partitions_exploratory"
    cosine_metrics["seen_prototype_centered_rank"] = int(np.linalg.matrix_rank(
        prototype_matrix(proto, split["seen"]) - prototype_matrix(proto, split["seen"]).mean(axis=0, keepdims=True)
    ))
    json_dump(cosine_metrics, cosine_run_dir / "metrics.json")

    # SCST inference. The test set is not used to estimate attribute weights.
    scst_scores, _, weights, scst_audit = scst_inference(
        semantic_extractor, split, settings, proto, attribute_names
    )
    weights.to_csv(run_dir / "SCST_attribute_weights.csv", index=False)
    json_dump(scst_audit, run_dir / "SCST_method_audit.json")
    scst_run_dir = run_dir / "SCST"
    scst_metrics, scst_pred, _ = save_eval(
        scst_run_dir, split, scst_scores, "SDBT", arm, part["task"],
        part["split_id"], seed, cosine_extra, scorer="SCST",
    )
    scst_metrics["scorer"] = "SCST"
    scst_metrics["prototype_status"] = PROTOTYPE_STATUS
    scst_metrics["evaluation_status"] = "repeated_same_dataset_partitions_exploratory"
    scst_metrics["seen_prototype_centered_rank"] = scst_audit["seen_prototype_centered_rank"]
    scst_metrics["nonzero_attribute_weights"] = scst_audit["nonzero_attribute_weights"]
    json_dump(scst_metrics, scst_run_dir / "metrics.json")

    if save_models:
        model.save(run_dir / "model.keras")

    # Test overlap audit is reported after inference and never changes training.
    train_hashes = set(split["train_hashes"].astype(str))
    unseen_hashes = split["test_hashes"].astype(str)
    cross_overlap_rows = int(np.isin(unseen_hashes, list(train_hashes)).sum())
    overlap_audit = {
        "cross_seen_train_unseen_test_identical_feature_rows": cross_overlap_rows,
        "unseen_test_duplicate_feature_rows_preserved": int(pd.Series(unseen_hashes).duplicated(keep="first").sum()),
        "overlap_used_for_training_or_model_selection": False,
    }
    json_dump(overlap_audit, run_dir / "post_inference_overlap_audit.json")

    # Add overlap counts to returned metrics (post-inference diagnostic only).
    for rec, rec_dir in [(cosine_metrics, cosine_run_dir), (scst_metrics, scst_run_dir)]:
        rec.update(overlap_audit)
        json_dump(rec, rec_dir / "metrics.json")
    json_dump({
        "complete": True, "arm": arm, "seed": int(seed),
        "task": part["task"], "split_id": part["split_id"],
        "scorers": ["Cosine", "SCST"],
    }, complete_path)
    return [cosine_metrics, scst_metrics], [cosine_pred, scst_pred]


# =============================================================================
# 12. SUMMARIES, PAIRED TESTS AND INTEGRITY REPORTS
# =============================================================================


def holm_adjust(p_values: list[float]) -> list[float]:
    if not p_values:
        return []
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running = 0.0
    m = len(p)
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * p[idx])
        running = max(running, val)
        adjusted[idx] = running
    return adjusted.tolist()


def summarize_results(results: pd.DataFrame, output_dir: Path):
    if results.empty:
        return
    metric_cols = [
        c for c in ["accuracy", "balanced_accuracy", "macro_f1", "macro_precision",
                    "macro_recall", "mcc", "ood_auroc", "ood_auprc",
                    "ood_fpr_seen_at_validation_threshold", "ood_tpr_unseen_at_validation_threshold"]
        if c in results.columns
    ]
    results.to_csv(output_dir / "01_run_metrics.csv", index=False)

    group_cols = ["task", "split_id", "configuration", "method", "scorer"]
    per_split = results.groupby(group_cols, dropna=False)[metric_cols].agg(["mean", "std"]).reset_index()
    per_split.to_csv(output_dir / "02_per_split_summary.csv", index=False)

    seed_means = results.groupby(["task", "configuration", "method", "scorer", "seed"], dropna=False)[metric_cols].mean().reset_index()
    seed_means.to_csv(output_dir / "03_seed_level_equal_partition_means.csv", index=False)

    uncertainty_rows = []
    for keys, group in seed_means.groupby(["task", "configuration", "method", "scorer"], dropna=False):
        row = dict(zip(["task", "configuration", "method", "scorer"], keys))
        for metric in metric_cols:
            values = group[metric].dropna().to_numpy(dtype=float)
            n = len(values)
            mean = float(np.mean(values)) if n else np.nan
            sd = float(np.std(values, ddof=1)) if n > 1 else np.nan
            if n > 1:
                half = float(student_t.ppf(0.975, df=n - 1) * sd / np.sqrt(n))
            else:
                half = np.nan
            row[f"{metric}_mean"] = mean
            row[f"{metric}_sd_across_seed_level_partition_means"] = sd
            row[f"{metric}_ci95_low"] = max(0.0, mean - half) if metric != "mcc" and np.isfinite(half) else (mean - half if np.isfinite(half) else np.nan)
            row[f"{metric}_ci95_high"] = min(1.0, mean + half) if metric != "mcc" and np.isfinite(half) else (mean + half if np.isfinite(half) else np.nan)
            row[f"{metric}_n_seeds"] = n
        uncertainty_rows.append(row)
    pd.DataFrame(uncertainty_rows).to_csv(output_dir / "04_seed_level_uncertainty.csv", index=False)

    # Paired differences are first averaged across seeds within each partition.
    paired_specs = []
    neural = results[(results["method"] == "SDBT") & results["scorer"].isin(["Cosine", "SCST"])]
    for arm in NEURAL_ARMS:
        paired_specs.append((f"SCST_minus_Cosine__{arm}",
                             {"configuration": arm, "scorer": "SCST"},
                             {"configuration": arm, "scorer": "Cosine"}))
    for scorer in ["Cosine", "SCST"]:
        paired_specs.append((f"DB_minus_NoDB__{scorer}_NoSMOTE",
                             {"configuration": "NoSMOTE_DB", "scorer": scorer},
                             {"configuration": "NoSMOTE_NoDB", "scorer": scorer}))
        paired_specs.append((f"DB_minus_NoDB__{scorer}_SMOTE",
                             {"configuration": "SMOTE_DB", "scorer": scorer},
                             {"configuration": "SMOTE_NoDB", "scorer": scorer}))
        paired_specs.append((f"SMOTE_minus_NoSMOTE__{scorer}_NoDB",
                             {"configuration": "SMOTE_NoDB", "scorer": scorer},
                             {"configuration": "NoSMOTE_NoDB", "scorer": scorer}))
        paired_specs.append((f"SMOTE_minus_NoSMOTE__{scorer}_DB",
                             {"configuration": "SMOTE_DB", "scorer": scorer},
                             {"configuration": "NoSMOTE_DB", "scorer": scorer}))

    pair_rows = []
    test_rows = []
    for task in sorted(results.task.unique()):
        task_neural = neural[neural.task == task]
        for label, left_filter, right_filter in paired_specs:
            left = task_neural
            right = task_neural
            for k, v in left_filter.items():
                left = left[left[k] == v]
            for k, v in right_filter.items():
                right = right[right[k] == v]
            if left.empty or right.empty:
                continue
            merged = left.merge(
                right,
                on=["task", "split_id", "seed"],
                suffixes=("_left", "_right"),
                validate="one_to_one",
            )
            for metric in ["accuracy", "balanced_accuracy", "macro_f1", "mcc"]:
                # After merge, overlapping metric columns have _left/_right suffixes.
                # The original check `metric not in merged` silently skipped all deltas.
                left_col, right_col = f"{metric}_left", f"{metric}_right"
                if left_col not in merged.columns or right_col not in merged.columns:
                    continue
                merged[f"delta_{metric}"] = merged[left_col] - merged[right_col]
            merged["comparison"] = label
            pair_rows.extend(merged[["task", "split_id", "seed", "comparison"] + [f"delta_{m}" for m in ["accuracy", "balanced_accuracy", "macro_f1", "mcc"] if f"delta_{m}" in merged]].to_dict("records"))
            for metric in ["accuracy", "balanced_accuracy", "macro_f1", "mcc"]:
                col = f"delta_{metric}"
                if col not in merged:
                    continue
                by_split = merged.groupby("split_id")[col].mean()
                vals = by_split.to_numpy(dtype=float)
                if len(vals) >= 2 and not np.allclose(vals, 0):
                    try:
                        pval = float(wilcoxon(vals, alternative="two-sided", zero_method="wilcox", method="auto").pvalue)
                    except Exception:
                        pval = np.nan
                else:
                    pval = 1.0 if len(vals) else np.nan
                test_rows.append({
                    "task": task,
                    "comparison": label,
                    "metric": metric,
                    "number_of_partitions": int(len(vals)),
                    "mean_partition_delta": float(np.mean(vals)) if len(vals) else np.nan,
                    "median_partition_delta": float(np.median(vals)) if len(vals) else np.nan,
                    "wilcoxon_p_uncorrected": pval,
                })
    pair_columns = ["task", "split_id", "seed", "comparison"] + [
        f"delta_{m}" for m in ["accuracy", "balanced_accuracy", "macro_f1", "mcc"]
    ]
    pd.DataFrame(pair_rows, columns=pair_columns).to_csv(
        output_dir / "05_paired_comparisons_by_split_seed.csv", index=False
    )
    test_columns = ["task", "comparison", "metric", "number_of_partitions",
                    "mean_partition_delta", "median_partition_delta", "wilcoxon_p_uncorrected"]
    tests = pd.DataFrame(test_rows, columns=test_columns)
    if not tests.empty:
        tests["wilcoxon_p_holm_within_task_metric_family"] = np.nan
        for task in tests.task.unique():
            for metric in tests.metric.unique():
                idx = tests.index[(tests.task == task) & (tests.metric == metric)]
                vals = tests.loc[idx, "wilcoxon_p_uncorrected"].fillna(1.0).tolist()
                tests.loc[idx, "wilcoxon_p_holm_within_task_metric_family"] = holm_adjust(vals)
    tests.to_csv(output_dir / "06_paired_partition_tests.csv", index=False)


def write_integrity_report(
    output_dir: Path, df: pd.DataFrame, raw_sha: str, parts: list[dict[str, Any]],
    seeds: list[int], results: pd.DataFrame, prototype_status: str, settings: dict[str, Any], mode: str,
):
    neural_expected = len(parts) * len(seeds) * len(NEURAL_ARMS) * 2 if mode in {"pilot", "full"} else 0
    linear_expected = (
        sum(3 if len(p["seen"]) == 2 else 5 for p in parts) * len(seeds)
        if mode in {"pilot", "full", "linear-only"} else 0
    )
    neural_observed = int(((results.method == "SDBT") & results.scorer.isin(["Cosine", "SCST"])).sum()) if not results.empty else 0
    linear_observed = int(results[results.method.isin(LINEAR_METHODS)].shape[0]) if not results.empty else 0
    evaluation_keys = ["task", "split_id", "seed", "configuration", "method", "scorer"]
    expected_keys = set()
    for part in parts:
        for seed in seeds:
            if mode in {"pilot", "full", "linear-only"}:
                methods = (["Ridge_Cosine", "ESZSL", "DEVISE_Linear"]
                           if len(part["seen"]) == 2 else LINEAR_METHODS)
                for method in methods:
                    expected_keys.add((part["task"], part["split_id"], int(seed),
                                       "NoSMOTE_NoDB", method, "native"))
            if mode in {"pilot", "full"}:
                for arm in NEURAL_ARMS:
                    for scorer in ("Cosine", "SCST"):
                        expected_keys.add((part["task"], part["split_id"], int(seed),
                                           arm, "SDBT", scorer))
    observed_tuples = [tuple(row) for row in results[evaluation_keys].itertuples(index=False, name=None)]
    observed_keys = set(observed_tuples)
    missing_keys = expected_keys - observed_keys
    unexpected_keys = observed_keys - expected_keys
    duplicate_count = len(observed_tuples) - len(observed_keys)
    metrics_finite = (
        not results.empty
        and np.isfinite(results[["accuracy", "balanced_accuracy", "macro_f1", "mcc"]]
                        .to_numpy(dtype=float)).all()
    )
    metrics_in_range = (
        not results.empty
        and results[["accuracy", "balanced_accuracy", "macro_f1"]]
                   .apply(lambda v: v.between(0.0, 1.0).all()).all()
        and results["mcc"].between(-1.0, 1.0).all()
    )
    passed = (
        len(results) == len(expected_keys) == neural_expected + linear_expected
        and neural_observed == neural_expected and linear_observed == linear_expected
        and not missing_keys and not unexpected_keys and duplicate_count == 0
        and bool(metrics_finite) and bool(metrics_in_range)
    )
    report = {
        "status": "PASS" if passed else "INCOMPLETE_OR_FAILED",
        "unique_expected_evaluation_keys": len(expected_keys),
        "unique_observed_evaluation_keys": len(observed_keys),
        "duplicate_evaluation_keys": duplicate_count,
        "missing_evaluation_keys": [list(k) for k in sorted(missing_keys)],
        "unexpected_evaluation_keys": [list(k) for k in sorted(unexpected_keys)],
        "primary_metrics_all_finite": bool(metrics_finite),
        "primary_metrics_in_valid_range": bool(metrics_in_range),
        "confidence_interval_interpretation": "5-seed intervals are run-to-run variation on reused category partitions, not independent population-generalization confidence intervals",
        "protocol": "split_safe_seen_only_curation_six_primary_plus_four_benign_aware",
        "dataset_sha256": raw_sha,
        "raw_rows": int(len(df)),
        "raw_feature_count": 470,
        "partitions": parts,
        "seeds": seeds,
        "expected_neural_evaluations": neural_expected,
        "observed_neural_evaluations": neural_observed,
        "expected_linear_evaluations": linear_expected,
        "observed_linear_evaluations": linear_observed,
        "total_expected_metric_rows": neural_expected + linear_expected,
        "total_observed_metric_rows": int(len(results)),
        "global_label_aware_curation_applied": False,
        "within_split_seen_only_curation": True,
        "unseen_rows_modified_or_removed": False,
        "scaler_fit_scope": "seen_training_only",
        "smote_fit_scope": "seen_training_only",
        "density_fit_scope": "original_seen_training_only",
        "early_stopping_scope": "seen_validation_only",
        "scst_weight_scope": "seen_prototypes_and_seen_validation_only",
        "unseen_labels_used_for_training_or_tuning": False,
        "unseen_labels_used_for_final_metrics_only": True,
        "prototype_status": prototype_status,
        "predictions_checked_per_evaluation_on_ingest": True,
        "historical_prototypes_used": prototype_status == "historical_unvalidated_V7V8",
        "user_review_metadata_present": prototype_status == "user_reviewed_documented_not_independently_verified",
        "independent_prototype_validation_claim_permitted": False,
        "same_dataset_partitions_previously_inspected_in_V7_V8": True,
        "confirmatory_independent_test_claim_permitted": False,
        "recommended_interpretation": (
            "Reproducibility/sensitivity benchmark on the already inspected CICMalDroid2020 "
            "dataset. Independent confirmation requires a genuinely separate dataset or "
            "previously untouched external test source with a harmonized feature schema."
        ),
        "settings": settings,
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": __import__("sklearn").__version__,
        "tensorflow": None if tf is None else tf.__version__,
    }
    json_dump(report, output_dir / "07_integrity_and_reproducibility.json")
    if report["status"] != "PASS":
        raise RuntimeError("Integrity check failed. Inspect 07_integrity_and_reproducibility.json")


# =============================================================================
# 13. MAIN RUNNER
# =============================================================================


def run_experiment(args):
    global PROTOTYPE_STATUS
    csv_path = Path(args.csv).expanduser().resolve()
    df, feature_cols, raw_sha = load_and_validate_dataset(csv_path, args.allow_hash_mismatch)
    attribute_names, proto, PROTOTYPE_STATUS = load_prototypes(
        Path(args.prototype_csv) if args.prototype_csv else None,
        args.allow_historical_prototypes,
        args.confirm_prototype_review,
    )
    settings = dict(DEFAULT_SETTINGS)
    settings["max_epochs"] = int(args.max_epochs)
    settings["batch_size"] = int(args.batch_size)

    if args.mode == "pilot":
        parts = build_partitions("primary")[:1]
        seeds = [42]
        run_task = "pilot_primary_S01_seed42"
    else:
        parts = build_partitions(args.task)
        seeds = list(args.seeds)
        run_task = args.task

    if args.mode in {"pilot", "full"}:
        require_tensorflow()
    elif args.mode == "linear-only" and not parts:
        raise ValueError("No partitions selected")

    out_root = Path(args.output_root).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    if args.run_dir:
        run_dir = Path(args.run_dir).expanduser().resolve()
        if run_dir.exists() and not args.resume:
            raise FileExistsError(f"Run directory already exists. Add --resume to continue: {run_dir}")
        run_dir.mkdir(parents=True, exist_ok=True)
    else:
        run_dir = out_root / f"V9_Final_{args.mode}_{run_task}_{utc_stamp()}"
        run_dir.mkdir(parents=True, exist_ok=False)

    # Save raw-data audit and frozen protocol files.
    inventory = build_feature_inventory(df[feature_cols])
    inventory.to_csv(run_dir / "00_feature_inventory.csv", index=False)
    make_feature_annotation_template(feature_cols).to_csv(
        run_dir / "00_feature_semantic_annotation_template_BLANK.csv", index=False
    )
    make_prototype_review_template().to_csv(
        run_dir / "00_semantic_prototype_review_template.csv", index=False
    )
    duplicate_audit = duplicate_conflict_audit(df, feature_cols)
    json_dump(duplicate_audit, run_dir / "00_duplicate_conflict_audit.json")
    pd.DataFrame([
        {"task": p["task"], "split_id": p["split_id"],
         "seen": "+".join(CLASS_NAMES[c] for c in p["seen"]),
         "unseen": "+".join(CLASS_NAMES[c] for c in p["unseen"])}
        for p in parts
    ]).to_csv(run_dir / "00_partitions.csv", index=False)

    contract = {
        "experiment_name": "DB-ZSL V9 Final Experiment Executor - double-audited fair factorial",
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "mode": args.mode,
        "task": run_task,
        "dataset_path": str(csv_path),
        "dataset_sha256": raw_sha,
        "prototype_status": PROTOTYPE_STATUS,
        "attribute_names": attribute_names,
        "prototypes": {str(k): np.asarray(v).tolist() for k, v in proto.items()},
        "partitions": parts,
        "seeds": seeds,
        "neural_arms": NEURAL_ARMS,
        "neural_scorers": ["Cosine", "SCST"],
        "linear_methods": LINEAR_METHODS,
        "settings": settings,
        "data_policy": {
            "global_label_aware_cleaning": False,
            "split_level_seen_only_conflict_and_duplicate_curation": True,
            "unseen_test_preserved_unchanged": True,
            "scaler_fit_seen_training_only": True,
            "smote_seen_training_only": True,
            "density_fit_original_seen_training_only": True,
            "unseen_labels_used_for_training_or_tuning": False,
        },
        "interpretation_boundary": (
            "Same CICMalDroid2020 unseen class partitions were inspected in prior V7/V8 work. "
            "These runs are not independent confirmatory evidence. Historical prototypes "
            "remain unvalidated unless a reviewed prototype file is supplied. "
            "This executor implements standard strict-ZSL primary and Benign-aware tasks; "
            "GZSL and cross-dataset validation are NOT implemented."
        ),
    }
    contract_path = run_dir / "00_experiment_contract.json"
    if args.resume and contract_path.is_file():
        existing_contract = json.loads(contract_path.read_text(encoding="utf-8"))
        if existing_contract != contract:
            raise ValueError("Existing run contract does not match this invocation; refusing unsafe resume")
    else:
        json_dump(contract, contract_path)

    log("V9 run started", "mode=", args.mode, "task=", run_task)
    log("Dataset SHA-256:", raw_sha)
    log("Prototype status:", PROTOTYPE_STATUS)
    log("TensorFlow:", None if tf is None else tf.__version__)
    if tf is not None:
        log("TensorFlow devices:", [d.name for d in tf.config.list_physical_devices()])
    log("Partitions:", len(parts), "Seeds:", seeds)

    all_metrics = []
    all_per_class_rows = []
    all_split_audits = []
    prediction_csv = run_dir / "02_all_predictions.csv"
    # Aggregated predictions are derived from per-method records, which are
    # preserved in runs/. Rebuild this CSV on every invocation, including resume,
    # so interrupted aggregator writes cannot duplicate rows.
    if prediction_csv.exists():
        prediction_csv.unlink()
    predictions_started = False

    def ingest_predictions(frames, records, current_split):
        nonlocal predictions_started
        if len(frames) != len(records):
            raise AssertionError("Metrics / predictions evaluation-count mismatch")
        expected_ids = np.asarray(current_split["test_row_ids"], dtype=int)
        expected_labels = np.asarray(current_split["y_test"], dtype=int)
        permitted = set(current_split["unseen"])
        for pred, record in zip(frames, records):
            if pred.empty:
                raise AssertionError("Empty predictions cannot be aggregated")
            ids = pred["sample_row_id"].to_numpy(dtype=int)
            y_true = pred["true_class_id"].to_numpy(dtype=int)
            y_pred = pred["pred_class_id"].to_numpy(dtype=int)
            if not np.array_equal(ids, expected_ids) or not np.array_equal(y_true, expected_labels):
                raise AssertionError("Prediction file does not cover the exact unseen test rows")
            if not set(np.unique(y_pred)).issubset(permitted):
                raise AssertionError("Predictions contain a forbidden or unknown class")
            for name in ["task", "split_id", "seed", "configuration", "method", "scorer"]:
                if pred[name].nunique() != 1 or str(pred[name].iloc[0]) != str(record[name]):
                    raise AssertionError(f"Prediction / metric identity mismatch: {name}")
            observed, per_class, _ = calculate_metrics(y_true, y_pred, current_split["unseen"])
            for metric in ["accuracy", "balanced_accuracy", "macro_f1", "mcc",
                           "macro_precision", "macro_recall"]:
                if abs(float(observed[metric]) - float(record[metric])) > 1e-9:
                    raise AssertionError(f"Recalculated metric mismatch: {metric}")
            score_cols = [name for name in pred.columns if name.startswith("score_")]
            if not score_cols or not np.isfinite(pred[score_cols].to_numpy(dtype=float)).all():
                raise AssertionError("Missing or non-finite class-score columns")
            # Different splits expose different two-class score columns.
            # A stable global column order is mandatory when appending CSVs.
            global_score_cols = [f"score_{CLASS_NAMES[c]}" for c in ALL_CLASS_IDS]
            stable_cols = ["task", "split_id", "seed", "configuration", "method",
                           "scorer", "sample_row_id", "true_class_id", "pred_class_id"] + global_score_cols
            pred.reindex(columns=stable_cols).to_csv(
                prediction_csv, mode="a", index=False, header=not predictions_started
            )
            predictions_started = True
            for name in ["task", "split_id", "seed", "configuration", "method", "scorer"]:
                per_class[name] = pred[name].iloc[0]
            all_per_class_rows.append(per_class)
    for part in parts:
        for seed in seeds:
            tic = time.perf_counter()
            split = prepare_split(df, feature_cols, part, seed, settings)
            split["audit"]["seed"] = seed
            all_split_audits.append(split["audit"])

            if args.mode in {"full", "pilot", "linear-only"}:
                linear_records, linear_preds = run_linear_baselines(
                    split, part, seed, settings, proto, run_dir / "runs"
                )
                all_metrics.extend(linear_records)
                ingest_predictions(linear_preds, linear_records, split)

            if args.mode in {"full", "pilot"}:
                for arm in NEURAL_ARMS:
                    neural_records, neural_preds = run_neural_arm(
                        split, part, seed, arm, settings, proto, attribute_names,
                        run_dir / "runs", args.save_models,
                    )
                    all_metrics.extend(neural_records)
                    ingest_predictions(neural_preds, neural_records, split)
                    log(part["split_id"], "seed", seed, arm, "complete")

            log(part["split_id"], "seed", seed, "finished in", f"{time.perf_counter()-tic:.1f}s")
            del split
            if tf is not None:
                tf.keras.backend.clear_session()
            gc.collect()

    results = pd.DataFrame(all_metrics)
    results.to_csv(run_dir / "01_run_metrics.csv", index=False)
    pd.DataFrame(all_split_audits).to_csv(run_dir / "03_split_curation_audits.csv", index=False)

    if not results.empty:
        if all_per_class_rows:
            pd.concat(all_per_class_rows, ignore_index=True).to_csv(
                run_dir / "04_per_class_metrics_all_runs.csv", index=False
            )
        summarize_results(results, run_dir)

    write_integrity_report(run_dir, df, raw_sha, parts, seeds, results, PROTOTYPE_STATUS, settings, args.mode)
    log("V9 run finished. Output:", run_dir)
    if args.mode == "full":
        log("IMPORTANT: Full run completion does not establish independent confirmation or validate historical prototypes.")
        log("IMPORTANT: GZSL and external-dataset experiments are not implemented in this suite.")
    return run_dir


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", required=True, help="Path to original CICMalDroid2020 CSV")
    parser.add_argument("--output-root", default="V9_Final_Results", help="Output directory root")
    parser.add_argument("--run-dir", default=None, help="Optional fixed run directory; use with --resume after interruption")
    parser.add_argument("--resume", action="store_true", help="Resume completed split/seed/arm jobs from an existing --run-dir")
    parser.add_argument("--mode", choices=["audit", "linear-only", "pilot", "full"], default="audit")
    parser.add_argument("--task", choices=["primary", "benign", "both"], default="both")
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--max-epochs", type=int, default=DEFAULT_SETTINGS["max_epochs"])
    parser.add_argument("--batch-size", type=int, default=DEFAULT_SETTINGS["batch_size"])
    parser.add_argument("--prototype-csv", default=None, help="Reviewed long-format class prototype CSV")
    parser.add_argument("--confirm-prototype-review", action="store_true", help="Confirm manual review of every prototype row")
    parser.add_argument("--allow-historical-prototypes", action="store_true", help="Explicitly allow exploratory use of historical unvalidated V7/V8 prototypes")
    parser.add_argument("--allow-hash-mismatch", action="store_true", help="Bypass original dataset hash check only after independent verification")
    parser.add_argument("--save-models", action="store_true", help="Save trained Keras models; increases output size")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.resume and not args.run_dir:
        raise ValueError("--resume requires an explicit existing --run-dir")
    if args.mode != "audit":
        if args.max_epochs < 1 or args.batch_size < 1:
            raise ValueError("--max-epochs and --batch-size must be positive")
        if args.mode != "pilot" and (not args.seeds or len(set(args.seeds)) != len(args.seeds)):
            raise ValueError("--seeds must be a non-empty list of unique integers")
    csv_path = Path(args.csv).expanduser().resolve()
    if args.mode == "audit":
        run_audit(csv_path, Path(args.output_root), args.allow_hash_mismatch)
    else:
        run_experiment(args)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        log("RUN FAILED:", repr(exc))
        raise
