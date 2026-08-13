# -*- coding: utf-8 -*-
"""
Azraq Predictive Drilling Model v2
=================================
Field-specific, engineer-reviewed decision support for Azraq K-1/K-2/K-3.

Key design controls
-------------------
1. Uses real Azraq merged/report-event data; no synthetic labels.
2. Uses leave-one-well-out (LOWO) validation, never random depth-row splits.
3. Keeps provenance of measured/log/report-average inputs.
4. Separates ROP regression from next-20-m event classification.
5. Reports uncertainty/limitations rather than presenting prototype risk models
   as production-ready.
6. Does not recommend operating values outside the observed Azraq envelope.
7. Avoids target leakage by excluding the ROP target from ROP predictors and
   excluding all event target columns from classifier predictors.

Expected input
--------------
Azraq_Three_Well_Report_Event_Model_Dataset.csv

Outputs
-------
outputs/
  lowo_metrics.csv
  event_threshold_metrics.csv
  feature_importance_*.csv
  predictions_*.csv
  azraq_model_summary.json
  models/*.joblib

NOTE
----
This model is for engineering decision support/shadow-mode validation. It is
not an autonomous rig-control system.
"""

from __future__ import annotations

import json
import math
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

warnings.filterwarnings("ignore")

RANDOM_STATE = 42

TARGET_ROP = "report_avg_rop_m_hr"
EVENT_TARGETS = [
    "tight_hole_event_next_20m",
    "loss_event_next_20m",
    "bit_dysfunction_next_20m",
]

ID_COLS = ["well_name", "depth_m"]

CATEGORICAL_FEATURES = [
    "formation",
    "hole_section_report",
    "mud_system_report",
    "bit_run_type_report",
]

BASE_NUMERIC = [
    "depth_m",
    "bit_no_report",
    "bha_no_report",
    "bit_run_progress_frac",
    "inclination_deg_report_interp",
    "gr_api",
    "res_deep_ohmm",
    "res_medium_ohmm",
    "res_shallow_ohmm",
    "density_gcc",
    "neutron_raw",
    "sonic_usft",
    "caliper_in",
    "report_avg_wob",
    "report_avg_rpm",
    "report_avg_torque_kft_lb",
    "report_avg_spp_psi",
    "report_avg_flow_gpm",
]

# For next-20-m event warning, current ROP is an admissible real-time signal.
EVENT_NUMERIC = BASE_NUMERIC + [TARGET_ROP]


def load_data(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = set(ID_COLS + CATEGORICAL_FEATURES + BASE_NUMERIC + [TARGET_ROP] + EVENT_TARGETS)
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df = df.copy()
    df["well_name"] = df["well_name"].astype(str).str.strip()
    df = df.sort_values(["well_name", "depth_m"]).reset_index(drop=True)

    for c in EVENT_TARGETS:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0).astype(int).clip(0, 1)

    return df


def add_causal_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create depth-causal features only: all rolling statistics are shifted by one
    sample within each well, so the current row is not used to construct its
    own historical trend.
    """
    out = df.copy()

    # Physically interpretable ratios; units are retained in source columns.
    out["torque_wob_ratio"] = out["report_avg_torque_kft_lb"] / (out["report_avg_wob"].abs() + 1e-6)
    out["spp_flow_ratio"] = out["report_avg_spp_psi"] / (out["report_avg_flow_gpm"].abs() + 1e-6)
    out["rop_wob_ratio"] = out[TARGET_ROP] / (out["report_avg_wob"].abs() + 1e-6)
    out["rop_rpm_ratio"] = out[TARGET_ROP] / (out["report_avg_rpm"].abs() + 1e-6)

    # Caliper excess is useful when bit/hole-size context is unavailable.
    # It is intentionally not called "washout" because nominal bit size is not
    # consistently available in this merged table.
    out["caliper_depth_gradient"] = (
        out.groupby("well_name", sort=False)["caliper_in"].diff()
        / out.groupby("well_name", sort=False)["depth_m"].diff().replace(0, np.nan)
    )

    history_cols = [
        TARGET_ROP,
        "report_avg_wob",
        "report_avg_rpm",
        "report_avg_torque_kft_lb",
        "report_avg_spp_psi",
        "report_avg_flow_gpm",
        "gr_api",
        "res_deep_ohmm",
    ]

    for col in history_cols:
        g = out.groupby("well_name", sort=False)[col]
        out[f"{col}_delta_prev"] = g.diff().shift(1)
        for win in (5, 20):
            out[f"{col}_mean_prev_{win}"] = g.transform(
                lambda s: s.shift(1).rolling(win, min_periods=2).mean()
            )
            out[f"{col}_std_prev_{win}"] = g.transform(
                lambda s: s.shift(1).rolling(win, min_periods=2).std()
            )

    # Distance to next formation top, derived from known formation boundaries.
    # This is legitimate only when offset/approved prognosis tops are available.
    out["distance_to_next_formation_change_m"] = np.nan
    for well, idx in out.groupby("well_name", sort=False).groups.items():
        sub = out.loc[idx]
        formation_change = sub["formation"].ne(sub["formation"].shift(-1))
        change_depths = sub.loc[formation_change, "depth_m"].to_numpy()
        depths = sub["depth_m"].to_numpy()
        pos = np.searchsorted(change_depths, depths, side="left")
        next_depth = np.where(pos < len(change_depths), change_depths[np.minimum(pos, len(change_depths)-1)], np.nan)
        out.loc[idx, "distance_to_next_formation_change_m"] = np.maximum(next_depth - depths, 0)

    return out


def make_preprocessor(numeric_features, categorical_features):
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer(
        [
            ("num", num_pipe, numeric_features),
            ("cat", cat_pipe, categorical_features),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def safe_auc(y_true, proba):
    return roc_auc_score(y_true, proba) if len(np.unique(y_true)) == 2 else np.nan


def safe_ap(y_true, proba):
    return average_precision_score(y_true, proba) if np.sum(y_true) > 0 else np.nan


def threshold_metrics(y_true, proba, thresholds=(0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80)):
    rows = []
    for t in thresholds:
        pred = (proba >= t).astype(int)
        rows.append({
            "threshold": t,
            "precision": precision_score(y_true, pred, zero_division=0),
            "recall": recall_score(y_true, pred, zero_division=0),
            "f1": f1_score(y_true, pred, zero_division=0),
            "balanced_accuracy": balanced_accuracy_score(y_true, pred),
            "alerts": int(pred.sum()),
            "true_events": int(np.sum(y_true)),
        })
    return pd.DataFrame(rows)


def extract_feature_importance(pipe: Pipeline) -> pd.DataFrame:
    prep = pipe.named_steps["prep"]
    model = pipe.named_steps["model"]
    names = prep.get_feature_names_out()
    imp = model.feature_importances_
    return (
        pd.DataFrame({"feature": names, "importance": imp})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )


def run_lowo_rop(df: pd.DataFrame, outdir: Path):
    # Strictly exclude current ROP and ROP-derived features from predictors.
    causal_numeric = [
        c for c in df.columns
        if (
            c in BASE_NUMERIC
            or c.endswith("_delta_prev")
            or c.endswith("_mean_prev_5")
            or c.endswith("_std_prev_5")
            or c.endswith("_mean_prev_20")
            or c.endswith("_std_prev_20")
            or c == "distance_to_next_formation_change_m"
            or c in ["torque_wob_ratio", "spp_flow_ratio", "caliper_depth_gradient"]
        )
        and not c.startswith(TARGET_ROP)
        and c not in EVENT_TARGETS
    ]
    causal_numeric = list(dict.fromkeys(causal_numeric))

    rows = []
    preds_all = []
    feature_imps = []

    for test_well in sorted(df["well_name"].unique()):
        train = df[df["well_name"] != test_well].dropna(subset=[TARGET_ROP]).copy()
        test = df[df["well_name"] == test_well].dropna(subset=[TARGET_ROP]).copy()

        X_train = train[causal_numeric + CATEGORICAL_FEATURES]
        y_train = train[TARGET_ROP]
        X_test = test[causal_numeric + CATEGORICAL_FEATURES]
        y_test = test[TARGET_ROP]

        pipe = Pipeline([
            ("prep", make_preprocessor(causal_numeric, CATEGORICAL_FEATURES)),
            ("model", ExtraTreesRegressor(
                n_estimators=450,
                min_samples_leaf=5,
                max_features=0.8,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            )),
        ])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)

        rmse = math.sqrt(mean_squared_error(y_test, pred))
        rows.append({
            "model": "ROP",
            "held_out_well": test_well,
            "n_test": len(test),
            "MAE": mean_absolute_error(y_test, pred),
            "RMSE": rmse,
            "R2": r2_score(y_test, pred),
        })

        p = test[["well_name", "depth_m", "formation", TARGET_ROP]].copy()
        p["predicted_rop_m_hr"] = pred
        p["residual_m_hr"] = p[TARGET_ROP] - p["predicted_rop_m_hr"]
        preds_all.append(p)

        fi = extract_feature_importance(pipe).head(40)
        fi["held_out_well"] = test_well
        feature_imps.append(fi)

        joblib.dump(pipe, outdir / "models" / f"rop_train_without_{test_well.replace(' ', '_')}.joblib")

    pd.concat(preds_all, ignore_index=True).to_csv(outdir / "predictions_rop_lowo.csv", index=False)
    pd.concat(feature_imps, ignore_index=True).to_csv(outdir / "feature_importance_rop.csv", index=False)
    return pd.DataFrame(rows)


def run_lowo_events(df: pd.DataFrame, outdir: Path):
    # Event models can use current ROP because the target is an event in the NEXT 20 m.
    engineered = [
        c for c in df.columns
        if (
            c in EVENT_NUMERIC
            or c.endswith("_delta_prev")
            or c.endswith("_mean_prev_5")
            or c.endswith("_std_prev_5")
            or c.endswith("_mean_prev_20")
            or c.endswith("_std_prev_20")
            or c in [
                "distance_to_next_formation_change_m",
                "torque_wob_ratio",
                "spp_flow_ratio",
                "rop_wob_ratio",
                "rop_rpm_ratio",
                "caliper_depth_gradient",
            ]
        )
        and c not in EVENT_TARGETS
    ]
    engineered = list(dict.fromkeys(engineered))

    metrics = []
    threshold_tables = []
    preds_all = []
    feature_imps = []

    for target in EVENT_TARGETS:
        for test_well in sorted(df["well_name"].unique()):
            train = df[df["well_name"] != test_well].copy()
            test = df[df["well_name"] == test_well].copy()

            # A held-out well with no positives can still be scored for false alarms,
            # but ROC-AUC/AP are undefined. Likewise, if the training set has only one
            # class the fold is not trainable.
            if train[target].nunique() < 2:
                metrics.append({
                    "model": target,
                    "held_out_well": test_well,
                    "n_test": len(test),
                    "positives_test": int(test[target].sum()),
                    "ROC_AUC": np.nan,
                    "PR_AUC": np.nan,
                    "precision_at_0.5": np.nan,
                    "recall_at_0.5": np.nan,
                    "F1_at_0.5": np.nan,
                    "balanced_accuracy_at_0.5": np.nan,
                    "status": "NOT_TRAINABLE_SINGLE_CLASS_TRAIN",
                })
                continue

            X_train = train[engineered + CATEGORICAL_FEATURES]
            y_train = train[target]
            X_test = test[engineered + CATEGORICAL_FEATURES]
            y_test = test[target]

            pipe = Pipeline([
                ("prep", make_preprocessor(engineered, CATEGORICAL_FEATURES)),
                ("model", ExtraTreesClassifier(
                    n_estimators=500,
                    min_samples_leaf=3,
                    max_features=0.8,
                    class_weight="balanced_subsample",
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                )),
            ])
            pipe.fit(X_train, y_train)
            proba = pipe.predict_proba(X_test)[:, 1]
            pred = (proba >= 0.5).astype(int)

            metrics.append({
                "model": target,
                "held_out_well": test_well,
                "n_test": len(test),
                "positives_test": int(y_test.sum()),
                "ROC_AUC": safe_auc(y_test, proba),
                "PR_AUC": safe_ap(y_test, proba),
                "precision_at_0.5": precision_score(y_test, pred, zero_division=0),
                "recall_at_0.5": recall_score(y_test, pred, zero_division=0),
                "F1_at_0.5": f1_score(y_test, pred, zero_division=0),
                "balanced_accuracy_at_0.5": balanced_accuracy_score(y_test, pred),
                "status": "OK" if y_test.nunique() == 2 else "HELD_OUT_WELL_SINGLE_CLASS",
            })

            tm = threshold_metrics(y_test.to_numpy(), proba)
            tm["model"] = target
            tm["held_out_well"] = test_well
            threshold_tables.append(tm)

            p = test[["well_name", "depth_m", "formation", target]].copy()
            p["probability"] = proba
            preds_all.append(p)

            fi = extract_feature_importance(pipe).head(40)
            fi["model"] = target
            fi["held_out_well"] = test_well
            feature_imps.append(fi)

            joblib.dump(pipe, outdir / "models" / f"{target}_train_without_{test_well.replace(' ', '_')}.joblib")

    if threshold_tables:
        pd.concat(threshold_tables, ignore_index=True).to_csv(outdir / "event_threshold_metrics.csv", index=False)
    if preds_all:
        pd.concat(preds_all, ignore_index=True).to_csv(outdir / "predictions_events_lowo.csv", index=False)
    if feature_imps:
        pd.concat(feature_imps, ignore_index=True).to_csv(outdir / "feature_importance_events.csv", index=False)

    return pd.DataFrame(metrics)


def train_full_models(df: pd.DataFrame, outdir: Path):
    """Train full-data models for retrospective replay/shadow mode only."""
    # ROP
    rop_numeric = [
        c for c in df.columns
        if (
            c in BASE_NUMERIC
            or c.endswith("_delta_prev")
            or c.endswith("_mean_prev_5")
            or c.endswith("_std_prev_5")
            or c.endswith("_mean_prev_20")
            or c.endswith("_std_prev_20")
            or c == "distance_to_next_formation_change_m"
            or c in ["torque_wob_ratio", "spp_flow_ratio", "caliper_depth_gradient"]
        )
        and not c.startswith(TARGET_ROP)
        and c not in EVENT_TARGETS
    ]
    rop_numeric = list(dict.fromkeys(rop_numeric))
    d = df.dropna(subset=[TARGET_ROP]).copy()
    rop_pipe = Pipeline([
        ("prep", make_preprocessor(rop_numeric, CATEGORICAL_FEATURES)),
        ("model", ExtraTreesRegressor(
            n_estimators=600, min_samples_leaf=5, max_features=0.8,
            random_state=RANDOM_STATE, n_jobs=-1
        )),
    ])
    rop_pipe.fit(d[rop_numeric + CATEGORICAL_FEATURES], d[TARGET_ROP])
    joblib.dump(rop_pipe, outdir / "models" / "rop_full_shadow_mode.joblib")

    event_numeric = [
        c for c in df.columns
        if (
            c in EVENT_NUMERIC
            or c.endswith("_delta_prev")
            or c.endswith("_mean_prev_5")
            or c.endswith("_std_prev_5")
            or c.endswith("_mean_prev_20")
            or c.endswith("_std_prev_20")
            or c in [
                "distance_to_next_formation_change_m",
                "torque_wob_ratio", "spp_flow_ratio", "rop_wob_ratio",
                "rop_rpm_ratio", "caliper_depth_gradient",
            ]
        )
        and c not in EVENT_TARGETS
    ]
    event_numeric = list(dict.fromkeys(event_numeric))

    for target in EVENT_TARGETS:
        if df[target].nunique() < 2:
            continue
        pipe = Pipeline([
            ("prep", make_preprocessor(event_numeric, CATEGORICAL_FEATURES)),
            ("model", ExtraTreesClassifier(
                n_estimators=650, min_samples_leaf=3, max_features=0.8,
                class_weight="balanced_subsample",
                random_state=RANDOM_STATE, n_jobs=-1
            )),
        ])
        pipe.fit(df[event_numeric + CATEGORICAL_FEATURES], df[target])
        joblib.dump(pipe, outdir / "models" / f"{target}_full_shadow_mode.joblib")


def dataset_qc(df: pd.DataFrame):
    qc = {
        "rows": int(len(df)),
        "wells": sorted(df["well_name"].unique().tolist()),
        "rows_per_well": df["well_name"].value_counts().sort_index().to_dict(),
        "missing_pct": (100 * df.isna().mean()).round(2).to_dict(),
        "event_counts_by_well": {},
        "rop_nonnull_by_well": df.groupby("well_name")[TARGET_ROP].count().to_dict(),
    }
    for target in EVENT_TARGETS:
        qc["event_counts_by_well"][target] = (
            df.groupby("well_name")[target].sum().astype(int).to_dict()
        )
    return qc


def main(data_path: str = "Azraq_Three_Well_Report_Event_Model_Dataset.csv",
         output_dir: str = "outputs"):
    data_path = Path(data_path)
    outdir = Path(output_dir)
    (outdir / "models").mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print("AZRAQ PREDICTIVE DRILLING MODEL v2")
    print("Engineer-reviewed decision support | Leave-one-well-out validation")
    print("=" * 78)

    raw = load_data(data_path)
    qc = dataset_qc(raw)
    df = add_causal_features(raw)

    print(f"Rows: {len(df):,}")
    print("Wells:", ", ".join(qc["wells"]))
    print("\nEvent counts by well:")
    for target, counts in qc["event_counts_by_well"].items():
        print(f"  {target}: {counts}")

    print("\n[1/3] Leave-one-well-out ROP regression...")
    rop_metrics = run_lowo_rop(df, outdir)

    print("[2/3] Leave-one-well-out next-20-m event models...")
    event_metrics = run_lowo_events(df, outdir)

    metrics = pd.concat([rop_metrics, event_metrics], ignore_index=True, sort=False)
    metrics.to_csv(outdir / "lowo_metrics.csv", index=False)

    print("[3/3] Training full-data shadow-mode models...")
    train_full_models(df, outdir)

    summary = {
        "purpose": "Azraq engineer-reviewed predictive drilling decision support",
        "validation": "leave-one-well-out",
        "dataset_qc": qc,
        "limitations": [
            "Several operational inputs are report-average rather than synchronized high-frequency rig channels.",
            "K-3 drilling context is coarser than true instantaneous WITS/WITSML data.",
            "Bit-dysfunction labels are absent in Azraq K-2, so cross-well validation is structurally weak for that target.",
            "Tight-hole and bit-dysfunction labels are heterogeneous and require standardized event capture.",
            "Recommended operating windows must remain inside approved/observed Azraq envelopes.",
            "Models must remain in replay/shadow mode until thresholds, lead distance, false-alarm burden and field governance are validated.",
        ],
    }
    with open(outdir / "azraq_model_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)

    print("\nLOWO METRICS")
    print(metrics.to_string(index=False))
    print(f"\nOutputs written to: {outdir.resolve()}")


if __name__ == "__main__":
    main()
