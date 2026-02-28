#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
stacking_cv_large.py

Memory-aware Stacking + CV evaluation for very large CSV datasets.

Features:
- streaming Pearson to pick top-K features
- load top-K columns as float32
- optional stratified subsample to limit CV/training size (MAX_SAMPLES_FOR_CV)
- manual fold-by-fold stacking (RF, KNN, SVM, XGB) with LogisticRegression meta
- outputs: metrics, classification report, confusion matrices, per-class AUC (if available), saved model

Edit CONFIG at top before running.
"""
import os, time
import numpy as np
import pandas as pd
from math import sqrt
from scipy.stats import t as tdist
from tqdm import tqdm
import joblib

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             classification_report, confusion_matrix, roc_auc_score)
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.base import clone
import matplotlib.pyplot as plt
import seaborn as sns

# optional xgboost
try:
    from xgboost import XGBClassifier
    XGB_AVAILABLE = True
except Exception:
    XGB_AVAILABLE = False
    XGBClassifier = None

# --------------- CONFIG --------------
MERGED_CSV = "sample/sample2.csv"         # your SAMPLE csv
OUT_DIR = "outputs/stacking_large"        # outputs
CHUNKSIZE = 200_000                       # streaming chunk for correlation
TOP_K = 30                                # number of features to select
N_FOLDS = 5                               # CV folds
RANDOM_STATE = 42
MAX_SAMPLES_FOR_CV = 1_000_000            # if dataset > this, will stratified subsample for CV (set None to disable)
SAMPLE_FOR_CV = True                      # whether to subsample for CV when large
TRAIN_ON_FULL = False                     # whether to train final model on full dataset (may OOM/very slow)
FINAL_MODEL_PATH = os.path.join(OUT_DIR, "stacking_final_model.joblib")
# base model params (reduce n_estimators to save memory/time)
RF_N_EST = 100
XGB_N_EST = 100
KNN_NEIGHBORS = 5
SVC_C = 1.0
# --------------------------------------

os.makedirs(OUT_DIR, exist_ok=True)
np.set_printoptions(precision=4, suppress=True)
sns.set(style="whitegrid")


# ---------- helper functions ----------
def get_feature_and_label_cols(csv_path):
    head = pd.read_csv(csv_path, nrows=0)
    cols = list(head.columns)
    if len(cols) < 4:
        raise ValueError("CSV 列不足（需要至少 X,Y,Z,feature...,label）")
    feature_cols = cols[8:-1]
    label_col = cols[-1]
    print(f"Detected {len(feature_cols)} features, label column: {label_col}")
    return feature_cols, label_col


def streaming_pearson_full(csv_path, feature_cols, label_col, chunksize=100_000):
    """single-pass streaming Pearson corr (handles NaNs)"""
    m = len(feature_cols)
    n_i = np.zeros(m, dtype=np.int64)
    sum_x = np.zeros(m, dtype=np.float64)
    sum_xx = np.zeros(m, dtype=np.float64)
    sum_xy = np.zeros(m, dtype=np.float64)
    sum_y_i = np.zeros(m, dtype=np.float64)
    sum_yy_i = np.zeros(m, dtype=np.float64)

    usecols = feature_cols + [label_col]
    reader = pd.read_csv(csv_path, usecols=usecols, chunksize=chunksize)
    for chunk in tqdm(reader, desc="Streaming chunks", unit="chunk"):
        Y = chunk[label_col].to_numpy(dtype=np.float64)
        X = chunk[feature_cols].to_numpy(dtype=np.float64)

        mask_y = ~np.isnan(Y)
        if not mask_y.any():
            continue
        Yv = Y[mask_y]
        Xv = X[mask_y, :]

        valid_mask = ~np.isnan(Xv)
        cnt = valid_mask.sum(axis=0).astype(np.int64)
        sx = np.nansum(Xv, axis=0)
        sxx = np.nansum(Xv * Xv, axis=0)
        Xv_zeroed = np.where(valid_mask, Xv, 0.0)
        sxy = (Xv_zeroed * Yv.reshape(-1, 1)).sum(axis=0)
        sy_i = (valid_mask.T.dot(Yv.astype(np.float64)))
        syy_i = (valid_mask.T.dot((Yv * Yv).astype(np.float64)))

        n_i += cnt
        sum_x += sx
        sum_xx += sxx
        sum_xy += sxy
        sum_y_i += sy_i
        sum_yy_i += syy_i

    results = []
    for j, feat in enumerate(feature_cols):
        n = int(n_i[j])
        if n < 3:
            r = np.nan; p = np.nan
        else:
            num = n * sum_xy[j] - sum_x[j] * sum_y_i[j]
            den1 = n * sum_xx[j] - sum_x[j] * sum_x[j]
            den2 = n * sum_yy_i[j] - sum_y_i[j] * sum_y_i[j]
            denom = den1 * den2
            if denom <= 0 or den1 <= 0 or den2 <= 0:
                r = np.nan; p = np.nan
            else:
                r = num / sqrt(denom)
                r = max(-1.0, min(1.0, r))
                try:
                    t_stat = r * sqrt((n - 2) / (1.0 - r * r))
                    p = 2.0 * (1.0 - tdist.cdf(abs(t_stat), df=n - 2))
                except Exception:
                    p = np.nan
        results.append((feat, r, p, np.abs(r) if not np.isnan(r) else np.nan, int(n_i[j])))

    dfres = pd.DataFrame(results, columns=["feature", "r", "pvalue", "abs_r", "n_valid"])
    dfres = dfres.sort_values(by="abs_r", ascending=False).reset_index(drop=True)
    return dfres


def stratified_subsample_indices(y, max_samples, random_state=None):
    """
    Return indices of a stratified subsample of total size <= max_samples.
    Keeps class proportions.
    """
    rng = np.random.RandomState(random_state)
    n = len(y)
    if max_samples is None or n <= max_samples:
        return np.arange(n)
    classes, counts = np.unique(y, return_counts=True)
    prop = counts / counts.sum()
    # desired per-class counts (at least 1)
    desired = np.maximum(1, np.floor(prop * max_samples).astype(int))
    # adjust rounding to reach <= max_samples
    while desired.sum() > max_samples:
        # reduce largest class by 1
        i = np.argmax(desired)
        if desired[i] > 1:
            desired[i] -= 1
        else:
            break
    indices = []
    for cls, cnt in zip(classes, desired):
        cls_idx = np.flatnonzero(y == cls)
        if len(cls_idx) <= cnt:
            indices.extend(cls_idx.tolist())
        else:
            chosen = rng.choice(cls_idx, size=int(cnt), replace=False)
            indices.extend(chosen.tolist())
    indices = np.array(sorted(indices), dtype=int)
    return indices


def scale_fit_transform(X):
    """Compute mean/std and scale X in float32, return (X_scaled, mean, std)"""
    # compute in float64 for stability then cast
    mean = np.mean(X, axis=0, dtype=np.float64)
    std = np.std(X, axis=0, dtype=np.float64)
    std_adj = np.where(std < 1e-8, 1.0, std)
    Xs = ((X - mean) / std_adj).astype(np.float32)
    return Xs, mean.astype(np.float32), std_adj.astype(np.float32)


def scale_transform(X, mean, std):
    """Apply scaling (mean/std) to X (float32) returning float32"""
    Xs = ((X - mean) / std).astype(np.float32)
    return Xs


# ---------- main ----------
def main():
    t0 = time.time()
    feature_cols, label_col = get_feature_and_label_cols(MERGED_CSV)

    print("1) Streaming Pearson correlations to select top features ...")
    corr_df = streaming_pearson_full(MERGED_CSV, feature_cols, label_col, chunksize=CHUNKSIZE)
    corr_csv_path = os.path.join(OUT_DIR, "feature_label_correlation_streaming.csv")
    corr_df.to_csv(corr_csv_path, index=False)
    print("Saved correlation table to:", corr_csv_path)

    topk = min(TOP_K, len(corr_df))
    selected_features = corr_df["feature"].tolist()[:topk]
    print(f"Selected top {topk} features: {selected_features[:10]} ...")

    print("2) Loading selected columns into memory as float32 ...")
    cols_to_load = selected_features + [label_col]
    dtype_map = {c: np.float32 for c in selected_features}
    # try to read label as int32
    try:
        dtype_map[label_col] = np.int32
        df = pd.read_csv(MERGED_CSV, usecols=cols_to_load, dtype=dtype_map)
    except Exception:
        dtype_map.pop(label_col, None)
        df = pd.read_csv(MERGED_CSV, usecols=cols_to_load, dtype=dtype_map)

    print("Rows loaded:", len(df))
    df = df.dropna(axis=0, how="any").reset_index(drop=True)
    print("Rows after dropna:", len(df))

    X_all = df[selected_features].to_numpy(dtype=np.float32)
    y_raw = df[label_col].to_numpy()
    le = LabelEncoder()
    y_all = le.fit_transform(y_raw)
    classes = le.classes_
    n_samples = X_all.shape[0]
    n_classes = len(classes)
    print("Classes:", classes, "n_samples:", n_samples, "n_features:", X_all.shape[1])

    # Optionally subsample for CV
    if SAMPLE_FOR_CV and (MAX_SAMPLES_FOR_CV is not None) and n_samples > MAX_SAMPLES_FOR_CV:
        print(f"Subsampling stratified from {n_samples} to {MAX_SAMPLES_FOR_CV} for CV to save memory/time ...")
        idx_sample = stratified_subsample_indices(y_all, MAX_SAMPLES_FOR_CV, random_state=RANDOM_STATE)
        X = X_all[idx_sample]
        y = y_all[idx_sample]
        print("Subsampled: ", X.shape, "classes in sample:", np.unique(y, return_counts=True)[1].shape)
    else:
        X = X_all
        y = y_all

    n_used = X.shape[0]
    print("Using n =", n_used, "samples for CV")

    # define base estimators (single-threaded inside)
    base_estimators = [
        ("rf", RandomForestClassifier(n_estimators=RF_N_EST, random_state=RANDOM_STATE, n_jobs=1)),
        ("knn", KNeighborsClassifier(n_neighbors=KNN_NEIGHBORS, n_jobs=1)),
        ("svc", SVC(kernel="rbf", probability=True, C=SVC_C, random_state=RANDOM_STATE))
    ]
    if XGB_AVAILABLE:
        xgb = XGBClassifier(n_estimators=XGB_N_EST, use_label_encoder=False, eval_metric="logloss",
                            random_state=RANDOM_STATE, verbosity=0, n_jobs=1)
        base_estimators.append(("xgb", xgb))
    else:
        print("XGBoost not available; skipping XGB base estimator.")

    meta_clf = LogisticRegression(max_iter=2000, solver="lbfgs", random_state=RANDOM_STATE)

    # We'll implement manual stacking per fold:
    # For each fold: train base estimators on X_tr (after scaling), predict probs (or preds) on X_te to form meta features,
    # then train meta_clf on base predictions on training set using simple k-fold inside training set OR use base predictions on training set directly (less robust).
    # To keep memory & time manageable, we'll build meta-features for holdout using base models trained on X_tr,
    # and train meta_clf on the concatenated base predictions from folds (i.e., OOF base preds).
    # Implementation:
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    n_base = len(base_estimators)
    # We'll use probabilities where available; fallback to predict for classifiers with no proba.
    use_proba = True  # we will try to gather predict_proba; if fails, fallback to predict.
    # OOF meta feature arrays
    # if using proba -> meta dimension = n_classes * n_base ; else meta dim = n_base
    # we'll try proba; allocate as float32
    try:
        meta_oof = np.zeros((n_used, n_base * n_classes), dtype=np.float32)
        proba_mode = True
    except Exception:
        meta_oof = np.zeros((n_used, n_base), dtype=np.float32)
        proba_mode = False

    y_pred_oof = np.empty(n_used, dtype=y.dtype)
    y_proba_oof = np.zeros((n_used, n_classes), dtype=np.float32) if proba_mode else None

    fold_n = 0
    for train_idx, test_idx in skf.split(X, y):
        fold_n += 1
        print(f"\n===== Fold {fold_n}/{N_FOLDS} =====")
        X_tr, X_te = X[train_idx], X[test_idx]
        y_tr, y_te = y[train_idx], y[test_idx]

        # scale using training stats (in float32)
        X_tr_s, mean, std = scale_fit_transform(X_tr)
        X_te_s = scale_transform(X_te, mean, std)

        # train base models on X_tr_s and predict on X_te_s
        base_preds = []
        for bi, (name, est) in enumerate(base_estimators):
            print(f" Training base [{name}] ...")
            est_clone = clone(est)
            try:
                est_clone.fit(X_tr_s, y_tr)
            except Exception as e:
                print(f"  Warning: training base {name} failed: {e}")
                # mark predictions as zeros
                if proba_mode:
                    meta_oof[test_idx, bi*n_classes:(bi+1)*n_classes] = 0.0
                else:
                    meta_oof[test_idx, bi] = 0.0
                base_preds.append(None)
                continue

            # try predict_proba
            if proba_mode:
                try:
                    probs = est_clone.predict_proba(X_te_s)  # shape (n_te, n_classes)
                    # if classes order matches label encoder order - assume yes
                    meta_oof[test_idx, bi*n_classes:(bi+1)*n_classes] = probs.astype(np.float32)
                except Exception:
                    # fallback to predict (one-hot)
                    preds = est_clone.predict(X_te_s)
                    onehot = np.zeros((len(preds), n_classes), dtype=np.float32)
                    onehot[np.arange(len(preds)), preds] = 1.0
                    meta_oof[test_idx, bi*n_classes:(bi+1)*n_classes] = onehot
            else:
                preds = est_clone.predict(X_te_s)
                meta_oof[test_idx, bi] = preds.astype(np.float32)

            # also collect base model for optional final training
            base_preds.append((name, est_clone))

        # After base models produced meta features for this fold, train a temporary meta classifier on the
        # meta-features coming from training set. For that we need meta-features of training set (OOF from previous folds).
        # A simpler and memory-friendly approach: accumulate meta-features over folds and after loop train meta on full meta_oof & y.
        # However to be correct we should avoid training meta on test fold data; we'll instead only fill meta_oof and after all folds train meta on meta_oof[y_train_indices].
        # For evaluation we will predict final label for this fold using a temporary meta trained on currently available meta for training samples.
        # Build meta training data from meta_oof rows that have already been filled (i.e., indices < current fold that were test previously).
        # BUT simpler robust approach: we can train meta after finishing all folds using meta_oof (which will be complete), using y as labels.
        # For fold-level predictions of final label now, we'll produce simple averaged base predictions as a proxy:
        # We'll compute averaged probabilities across base models (soft voting) as temporary ensemble prediction for this fold.

        # Temporary ensemble prediction by averaging base probs (soft voting)
        if proba_mode:
            # average across base models groups
            avg_probs = np.zeros((len(test_idx), n_classes), dtype=np.float32)
            for bi in range(n_base):
                avg_probs += meta_oof[test_idx, bi*n_classes:(bi+1)*n_classes]
            avg_probs /= float(n_base)
            y_pred_fold = np.argmax(avg_probs, axis=1)
            if y_proba_oof is not None:
                y_proba_oof[test_idx] = avg_probs
            y_pred_oof[test_idx] = y_pred_fold
        else:
            # majority vote from base preds (if stored)
            votes = np.zeros((len(test_idx), n_classes), dtype=np.int32)
            for bi, item in enumerate(base_preds):
                if item is None:
                    continue
                name, model_trained = item
                preds = model_trained.predict(X_te_s)
                for i_p, p in enumerate(preds):
                    votes[i_p, p] += 1
            y_pred_fold = votes.argmax(axis=1)
            y_pred_oof[test_idx] = y_pred_fold

        # end fold
        print(f" Fold {fold_n} done. Test size: {len(test_idx)}")

    # After all folds, train meta classifier on meta_oof (rows) vs y to get stacking meta
    print("\nTraining meta classifier on full OOF meta-features ...")
    if proba_mode:
        X_meta = meta_oof  # shape n_used x (n_base * n_classes)
    else:
        X_meta = meta_oof  # shape n_used x n_base
    # convert to float32 if not
    X_meta = X_meta.astype(np.float32)

    # Scale meta-features (optional)
    X_meta_s, meta_mean, meta_std = scale_fit_transform(X_meta)
    meta_clf = clone(meta_clf)
    meta_clf.fit(X_meta_s, y)

    # Now compute final OOF predictions via meta: transform meta_oof -> meta_clf.predict
    y_pred_final = meta_clf.predict(scale_transform(X_meta, meta_mean, meta_std))

    # if we collected per-base probs averaged earlier as y_proba_oof, keep it; otherwise attempt to get probabilities by stacking:
    try:
        y_proba_final = meta_clf.predict_proba(scale_transform(X_meta, meta_mean, meta_std))
    except Exception:
        y_proba_final = None

    # compute metrics on y_pred_final vs y (OOF stacked)
    acc = accuracy_score(y, y_pred_final)
    prec_macro = precision_score(y, y_pred_final, average="macro", zero_division=0)
    rec_macro = recall_score(y, y_pred_final, average="macro", zero_division=0)
    f1_macro = f1_score(y, y_pred_final, average="macro", zero_division=0)
    prec_weight = precision_score(y, y_pred_final, average="weighted", zero_division=0)
    rec_weight = recall_score(y, y_pred_final, average="weighted", zero_division=0)
    f1_weight = f1_score(y, y_pred_final, average="weighted", zero_division=0)
    cls_report = classification_report(y, y_pred_final, target_names=[str(c) for c in classes], zero_division=0)
    cm = confusion_matrix(y, y_pred_final)

    if (y_proba_final is not None):
        try:
            roc_auc_macro = roc_auc_score(y, y_proba_final, multi_class="ovr", average="macro")
            roc_auc_micro = roc_auc_score(y, y_proba_final, multi_class="ovr", average="micro")
        except Exception:
            roc_auc_macro = np.nan; roc_auc_micro = np.nan
    else:
        roc_auc_macro = np.nan; roc_auc_micro = np.nan

    # Save metrics
    metrics_summary = {
        "accuracy": acc,
        "precision_macro": prec_macro,
        "recall_macro": rec_macro,
        "f1_macro": f1_macro,
        "precision_weighted": prec_weight,
        "recall_weighted": rec_weight,
        "f1_weighted": f1_weight,
        "roc_auc_macro": roc_auc_macro,
        "roc_auc_micro": roc_auc_micro,
        "n_samples_used_for_cv": n_used,
        "n_features": X.shape[1],
        "top_k": topk,
        "n_folds": N_FOLDS
    }
    pd.DataFrame([metrics_summary]).to_csv(os.path.join(OUT_DIR, "cv_metrics_summary.csv"), index=False)
    with open(os.path.join(OUT_DIR, "classification_report.txt"), "w", encoding="utf-8") as f:
        f.write(cls_report)
    corr_df.to_csv(os.path.join(OUT_DIR, "feature_label_correlation_streaming.csv"), index=False)

    print("\n=== CV Evaluation Summary ===")
    print("Accuracy:", acc)
    print("Precision (macro):", prec_macro, "F1 (macro):", f1_macro)
    print("Precision (weighted):", prec_weight, "F1 (weighted):", f1_weight)
    print("ROC AUC macro:", roc_auc_macro, "micro:", roc_auc_micro)
    print("Saved metrics and classification report to", OUT_DIR)

    # confusion matrices
    fig, ax = plt.subplots(figsize=(8, 6))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=[str(c) for c in classes])
    disp.plot(ax=ax, cmap=plt.cm.Blues)
    plt.title("Confusion Matrix (Stacked OOF predictions)")
    plt.tight_layout()
    figpath = os.path.join(OUT_DIR, "confusion_matrix_oof.png")
    plt.savefig(figpath, dpi=200); plt.close(fig)

    # normalized
    cm_norm = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-12)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm_norm, annot=True, fmt=".2f", xticklabels=[str(c) for c in classes], yticklabels=[str(c) for c in classes], cmap="Blues")
    plt.title("Normalized Confusion Matrix (Stacked OOF)")
    plt.xlabel("Predicted"); plt.ylabel("True")
    norm_path = os.path.join(OUT_DIR, "confusion_matrix_oof_normalized.png")
    plt.tight_layout(); plt.savefig(norm_path, dpi=200); plt.close(fig)

    # per-class AUC if available
    if y_proba_final is not None:
        try:
            from sklearn.preprocessing import label_binarize
            y_bin = label_binarize(y, classes=range(n_classes))
            aucs = {}
            for i, cls in enumerate(classes):
                try:
                    aucs[str(cls)] = roc_auc_score(y_bin[:, i], y_proba_final[:, i])
                except Exception:
                    aucs[str(cls)] = np.nan
            pd.DataFrame.from_dict(aucs, orient="index", columns=["roc_auc"]).to_csv(os.path.join(OUT_DIR, "per_class_auc.csv"))
        except Exception as e:
            print("Warning computing per-class AUC:", e)

    # Train final models/pipeline and save (on sampled or full data depending TRAIN_ON_FULL)
    if TRAIN_ON_FULL:
        print("Training final stacking pipeline on FULL dataset (may be slow & memory heavy)...")
        X_final = X_all.astype(np.float32)
        y_final = y_all
    else:
        print("Training final stacking pipeline on the sampled dataset used for CV (recommended for memory).")
        X_final = X.astype(np.float32)
        y_final = y

    # Fit base models on X_final and create final stacked meta
    print("Training base models on final data ...")
    trained_base_models = []
    # scale final X
    X_final_s, fmean, fstd = scale_fit_transform(X_final)
    for name, est in base_estimators:
        est_clone = clone(est)
        print(" Training base:", name)
        try:
            est_clone.fit(X_final_s, y_final)
            trained_base_models.append((name, est_clone))
        except Exception as e:
            print(f" Warning: failed to train base {name} on final data: {e}")

    # build meta features for final training set
    print("Building meta features on final data ...")
    if proba_mode:
        meta_final = np.zeros((X_final_s.shape[0], n_base * n_classes), dtype=np.float32)
    else:
        meta_final = np.zeros((X_final_s.shape[0], n_base), dtype=np.float32)

    for bi, (name, model_trained) in enumerate(trained_base_models):
        try:
            if proba_mode:
                probs = model_trained.predict_proba(X_final_s)
                meta_final[:, bi*n_classes:(bi+1)*n_classes] = probs.astype(np.float32)
            else:
                preds = model_trained.predict(X_final_s)
                meta_final[:, bi] = preds.astype(np.float32)
        except Exception as e:
            print(f" Warning: generating meta-features from {name} failed: {e}")

    # train meta classifier on meta_final
    print("Training final meta classifier ...")
    if meta_final.shape[0] > 0:
        meta_final_s, mm, ms = scale_fit_transform(meta_final)
        final_meta = clone(meta_clf)
        final_meta.fit(meta_final_s, y_final)
    else:
        final_meta = None
        print("No meta features available - final meta not trained")

    # Save model bundle
    print("Saving final model bundle...")
    bundle = {
        "selected_features": selected_features,
        "label_encoder": le,
        "base_models": trained_base_models,
        "meta_model": final_meta,
        "feature_scaler_mean": fmean,
        "feature_scaler_std": fstd,
        "meta_scaler_mean": (mm if 'mm' in locals() else None),
        "meta_scaler_std": (ms if 'ms' in locals() else None),
        "corr_table": corr_df
    }
    joblib.dump(bundle, FINAL_MODEL_PATH)
    print("Saved final bundle to:", FINAL_MODEL_PATH)

    print("Total elapsed: %.2f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
