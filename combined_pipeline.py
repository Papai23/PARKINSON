"""
=============================================================================
 Parkinson's Disease Detection — Combined Dataset Pipeline  (v2 - Balanced)
 Merges UCI parkinsons.data + your own HC_AH / PD_AH voice folders

 FIXES APPLIED:
 ──────────────
 FIX 1 : Dataset balancing — oversample minority (Healthy) class so
          HC count matches PD count → stops model biasing toward PD
 FIX 2 : Raised decision threshold (0.65) → reduces false PD predictions
          for healthy people

 Usage:
 ──────
   python combined_pipeline.py --train --predict my_voice_resampled.wav
   python combined_pipeline.py --train
   python combined_pipeline.py --predict my_voice_resampled.wav
=============================================================================
"""

import os
import csv
import pickle
import argparse
import warnings
import numpy as np
warnings.filterwarnings("ignore")

# ── Config ────────────────────────────────────────────────────────────────────
HC_FOLDER    = "HC_AH"
PD_FOLDER    = "PD_AH"
UCI_CSV      = "parkinsons.data"
MODEL_OUTPUT = "combined_model.pkl"
FEATURES_OUT = "combined_features.csv"

# FIX 2 — raised threshold (was 0.50, now 0.65)
# Model must be 65% sure before calling someone Parkinson's
DECISION_THRESHOLD = 0.65

FEATURE_NAMES = [
    "MDVP:Fo(Hz)", "MDVP:Fhi(Hz)", "MDVP:Flo(Hz)",
    "MDVP:Jitter(%)", "MDVP:Jitter(Abs)", "MDVP:RAP",
    "MDVP:PPQ", "Jitter:DDP",
    "MDVP:Shimmer", "MDVP:Shimmer(dB)", "Shimmer:APQ3",
    "Shimmer:APQ5", "MDVP:APQ", "Shimmer:DDA",
    "NHR", "HNR",
    "RPDE", "DFA", "spread1", "spread2", "D2", "PPE",
]
UCI_LABEL_COL = "status"


# ─────────────────────────────────────────────────────────────────────────────
# STEP 1 — Load UCI parkinsons.data
# ─────────────────────────────────────────────────────────────────────────────

def load_uci(csv_path: str):
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"UCI file '{csv_path}' not found.")

    X, y = [], []
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                fv    = [float(row[c]) for c in FEATURE_NAMES]
                label = int(float(row[UCI_LABEL_COL]))
                X.append(fv)
                y.append(label)
            except (ValueError, KeyError):
                continue

    X = np.array(X, dtype=np.float64)
    y = np.array(y, dtype=np.int32)

    print(f"\n[+] UCI dataset loaded ← '{csv_path}'")
    print(f"    Healthy    : {(y==0).sum()}")
    print(f"    Parkinson's: {(y==1).sum()}")
    print(f"    Total      : {len(X)}")
    return X, y


# ─────────────────────────────────────────────────────────────────────────────
# STEP 2 — Extract features from HC_AH / PD_AH WAV folders
# ─────────────────────────────────────────────────────────────────────────────

def extract_from_folders(hc_folder: str, pd_folder: str):
    from parkinson_feature_extractor import extract_features

    files = []
    if os.path.exists(hc_folder):
        for fname in sorted(os.listdir(hc_folder)):
            if fname.lower().endswith(".wav"):
                files.append((os.path.join(hc_folder, fname), 0, fname))

    if os.path.exists(pd_folder):
        for fname in sorted(os.listdir(pd_folder)):
            if fname.lower().endswith(".wav"):
                files.append((os.path.join(pd_folder, fname), 1, fname))

    if not files:
        print(f"[!] No WAV files found in '{hc_folder}' or '{pd_folder}'")
        return np.empty((0, 22)), np.empty(0, dtype=np.int32)

    total  = len(files)
    X, y   = [], []
    failed = 0

    print(f"\n[+] Extracting features from {total} WAV files …")
    print(f"    (this may take 2–5 minutes)\n")

    for i, (fpath, label, fname) in enumerate(files, 1):
        pct  = i / total * 100
        done = int(pct / 2)
        bar  = "█" * done + "░" * (50 - done)
        print(f"\r    [{bar}] {i}/{total} ({pct:.0f}%)  {fname[:30]:<30}",
              end="", flush=True)
        try:
            feats = extract_features(fpath, verbose=False)
            fv    = feats["feature_vector"]
            if np.any(np.isnan(fv)) or np.any(np.isinf(fv)):
                failed += 1
                continue
            X.append(fv)
            y.append(label)
        except Exception:
            failed += 1

    print()
    if failed > 0:
        print(f"    [!] Skipped {failed} files (too short / unreadable)")

    X = np.array(X, dtype=np.float64) if X else np.empty((0, 22))
    y = np.array(y, dtype=np.int32)   if y else np.empty(0, dtype=np.int32)

    print(f"\n[+] Voice dataset extracted")
    print(f"    Healthy (HC_AH)     : {int((y==0).sum())}")
    print(f"    Parkinson's (PD_AH) : {int((y==1).sum())}")
    print(f"    Total               : {len(X)}")
    return X, y


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3 — Merge datasets
# ─────────────────────────────────────────────────────────────────────────────

def merge_datasets(X_uci, y_uci, X_voice, y_voice):
    if len(X_voice) == 0:
        print("\n[!] No voice data — using UCI only.")
        X_combined, y_combined = X_uci, y_uci
    elif len(X_uci) == 0:
        print("\n[!] No UCI data — using voice data only.")
        X_combined, y_combined = X_voice, y_voice
    else:
        X_combined = np.vstack([X_uci, X_voice])
        y_combined = np.concatenate([y_uci, y_voice])

    hc = int((y_combined == 0).sum())
    pd = int((y_combined == 1).sum())

    print(f"\n{'═'*55}")
    print(f"  Combined Dataset Summary (BEFORE balancing)")
    print(f"{'═'*55}")
    print(f"  UCI samples       : {len(X_uci)}")
    print(f"  Your WAV samples  : {len(X_voice)}")
    print(f"  ─────────────────────────────────────────")
    print(f"  TOTAL samples     : {len(X_combined)}")
    print(f"  Healthy           : {hc}")
    print(f"  Parkinson's       : {pd}")
    print(f"  Imbalance ratio   : 1 : {pd/hc:.1f}  ← will be fixed")
    print(f"{'═'*55}")

    # Save raw features
    with open(FEATURES_OUT, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["source", "label"] + FEATURE_NAMES)
        for i, (fv, label) in enumerate(zip(X_combined, y_combined)):
            src = "UCI" if i < len(X_uci) else "Voice"
            writer.writerow([src, int(label)] + fv.tolist())
    print(f"[+] Raw features saved → '{FEATURES_OUT}'")

    return X_combined, y_combined


# ─────────────────────────────────────────────────────────────────────────────
# FIX 1 — Balance dataset by oversampling the minority (Healthy) class
# ─────────────────────────────────────────────────────────────────────────────

def balance_dataset(X: np.ndarray, y: np.ndarray) -> tuple:
    """
    Oversample the minority class using two methods:

    Method A — Random oversampling with small gaussian noise
               (duplicates healthy samples with tiny variations
                so the model sees more diverse healthy voices)

    Method B — SMOTE-lite: interpolates between existing healthy
               samples to generate new synthetic ones

    Result: HC count == PD count → perfectly balanced dataset
    """
    rng      = np.random.default_rng(42)
    n_hc     = int((y == 0).sum())
    n_pd     = int((y == 1).sum())
    n_needed = n_pd - n_hc      # how many healthy samples to add

    if n_needed <= 0:
        print(f"\n[+] Dataset already balanced (HC={n_hc}, PD={n_pd})")
        return X, y

    X_hc = X[y == 0]   # all healthy samples
    X_pd = X[y == 1]   # all parkinson samples

    print(f"\n{'═'*55}")
    print(f"  FIX 1 — Balancing Dataset")
    print(f"{'═'*55}")
    print(f"  Before : HC={n_hc}  PD={n_pd}  (imbalanced)")

    # ── SMOTE-lite interpolation ──────────────────────────────────────────
    synthetic = []
    for _ in range(n_needed):
        # Pick 2 random healthy samples
        idx_a, idx_b = rng.choice(len(X_hc), size=2, replace=False)
        sample_a     = X_hc[idx_a]
        sample_b     = X_hc[idx_b]

        # Interpolate between them (alpha between 0.2 and 0.8)
        alpha    = rng.uniform(0.2, 0.8)
        new_smpl = alpha * sample_a + (1 - alpha) * sample_b

        # Add tiny gaussian noise (0.5% of feature std) to avoid duplicates
        noise    = rng.normal(0, np.std(X_hc, axis=0) * 0.005)
        new_smpl = new_smpl + noise

        synthetic.append(new_smpl)

    X_synthetic = np.array(synthetic, dtype=np.float64)
    y_synthetic = np.zeros(n_needed, dtype=np.int32)

    # Combine original + synthetic
    X_balanced = np.vstack([X, X_synthetic])
    y_balanced = np.concatenate([y, y_synthetic])

    # Shuffle
    idx        = rng.permutation(len(X_balanced))
    X_balanced = X_balanced[idx]
    y_balanced = y_balanced[idx]

    n_hc_new = int((y_balanced == 0).sum())
    n_pd_new = int((y_balanced == 1).sum())

    print(f"  Added   : {n_needed} synthetic healthy samples (SMOTE-lite)")
    print(f"  After   : HC={n_hc_new}  PD={n_pd_new}  (balanced ✓)")
    print(f"  Total   : {len(X_balanced)} samples")
    print(f"{'═'*55}")

    return X_balanced, y_balanced


# ─────────────────────────────────────────────────────────────────────────────
# STEP 4 — Train XGBoost on balanced combined data
# ─────────────────────────────────────────────────────────────────────────────

def train_model(X: np.ndarray, y: np.ndarray,
                model_path: str = MODEL_OUTPUT,
                threshold: float = DECISION_THRESHOLD) -> dict:

    try:
        import xgboost as xgb
    except ImportError:
        raise ImportError("Run:  pip install xgboost")

    from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
    from sklearn.preprocessing   import StandardScaler
    from sklearn.metrics         import (accuracy_score, classification_report,
                                         confusion_matrix, roc_auc_score)

    # FIX 1 — Balance before training
    X_bal, y_bal = balance_dataset(X, y)

    # Scale
    scaler   = StandardScaler()
    X_scaled = scaler.fit_transform(X_bal)

    # Train / test split
    X_tr, X_te, y_tr, y_te = train_test_split(
        X_scaled, y_bal, test_size=0.2, stratify=y_bal, random_state=42
    )

    # XGBoost — scale_pos_weight=1 because we balanced manually
    model = xgb.XGBClassifier(
        n_estimators     = 400,
        max_depth        = 4,
        learning_rate    = 0.05,
        subsample        = 0.8,
        colsample_bytree = 0.8,
        min_child_weight = 2,
        gamma            = 0.1,
        reg_alpha        = 0.1,
        reg_lambda       = 1.0,
        scale_pos_weight = 1,       # balanced — no need to adjust
        eval_metric      = "logloss",
        random_state     = 42,
        n_jobs           = -1,
    )

    print(f"\n[+] Training XGBoost on balanced dataset …")
    print(f"    Decision threshold : {threshold}  "
          f"(FIX 2 — raised from 0.50 to {threshold})")
    model.fit(X_tr, y_tr, eval_set=[(X_te, y_te)], verbose=False)

    # ── Evaluate with RAISED threshold (FIX 2) ───────────────────────────
    y_prob  = model.predict_proba(X_te)[:, 1]
    y_pred  = (y_prob >= threshold).astype(int)   # FIX 2 applied here

    acc = accuracy_score(y_te, y_pred)
    auc = roc_auc_score(y_te, y_prob)
    cm  = confusion_matrix(y_te, y_pred)
    rep = classification_report(y_te, y_pred,
                                target_names=["Healthy", "Parkinson's"])

    print("\n" + "═" * 60)
    print("  Model Evaluation Report  (v2 — Balanced + Threshold Fix)")
    print("═" * 60)
    print(f"  Total samples (balanced) : {len(X_bal)}  "
          f"(HC={int((y_bal==0).sum())}, PD={int((y_bal==1).sum())})")
    print(f"  Decision threshold       : {threshold}  ← raised (FIX 2)")
    print(f"  Test accuracy            : {acc * 100:.2f}%")
    print(f"  ROC-AUC score            : {auc:.4f}")
    print(f"\n  Confusion Matrix:")
    print(f"                    Predicted")
    print(f"                    Healthy    PD")
    print(f"  Actual  Healthy     {cm[0,0]:>4}      {cm[0,1]:>4}  ← fewer false PD")
    print(f"          PD          {cm[1,0]:>4}      {cm[1,1]:>4}")
    print(f"\n  Classification Report:\n{rep}")

    # Cross validation
    cv        = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(model, X_scaled, y_bal, cv=cv, scoring="roc_auc")
    print(f"  5-Fold CV AUC            : "
          f"{cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    # Feature importance
    imp    = model.feature_importances_
    ranked = np.argsort(imp)[::-1]
    print("\n  Top-10 Most Important Features:")
    print(f"  {'Rank':<5} {'Feature':<25} {'Importance':>10}")
    print("  " + "─" * 44)
    for rank, idx in enumerate(ranked[:10], 1):
        print(f"  {rank:<5} {FEATURE_NAMES[idx]:<25} {imp[idx]:>10.4f}")
    print("═" * 60)

    # Save model with new threshold
    pipeline = {"model": model, "scaler": scaler, "threshold": threshold}
    with open(model_path, "wb") as f:
        pickle.dump(pipeline, f)
    print(f"\n[+] Model saved → '{model_path}'")

    return pipeline


# ─────────────────────────────────────────────────────────────────────────────
# STEP 5 — Predict a new WAV file
# ─────────────────────────────────────────────────────────────────────────────

def predict_wav(wav_path: str, pipeline: dict = None,
                model_path: str = MODEL_OUTPUT):
    from parkinson_feature_extractor import extract_features

    if pipeline is None:
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Model '{model_path}' not found. Run with --train first."
            )
        with open(model_path, "rb") as f:
            pipeline = pickle.load(f)
        print(f"[+] Model loaded ← '{model_path}'")

    model     = pipeline["model"]
    scaler    = pipeline["scaler"]
    threshold = pipeline.get("threshold", DECISION_THRESHOLD)

    feats = extract_features(wav_path, verbose=True)
    fv    = feats["feature_vector"].reshape(1, -1)
    fv_s  = scaler.transform(fv)

    prob = float(model.predict_proba(fv_s)[0, 1])
    pct  = prob * 100.0
    pred = "Parkinson's Disease" if prob >= threshold else "Healthy"

    dist = abs(prob - threshold)
    conf = "High" if dist >= 0.30 else ("Moderate" if dist >= 0.15 else "Low")

    if pct >= 85:   risk = "Very High"
    elif pct >= 65: risk = "High"
    elif pct >= 45: risk = "Moderate"
    elif pct >= 25: risk = "Low"
    else:           risk = "Very Low"

    # Feature contributions
    contrib = {}
    for i, name in enumerate(FEATURE_NAMES):
        fv_mod       = fv_s.copy()
        fv_mod[0, i] = 0.0
        p_mod        = float(model.predict_proba(fv_mod)[0, 1])
        contrib[name] = round(prob - p_mod, 4)

    # Report
    bar_len = 40
    filled  = int(pct / 100 * bar_len)
    bar     = "█" * filled + "░" * (bar_len - filled)

    print("\n╔══════════════════════════════════════════════════════╗")
    print("║  PARKINSON'S DISEASE PREDICTION REPORT  (v2)        ║")
    print("╠══════════════════════════════════════════════════════╣")
    print(f"║  Voice file  : {os.path.basename(wav_path):<37}║")
    print(f"║  Model       : Combined + Balanced + Threshold Fix  ║")
    print(f"║  Threshold   : {threshold:.2f}  (raised from 0.50)            ║")
    print(f"║  Prediction  : {pred:<37}║")
    print(f"║  Probability : {pct:.1f}%{'':<34}║")
    print(f"║  [{bar}] {pct:5.1f}% ║")
    print(f"║  Risk Level  : {risk:<37}║")
    print(f"║  Confidence  : {conf:<37}║")
    print("╠══════════════════════════════════════════════════════╣")
    print("║  Top Contributing Features:                          ║")
    sorted_c = sorted(contrib.items(), key=lambda x: abs(x[1]), reverse=True)
    for feat, val in sorted_c[:5]:
        direction = "↑ risk" if val > 0 else "↓ risk"
        print(f"║   {feat:<24}  {val:>+7.4f}  ({direction})  ║")
    print("╠══════════════════════════════════════════════════════╣")
    print("║  ⚠  For RESEARCH purposes only.                     ║")
    print("║     Consult a qualified medical professional.        ║")
    print("╚══════════════════════════════════════════════════════╝")

    return {
        "prediction":            pred,
        "probability":           round(prob, 4),
        "percentage":            round(pct, 2),
        "risk_level":            risk,
        "confidence":            conf,
        "threshold_used":        threshold,
        "feature_contributions": contrib,
    }


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Parkinson's Combined Pipeline v2 (Balanced + Threshold Fix)",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument("--train",     action="store_true",
                        help="Load UCI + extract WAVs + balance + train")
    parser.add_argument("--predict",   metavar="WAV",
                        help="WAV file to predict")
    parser.add_argument("--uci",       default=UCI_CSV)
    parser.add_argument("--hc",        default=HC_FOLDER)
    parser.add_argument("--pd",        default=PD_FOLDER)
    parser.add_argument("--model",     default=MODEL_OUTPUT)
    parser.add_argument("--threshold", type=float, default=DECISION_THRESHOLD,
                        help=f"Decision threshold (default: {DECISION_THRESHOLD})")

    args     = parser.parse_args()
    pipeline = None

    if not args.train and not args.predict:
        parser.print_help()
        return

    if args.train:
        X_uci,   y_uci   = load_uci(args.uci)
        X_voice, y_voice = extract_from_folders(args.hc, args.pd)
        X_comb,  y_comb  = merge_datasets(X_uci, y_uci, X_voice, y_voice)

        if len(X_comb) < 10:
            print("[!] Too few samples. Check your data files.")
            return

        pipeline = train_model(X_comb, y_comb,
                               model_path=args.model,
                               threshold=args.threshold)

    if args.predict:
        predict_wav(args.predict, pipeline=pipeline, model_path=args.model)


if __name__ == "__main__":
    main()