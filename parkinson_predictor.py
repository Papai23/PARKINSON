"""
=============================================================================
 Parkinson's Disease Predictor — XGBoost Pipeline
=============================================================================

  Uses the 22 voice features extracted by parkinson_feature_extractor.py
  to predict the probability / percentage of Parkinson's disease.

  Two modes
  ─────────
  A) Train on the UCI Parkinson's dataset (CSV), then predict a new WAV:
        python parkinson_predictor.py --train parkinsons.csv --predict voice.wav

  B) Predict only (loads a pre-saved model):
        python parkinson_predictor.py --predict voice.wav --model saved_model.json

  UCI dataset download:
  https://archive.ics.uci.edu/ml/machine-learning-databases/parkinsons/parkinsons.data

  Install:  pip install xgboost scikit-learn numpy scipy
=============================================================================
"""

import os
import json
import argparse
import warnings
import numpy as np
import pickle

warnings.filterwarnings("ignore")

# ─── Lazy imports (with helpful error messages) ────────────────────────────

def _import_xgboost():
    try:
        import xgboost as xgb
        return xgb
    except ImportError:
        raise ImportError("XGBoost not found. Install it with:  pip install xgboost")


def _import_sklearn():
    try:
        from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
        from sklearn.preprocessing import StandardScaler
        from sklearn.metrics import (accuracy_score, classification_report,
                                     confusion_matrix, roc_auc_score)
        return (train_test_split, StratifiedKFold, cross_val_score,
                StandardScaler, accuracy_score, classification_report,
                confusion_matrix, roc_auc_score)
    except ImportError:
        raise ImportError("scikit-learn not found.  pip install scikit-learn")


# ─── UCI feature column names (same order as CSV) ─────────────────────────

UCI_FEATURE_COLS = [
    "MDVP:Fo(Hz)", "MDVP:Fhi(Hz)", "MDVP:Flo(Hz)",
    "MDVP:Jitter(%)", "MDVP:Jitter(Abs)", "MDVP:RAP",
    "MDVP:PPQ", "Jitter:DDP",
    "MDVP:Shimmer", "MDVP:Shimmer(dB)", "Shimmer:APQ3",
    "Shimmer:APQ5", "MDVP:APQ", "Shimmer:DDA",
    "NHR", "HNR",
    "RPDE", "DFA", "spread1", "spread2", "D2", "PPE",
]

LABEL_COL = "status"   # 1 = Parkinson's, 0 = Healthy


# ─────────────────────────────────────────────────────────────────────────────
# Dataset utilities
# ─────────────────────────────────────────────────────────────────────────────

def load_uci_csv(csv_path: str):
    """
    Load the UCI Parkinson's dataset CSV.
    Handles both the original (with 'name' col) and plain numeric CSVs.
    Returns X (n, 22) float array and y (n,) int array.
    """
    import csv

    with open(csv_path, newline='') as f:
        reader = csv.DictReader(f)
        rows   = list(reader)

    if not rows:
        raise ValueError(f"Empty CSV: {csv_path}")

    # Detect if numeric features are present
    cols = list(rows[0].keys())
    missing = [c for c in UCI_FEATURE_COLS if c not in cols]
    if missing:
        raise ValueError(
            f"CSV is missing expected columns: {missing}\n"
            f"Columns found: {cols}"
        )

    X, y = [], []
    for row in rows:
        try:
            x_row = [float(row[c]) for c in UCI_FEATURE_COLS]
            label = int(float(row[LABEL_COL]))
            X.append(x_row)
            y.append(label)
        except (ValueError, KeyError):
            continue     # skip malformed rows

    X = np.array(X, dtype=np.float64)
    y = np.array(y, dtype=np.int32)
    print(f"[+] Loaded {len(X)} samples from '{csv_path}'  "
          f"| Parkinson's: {y.sum()}  Healthy: {(y == 0).sum()}")
    return X, y


# ─────────────────────────────────────────────────────────────────────────────
# Model training
# ─────────────────────────────────────────────────────────────────────────────

class ParkinsonsXGBModel:
    """
    XGBoost wrapper tailored for Parkinson's voice classification.

    Attributes
    ----------
    model   : xgb.XGBClassifier
    scaler  : sklearn StandardScaler
    threshold : float   — probability threshold for positive class
    """

    def __init__(self, threshold: float = 0.5):
        xgb = _import_xgboost()
        self.model = xgb.XGBClassifier(
            n_estimators      = 300,
            max_depth         = 4,
            learning_rate     = 0.05,
            subsample         = 0.8,
            colsample_bytree  = 0.8,
            min_child_weight  = 3,
            gamma             = 0.1,
            reg_alpha         = 0.1,
            reg_lambda        = 1.0,
            scale_pos_weight  = 1,        # adjust if classes very unbalanced
            use_label_encoder = False,
            eval_metric       = "logloss",
            random_state      = 42,
            n_jobs            = -1,
        )
        (self._train_test_split, self._StratifiedKFold,
         self._cross_val_score, StandardScaler,
         self._accuracy_score, self._classification_report,
         self._confusion_matrix, self._roc_auc_score) = _import_sklearn()
        self.scaler    = StandardScaler()
        self.threshold = threshold
        self.is_fitted = False

    # ── Training ─────────────────────────────────────────────────────────────

    def train(self, X: np.ndarray, y: np.ndarray,
              test_size: float = 0.2, cv_folds: int = 5):
        """
        Train model with train/test split + cross-validation.
        Prints a full evaluation report.
        """
        # Split
        X_tr, X_te, y_tr, y_te = self._train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )

        # Scale
        X_tr_s = self.scaler.fit_transform(X_tr)
        X_te_s  = self.scaler.transform(X_te)

        # Fit
        print("\n[+] Training XGBoost model …")
        self.model.fit(
            X_tr_s, y_tr,
            eval_set=[(X_te_s, y_te)],
            verbose=False,
        )
        self.is_fitted = True

        # ── Evaluation ───────────────────────────────────────────────────────
        y_pred_prob = self.model.predict_proba(X_te_s)[:, 1]
        y_pred      = (y_pred_prob >= self.threshold).astype(int)

        acc  = self._accuracy_score(y_te, y_pred)
        auc  = self._roc_auc_score(y_te, y_pred_prob)
        cm   = self._confusion_matrix(y_te, y_pred)
        rep  = self._classification_report(y_te, y_pred,
                                           target_names=["Healthy", "Parkinson's"])

        print("\n" + "═" * 55)
        print("  Model Evaluation Report")
        print("═" * 55)
        print(f"  Test accuracy  : {acc * 100:.2f}%")
        print(f"  ROC-AUC score  : {auc:.4f}")
        print(f"\n  Confusion Matrix:")
        print(f"               Predicted")
        print(f"               Healthy   PD")
        print(f"  Actual  Healthy  {cm[0,0]:>4}     {cm[0,1]:>4}")
        print(f"         PD       {cm[1,0]:>4}     {cm[1,1]:>4}")
        print(f"\n  Classification Report:\n{rep}")

        # ── Cross-validation ─────────────────────────────────────────────────
        X_all_s = self.scaler.transform(X)
        cv      = self._StratifiedKFold(n_splits=cv_folds, shuffle=True,
                                         random_state=42)
        cv_scores = self._cross_val_score(
            self.model, X_all_s, y, cv=cv, scoring="roc_auc"
        )
        print(f"  {cv_folds}-Fold CV AUC : {cv_scores.mean():.4f} "
              f"± {cv_scores.std():.4f}")

        # ── Feature importance ───────────────────────────────────────────────
        importances = self.model.feature_importances_
        ranked      = np.argsort(importances)[::-1]
        print("\n  Top-10 Feature Importances:")
        print(f"  {'Rank':<5} {'Feature':<25} {'Importance':>10}")
        print("  " + "─" * 42)
        for rank, idx in enumerate(ranked[:10], 1):
            print(f"  {rank:<5} {UCI_FEATURE_COLS[idx]:<25} "
                  f"{importances[idx]:>10.4f}")
        print("═" * 55)

        return {"accuracy": acc, "auc": auc, "cv_auc": cv_scores.mean()}

    # ── Prediction ───────────────────────────────────────────────────────────

    def predict(self, feature_vector: np.ndarray) -> dict:
        """
        Predict Parkinson's probability for a single feature vector.

        Parameters
        ----------
        feature_vector : np.ndarray  shape (22,)

        Returns
        -------
        dict with keys:
          probability   — float 0–1
          percentage    — float 0–100
          prediction    — "Parkinson's Disease" | "Healthy"
          confidence    — "High" | "Moderate" | "Low"
          risk_level    — "Very High" | "High" | "Moderate" | "Low" | "Very Low"
          feature_contributions  — dict of feature contributions (SHAP-lite)
        """
        if not self.is_fitted:
            raise RuntimeError("Model is not trained yet. Call .train() first.")

        fv = feature_vector.reshape(1, -1)
        fv_scaled = self.scaler.transform(fv)

        prob = float(self.model.predict_proba(fv_scaled)[0, 1])
        pct  = prob * 100.0
        pred = "Parkinson's Disease" if prob >= self.threshold else "Healthy"

        # Confidence tier
        dist_from_boundary = abs(prob - self.threshold)
        if dist_from_boundary >= 0.35:
            conf = "High"
        elif dist_from_boundary >= 0.15:
            conf = "Moderate"
        else:
            conf = "Low"

        # Risk level
        if pct >= 85:
            risk = "Very High"
        elif pct >= 65:
            risk = "High"
        elif pct >= 45:
            risk = "Moderate"
        elif pct >= 25:
            risk = "Low"
        else:
            risk = "Very Low"

        # Simple sensitivity analysis (feature contributions)
        contrib = {}
        for i, name in enumerate(UCI_FEATURE_COLS):
            fv_mod                  = fv_scaled.copy()
            fv_mod[0, i]            = 0.0    # zero-out (= mean after scaling)
            prob_mod                = float(self.model.predict_proba(fv_mod)[0, 1])
            contrib[name]           = round(prob - prob_mod, 4)

        return {
            "probability"           : round(prob, 4),
            "percentage"            : round(pct, 2),
            "prediction"            : pred,
            "confidence"            : conf,
            "risk_level"            : risk,
            "feature_contributions" : contrib,
        }

    # ── Persistence ──────────────────────────────────────────────────────────

    def save(self, path: str):
        """Save model + scaler to a pickle file."""
        with open(path, "wb") as f:
            pickle.dump({"model": self.model,
                         "scaler": self.scaler,
                         "threshold": self.threshold}, f)
        print(f"[+] Model saved → '{path}'")

    def load(self, path: str):
        """Load model + scaler from a pickle file."""
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.model     = data["model"]
        self.scaler    = data["scaler"]
        self.threshold = data.get("threshold", 0.5)
        self.is_fitted = True
        print(f"[+] Model loaded ← '{path}'")


# ─────────────────────────────────────────────────────────────────────────────
# Pretty prediction report
# ─────────────────────────────────────────────────────────────────────────────

def print_prediction_report(result: dict, wav_path: str = ""):
    bar_len = 40
    filled  = int(result["percentage"] / 100 * bar_len)
    bar     = "█" * filled + "░" * (bar_len - filled)

    color_open  = ""   # No ANSI in plain text; can enable below
    color_close = ""

    print("\n╔══════════════════════════════════════════════════════╗")
    print("║     PARKINSON'S DISEASE PREDICTION REPORT           ║")
    print("╠══════════════════════════════════════════════════════╣")
    if wav_path:
        fname = os.path.basename(wav_path)
        print(f"║  Voice file  : {fname:<37}║")
    print(f"║  Prediction  : {result['prediction']:<37}║")
    print(f"║  Probability : {result['percentage']:.1f}%{'':<33}║")
    print(f"║  [{bar}] {result['percentage']:5.1f}% ║")
    print(f"║  Risk Level  : {result['risk_level']:<37}║")
    print(f"║  Confidence  : {result['confidence']:<37}║")
    print("╠══════════════════════════════════════════════════════╣")
    print("║  Top Contributing Features:                          ║")
    contrib = result["feature_contributions"]
    sorted_contrib = sorted(contrib.items(), key=lambda x: abs(x[1]), reverse=True)
    for feat, val in sorted_contrib[:5]:
        direction = "↑ risk" if val > 0 else "↓ risk"
        print(f"║   {feat:<24}  {val:>+7.4f}  ({direction})  ║")
    print("╠══════════════════════════════════════════════════════╣")
    print("║  ⚠  This tool is for RESEARCH purposes only.        ║")
    print("║     Always consult a qualified medical professional. ║")
    print("╚══════════════════════════════════════════════════════╝")


# ─────────────────────────────────────────────────────────────────────────────
# Programmatic API (import this in your own scripts)
# ─────────────────────────────────────────────────────────────────────────────

def train_from_csv(csv_path: str, save_path: str = None) -> "ParkinsonsXGBModel":
    """
    Train a Parkinson's XGBoost model from the UCI CSV dataset.

    Parameters
    ----------
    csv_path  : path to parkinsons.data / parkinsons.csv
    save_path : if given, saves the trained model here

    Returns
    -------
    Fitted ParkinsonsXGBModel
    """
    X, y  = load_uci_csv(csv_path)
    mdl   = ParkinsonsXGBModel(threshold=0.5)
    mdl.train(X, y)
    if save_path:
        mdl.save(save_path)
    return mdl


def predict_from_wav(wav_path: str,
                     model: "ParkinsonsXGBModel" = None,
                     model_path: str = None,
                     csv_path: str = None,
                     verbose: bool = True) -> dict:
    """
    End-to-end: extract features from WAV → predict Parkinson's risk.

    Supply ONE of:
        model      — an already-trained ParkinsonsXGBModel instance
        model_path — path to a .pkl file to load from disk
        csv_path   — path to UCI CSV, will train on-the-fly (demo only)

    Returns
    -------
    dict with keys: probability, percentage, prediction, confidence,
                    risk_level, feature_contributions, features
    """
    from parkinson_feature_extractor import extract_features

    # Extract voice features
    feats  = extract_features(wav_path, verbose=verbose)
    fv     = feats["feature_vector"]

    # Resolve model
    if model is None:
        model = ParkinsonsXGBModel()
        if model_path and os.path.exists(model_path):
            model.load(model_path)
        elif csv_path:
            print("[!] No saved model found. Training from CSV (demo mode).")
            X, y = load_uci_csv(csv_path)
            model.train(X, y)
        else:
            raise ValueError(
                "Provide one of: model, model_path (existing .pkl), or csv_path."
            )

    result          = model.predict(fv)
    result["features"] = {k: v for k, v in feats.items()
                          if k != "feature_vector"}

    if verbose:
        print_prediction_report(result, wav_path)

    return result


# ─────────────────────────────────────────────────────────────────────────────
# CLI entry point
# ─────────────────────────────────────────────────────────────────────────────

def _cli():
    parser = argparse.ArgumentParser(
        description="Parkinson's Disease Detection from Voice (XGBoost)",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument("--train",   metavar="CSV",
                        help="Path to UCI Parkinson's dataset CSV (for training)")
    parser.add_argument("--predict", metavar="WAV",
                        help="Path to .wav file to predict")
    parser.add_argument("--model",   metavar="PKL",
                        default="parkinsons_model.pkl",
                        help="Model file to load/save (default: parkinsons_model.pkl)")
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="Decision threshold (default: 0.5)")

    args = parser.parse_args()

    if not args.train and not args.predict:
        parser.print_help()
        return

    mdl = None

    # ── Training phase ────────────────────────────────────────────────────
    if args.train:
        X, y = load_uci_csv(args.train)
        mdl  = ParkinsonsXGBModel(threshold=args.threshold)
        mdl.train(X, y)
        mdl.save(args.model)

    # ── Prediction phase ──────────────────────────────────────────────────
    if args.predict:
        from parkinson_feature_extractor import extract_features

        feats  = extract_features(args.predict, verbose=True)
        fv     = feats["feature_vector"]

        if mdl is None:
            mdl = ParkinsonsXGBModel(threshold=args.threshold)
            if os.path.exists(args.model):
                mdl.load(args.model)
            else:
                print(f"[!] Model file '{args.model}' not found.")
                print("    Re-train with --train <csv> or supply a saved model.")
                return

        result = mdl.predict(fv)
        print_prediction_report(result, args.predict)


# ─────────────────────────────────────────────────────────────────────────────
# Demo: synthetic test (no real WAV / CSV needed)
# ─────────────────────────────────────────────────────────────────────────────

def _demo():
    """
    Full demo using:
      - Synthetic UCI-like training data (mimics real dataset statistics)
      - A synthetic voice WAV for prediction
    """
    import tempfile
    from scipy.io.wavfile import write as wav_write
    from parkinson_feature_extractor import extract_features

    print("\n" + "═" * 60)
    print("  DEMO MODE — Synthetic data (no real files needed)")
    print("═" * 60)

    rng = np.random.default_rng(0)

    # ── Synthesise UCI-like training data ────────────────────────────────
    n_healthy  = 48
    n_pd       = 147

    # Healthy voice statistics (approximate UCI means for healthy subjects)
    healthy_means = np.array([
        154.2, 197.1, 116.3,          # F0 features
        0.0034, 0.000022, 0.0018, 0.0020, 0.0054,  # Jitter
        0.018, 0.167, 0.0094, 0.011, 0.016, 0.028,  # Shimmer
        0.011, 24.7,                   # NHR, HNR
        0.43, 0.71, -5.9, 0.17, 2.1, 0.12,  # Nonlinear
    ])
    healthy_std = healthy_means * 0.12
    X_healthy = rng.normal(healthy_means, healthy_std,
                           size=(n_healthy, 22))

    # PD voice statistics (higher jitter/shimmer, lower HNR)
    pd_means = np.array([
        145.3, 188.4, 105.2,
        0.0065, 0.000045, 0.0038, 0.0040, 0.011,
        0.037, 0.32, 0.019, 0.022, 0.034, 0.057,
        0.025, 19.0,
        0.54, 0.83, -6.7, 0.22, 2.6, 0.21,
    ])
    pd_std = pd_means * 0.15
    X_pd   = rng.normal(pd_means, pd_std, size=(n_pd, 22))

    X = np.vstack([X_healthy, X_pd])
    y = np.array([0] * n_healthy + [1] * n_pd, dtype=np.int32)

    # ── Train ────────────────────────────────────────────────────────────
    mdl = ParkinsonsXGBModel(threshold=0.5)
    mdl.train(X, y)

    # ── Synthesise a "Parkinson's" voice WAV ─────────────────────────────
    sr_test  = 22050
    duration = 3.0
    f0_hz    = 130.0    # lower, irregular pitch (PD-like)

    t = np.linspace(0, duration, int(sr_test * duration), endpoint=False)
    signal = np.zeros_like(t)

    for h in range(1, 6):
        amp          = (1.0 / h) * rng.uniform(0.8, 1.2)  # shimmer
        jitter_noise = rng.normal(0, 0.005, len(t)).cumsum() * 0.0005
        signal += amp * np.sin(2 * np.pi * h * f0_hz * (t + jitter_noise))

    # Add more noise (NHR↑ typical in PD)
    signal += 0.12 * rng.standard_normal(len(t))
    signal /= np.max(np.abs(signal))

    tmp_wav = tempfile.mktemp(suffix=".wav")
    wav_write(tmp_wav, sr_test, (signal * 32767).astype(np.int16))

    # ── Predict ──────────────────────────────────────────────────────────
    print("\n[+] Predicting from synthetic voice WAV …")
    feats  = extract_features(tmp_wav, verbose=True)
    result = mdl.predict(feats["feature_vector"])
    print_prediction_report(result, tmp_wav)

    import os
    os.unlink(tmp_wav)
    print("\n[DEMO COMPLETE]")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        _cli()
    else:
        # No CLI args → run the built-in demo
        _demo()
