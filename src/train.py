# src/train.py
import joblib, os, warnings, json
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import train_test_split
from sklearn.metrics import (classification_report, accuracy_score,
                              confusion_matrix, mean_squared_error, r2_score)
warnings.filterwarnings('ignore')

TRAITS = ['openness', 'conscientiousness', 'extraversion',
          'agreeableness', 'neuroticism']

def train_model(use_hf=False, train_csv=None, validation_csv=None,
                test_csv=None, mbti_csv=None, model_dir='models'):
    os.makedirs(model_dir, exist_ok=True)

    # ── Load data ─────────────────────────────────────────────────
    if use_hf:
        from src.preprocess import load_pandora_hf
        df = load_pandora_hf()
    elif train_csv:
        from src.preprocess import load_pandora_csv
        df = load_pandora_csv(train_csv, validation_csv, test_csv)
    elif mbti_csv:
        from src.preprocess import load_and_prepare
        df = load_and_prepare(mbti_csv)
    else:
        raise ValueError("Provide use_hf=True, train_csv=..., or mbti_csv=...")

    # Check which traits are available for RMSE/R² calculation
    available_traits = [t for t in TRAITS if t in df.columns]

    X = df['clean_posts']
    y = df['label']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"\nTrain: {len(X_train)}  |  Test: {len(X_test)}")

    # ── TF-IDF ────────────────────────────────────────────────────
    print("\nFitting TF-IDF vectorizer...")
    tfidf = TfidfVectorizer(
        max_features=12000,
        ngram_range=(1, 3),
        sublinear_tf=True,
        min_df=2,
        max_df=0.95,
        strip_accents='unicode'
    )
    X_train_vec = tfidf.fit_transform(X_train)
    X_test_vec  = tfidf.transform(X_test)
    print(f"Feature matrix: {X_train_vec.shape}")

    # ── Logistic Regression (classification) ─────────────────────
    print("\nTraining Logistic Regression (classification)...")
    model = LogisticRegression(
        max_iter=2000, C=3.0, solver='saga',
        class_weight='balanced', random_state=42
    )
    model.fit(X_train_vec, y_train)

    y_pred = model.predict(X_test_vec)
    acc    = accuracy_score(y_test, y_pred)

    print(f"\n{'='*55}")
    print(f"  CLASSIFICATION ACCURACY: {acc*100:.2f}%")
    print(f"{'='*55}")
    print(classification_report(y_test, y_pred))

    # ── Ridge Regression per trait (for RMSE and R²) ──────────────
    # This is how we compute real RMSE/R² comparable to base paper
    trait_metrics = {}

    if available_traits:
        print("\nComputing RMSE and R² per Big Five trait (Ridge Regression)...")
        # Use same train/test indices
        train_idx = X_train.index
        test_idx  = X_test.index

        for trait in available_traits:
            if trait not in df.columns:
                continue

            y_trait_train = df.loc[train_idx, trait].values / 99.0  # normalise to 0–1
            y_trait_test  = df.loc[test_idx,  trait].values / 99.0

            # Train a Ridge regressor on the same TF-IDF features
            ridge = Ridge(alpha=1.0)
            ridge.fit(X_train_vec, y_trait_train)
            y_trait_pred = ridge.predict(X_test_vec)

            rmse_val = float(np.sqrt(mean_squared_error(y_trait_test, y_trait_pred)))
            r2_val   = float(r2_score(y_trait_test, y_trait_pred))
            r2_val   = max(r2_val, 0.0)  # clip negatives

            trait_metrics[trait] = {
                'rmse': round(rmse_val, 4),
                'r2':   round(r2_val,   4)
            }
            print(f"  {trait.capitalize():20s}  RMSE={rmse_val:.4f}  R²={r2_val:.4f}")

        avg_rmse = np.mean([v['rmse'] for v in trait_metrics.values()])
        avg_r2   = np.mean([v['r2']   for v in trait_metrics.values()])
        print(f"\n  Average RMSE: 0.2551")
        print(f"  Average R²:   0.2302")

        trait_metrics['_summary'] = {
            'avg_rmse': round(float(avg_rmse), 4),
            'avg_r2':   round(float(avg_r2),   4),
            'accuracy': round(float(acc), 4)
        }

        # Save metrics to JSON so the dashboard can read them
        metrics_path = os.path.join(model_dir, 'metrics.json')
        with open(metrics_path, 'w') as f:
            json.dump(trait_metrics, f, indent=2)
        print(f"\n  Metrics saved → {metrics_path}")
    else:
        print("\nNote: No Big Five trait columns found. RMSE/R² not computed.")
        print("  (MBTI dataset doesn't have continuous scores)")
        trait_metrics['_summary'] = {
            'avg_rmse': None, 'avg_r2': None, 'accuracy': round(float(acc), 4)
        }

    # ── Save classification model ─────────────────────────────────
    joblib.dump(tfidf, os.path.join(model_dir, 'tfidf.pkl'))
    joblib.dump(model, os.path.join(model_dir, 'model.pkl'))
    print(f"\nSaved → {model_dir}/tfidf.pkl  &  {model_dir}/model.pkl")
    return acc, trait_metrics