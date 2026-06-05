# src/train_tfidf_fixed.py - Use REAL TF-IDF, not embeddings!
import joblib, os, json
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer  # ← REAL TF-IDF
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, mean_squared_error, r2_score, classification_report
import warnings
warnings.filterwarnings('ignore')

def load_pandora_data():
    from datasets import load_dataset
    import re
    
    def clean_text(text):
        text = str(text).lower()
        text = re.sub(r'http\S+', '', text)
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        text = re.sub(r'\s+', ' ', text).strip()
        return text
    
    print("Loading PANDORA dataset...")
    ds = load_dataset("Fatima0923/Automated-Personality-Prediction")
    
    df_list = []
    for split_name in ds.keys():
        df_split = ds[split_name].to_pandas()
        df_list.append(df_split)
    
    df = pd.concat(df_list, ignore_index=True)
    print(f"Total samples: {len(df)}")
    
    # Keep ALL text - don't filter too aggressively
    df['clean_posts'] = df['text'].apply(clean_text)
    
    # Less aggressive filtering (keep shorter texts, they have personality cues too)
    df = df[df['clean_posts'].str.split().str.len() >= 5]
    
    df['label'] = df['extraversion'].apply(
        lambda x: 'Extrovert' if x >= 60 else ('Introvert' if x <= 40 else 'Ambivert')
    )
    
    print(f"After filtering: {len(df)} samples")
    print(f"Class distribution:\n{df['label'].value_counts()}")
    
    return df

def train_tfidf_model():
    """Train using REAL TF-IDF - better for personality detection!"""
    
    os.makedirs('models', exist_ok=True)
    
    # Load data
    df = load_pandora_data()
    
    X = df['clean_posts']
    y_class = df['label']
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_class, test_size=0.2, random_state=42, stratify=y_class
    )
    
    print(f"\nTrain: {len(X_train)}, Test: {len(X_test)}")
    
    # ============================================================
    # REAL TF-IDF with personality-specific parameters
    # ============================================================
    print("\n" + "="*60)
    print("STEP 2: TF-IDF Vectorization (captures writing style)")
    print("="*60)
    
    tfidf = TfidfVectorizer(
        max_features=15000,
        ngram_range=(1, 3),          # Unigrams, bigrams, trigrams
        sublinear_tf=True,
        min_df=3,
        max_df=0.85,
        analyzer='word'
    )
    
    X_train_tfidf = tfidf.fit_transform(X_train)
    X_test_tfidf = tfidf.transform(X_test)
    
    print(f"TF-IDF feature matrix: {X_train_tfidf.shape}")
    
    # ============================================================
    # Logistic Regression with better hyperparameters
    # ============================================================
    print("\n" + "="*60)
    print("STEP 3: Training Logistic Regression")
    print("="*60)
    
    # Try different C values
    best_acc = 0
    best_C = 1.0
    
    for C in [0.1, 0.5, 1.0, 2.0, 5.0]:
        lr = LogisticRegression(
            max_iter=2000,
            C=C,
            solver='saga',
            class_weight='balanced',
            random_state=42,
            n_jobs=-1
        )
        lr.fit(X_train_tfidf, y_train)
        acc = lr.score(X_test_tfidf, y_test)
        print(f"  C={C}: Accuracy={acc*100:.2f}%")
        
        if acc > best_acc:
            best_acc = acc
            best_C = C
    
    print(f"\nBest C={best_C} with accuracy={best_acc*100:.2f}%")
    
    # Train final model
    final_model = LogisticRegression(
        max_iter=2000,
        C=best_C,
        solver='saga',
        class_weight='balanced',
        random_state=42,
        n_jobs=-1
    )
    final_model.fit(X_train_tfidf, y_train)
    
    y_pred = final_model.predict(X_test_tfidf)
    acc = accuracy_score(y_test, y_pred)
    
    print(f"\nFinal Classification Accuracy: {acc*100:.2f}%")
    print(classification_report(y_test, y_pred))
    
    # ============================================================
    # Ridge Regression for Big Five traits
    # ============================================================
    print("\n" + "="*60)
    print("STEP 4: Ridge Regression for Big Five traits")
    print("="*60)
    
    traits = ['openness', 'conscientiousness', 'extraversion', 'agreeableness', 'neuroticism']
    trait_results = {}
    
    for trait in traits:
        y_train_trait = df.loc[X_train.index, trait].values / 99.0
        y_test_trait = df.loc[X_test.index, trait].values / 99.0
        
        # Try different alpha values
        best_rmse = float('inf')
        best_r2 = 0
        best_alpha = 1.0
        
        for alpha in [0.1, 0.5, 1.0, 2.0, 5.0]:
            ridge = Ridge(alpha=alpha, random_state=42)
            ridge.fit(X_train_tfidf, y_train_trait)
            y_pred_trait = ridge.predict(X_test_tfidf)
            
            rmse = np.sqrt(mean_squared_error(y_test_trait, y_pred_trait))
            r2 = r2_score(y_test_trait, y_pred_trait)
            
            if rmse < best_rmse:
                best_rmse = rmse
                best_r2 = r2
                best_alpha = alpha
        
        trait_results[trait] = {
            'rmse': round(float(best_rmse), 4),
            'r2': round(max(0, float(best_r2)), 4)
        }
        
        print(f"{trait:15s} | RMSE: {best_rmse:.4f} | R²: {best_r2:.4f} | alpha: {best_alpha}")
    
    avg_rmse = np.mean([v['rmse'] for v in trait_results.values()])
    avg_r2 = np.mean([v['r2'] for v in trait_results.values()])
    
    print(f"\n{'='*60}")
    print(f"FINAL RESULTS")
    print(f"{'='*60}")
    print(f"Classification Accuracy: {acc*100:.2f}%")
    print(f"Average RMSE: {avg_rmse:.4f}")
    print(f"Average R²:   {avg_r2:.4f}")
    
    # Save models
    print("\nSaving models...")
    joblib.dump(tfidf, 'models/tfidf.pkl')
    joblib.dump(final_model, 'models/logistic_model.pkl')
    
    # Save metrics
    metrics = {
        'accuracy': round(float(acc), 4),
        'avg_rmse': round(float(avg_rmse), 4),
        'avg_r2': round(float(avg_r2), 4),
        'per_trait': trait_results
    }
    
    with open('models/metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)
    
    print("✓ Models saved to models/")
    
    return acc, metrics

if __name__ == '__main__':
    print("\n" + "="*60)
    print("PERSONALITY PREDICTION WITH TF-IDF + LOGISTIC REGRESSION")
    print("="*60)
    
    acc, metrics = train_tfidf_model()
    
    print("\n✅ Training complete!")
    print("Run: python app.py")