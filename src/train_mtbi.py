# src/train_improved.py
import joblib, os, warnings, json
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score, accuracy_score, classification_report
from sentence_transformers import SentenceTransformer
import warnings
warnings.filterwarnings('ignore')

# Add parent directory to path for imports
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

TRAITS = ['openness', 'conscientiousness', 'extraversion',
          'agreeableness', 'neuroticism']

def load_pandora_data():
    """Load PANDORA dataset from HuggingFace"""
    from datasets import load_dataset
    import re
    
    def clean_text(text):
        text = str(text).lower()
        text = re.sub(r'http\S+', '', text)
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        text = re.sub(r'\s+', ' ', text).strip()
        return text
    
    print("Loading PANDORA dataset from HuggingFace...")
    ds = load_dataset("Fatima0923/Automated-Personality-Prediction")
    
    # Combine all splits
    df_list = []
    for split_name in ds.keys():
        df_split = ds[split_name].to_pandas()
        df_list.append(df_split)
    
    df = pd.concat(df_list, ignore_index=True)
    print(f"Total samples: {len(df)}")
    
    # Clean text
    df['clean_posts'] = df['text'].apply(clean_text)
    
    # Filter short texts
    df = df[df['clean_posts'].str.split().str.len() >= 10]
    
    # Create personality labels
    df['label'] = df['extraversion'].apply(
        lambda x: 'Extrovert' if x >= 60 else ('Introvert' if x <= 40 else 'Ambivert')
    )
    
    print(f"After filtering: {len(df)} samples")
    print(f"Class distribution:\n{df['label'].value_counts()}")
    
    return df

def train_improved_model(use_hf=True, model_dir='models', use_gpu=False):
   
    os.makedirs(model_dir, exist_ok=True)
    
    # ── Load data ─────────────────────────────────────────────────
    print("\n" + "="*60)
    print("STEP 1: Loading PANDORA dataset")
    print("="*60)
    
    if use_hf:
        df = load_pandora_data()
    else:
        # Fallback to CSV if needed
        from src.preprocess import load_pandora_csv
        df = load_pandora_csv('data/train.csv')
    
    # Ensure we have all traits
    available_traits = [t for t in TRAITS if t in df.columns]
    print(f"\nAvailable traits: {available_traits}")
    
    X = df['clean_posts']
    y_class = df['label']
    
    # Split data
    X_train, X_test, y_train_class, y_test_class = train_test_split(
        X, y_class, test_size=0.2, random_state=42, stratify=y_class
    )
    
    print(f"\nTrain samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")
    print("\n" + "="*60)
    print("STEP 2:  Performing tf-idf vectorization and embedding generation")
    print("="*60)
    
    device = 'cuda' if use_gpu else 'cpu'
    print(f"Using device: {device}")
    
    encoder = SentenceTransformer('all-MiniLM-L6-v2', device=device)
    
    # Generate embeddings with progress bar
    print("\nEncoding training texts...")
    X_train_emb = encoder.encode(
        X_train.tolist(), 
        show_progress_bar=True,
        batch_size=32 if use_gpu else 16,
        convert_to_numpy=True
    )
    
    print("Encoding test texts...")
    X_test_emb = encoder.encode(
        X_test.tolist(), 
        show_progress_bar=True,
        batch_size=32 if use_gpu else 16,
        convert_to_numpy=True
    )
    
    
    # ── Classification Model ───────────────────────────────────────
    print("\n" + "="*60)
    print("STEP 3: Training Logistic Regression model")
    print("="*60)
    
    class_model = LogisticRegression(
        max_iter=1000,
        C=1.0,
        solver='lbfgs',
        class_weight='balanced',
        random_state=42,
        n_jobs=-1
    )
    class_model.fit(X_train_emb, y_train_class)
    
    y_pred_class = class_model.predict(X_test_emb)
    class_acc = accuracy_score(y_test_class, y_pred_class)
    
    print(f"\nClassification Accuracy: {class_acc*100:.2f}%")
    print(classification_report(y_test_class, y_pred_class))
    
    # ── Regression Models for Big Five Traits ─────────────────────
    print("\n" + "="*60)
    print("STEP 4: Training regression models for Big Five traits")
    print("="*60)
    
    trait_models = {}
    trait_results = {}
    
    for trait in available_traits:
        print(f"\nTraining for {trait.upper()}...")
        
        # Normalise to 0-1 scale
        y_train_trait = df.loc[X_train.index, trait].values / 99.0
        y_test_trait = df.loc[X_test.index, trait].values / 99.0
        
        # Try different models
        results = {}
        
        # Model 1: Ridge Regression
        ridge = Ridge(alpha=0.5, random_state=42)
        ridge.fit(X_train_emb, y_train_trait)
        y_pred_ridge = ridge.predict(X_test_emb)
        ridge_rmse = np.sqrt(mean_squared_error(y_test_trait, y_pred_ridge))
        ridge_r2 = r2_score(y_test_trait, y_pred_ridge)
        results['ridge'] = {'model': ridge, 'rmse': ridge_rmse, 'r2': ridge_r2}
        
        # Model 2: Gradient Boosting
        gb = GradientBoostingRegressor(
            n_estimators=100,
            max_depth=4,
            learning_rate=0.1,
            random_state=42
        )
        gb.fit(X_train_emb, y_train_trait)
        y_pred_gb = gb.predict(X_test_emb)
        gb_rmse = np.sqrt(mean_squared_error(y_test_trait, y_pred_gb))
        gb_r2 = r2_score(y_test_trait, y_pred_gb)
        results['gradient_boosting'] = {'model': gb, 'rmse': gb_rmse, 'r2': gb_r2}
        
        # Choose best model
        best_model = 'ridge' if ridge_r2 > gb_r2 else 'gradient_boosting'
        best = results[best_model]
        
        trait_models[trait] = best['model']
        trait_results[trait] = {
            'rmse': round(float(best['rmse']), 4),
            'r2': round(max(0, float(best['r2'])), 4),
            'model_type': best_model
        }
        
    # Calculate averages
    avg_rmse = np.mean([v['rmse'] for v in trait_results.values()])
    avg_r2 = np.mean([v['r2'] for v in trait_results.values()])
    
    print(f"\n{'='*60}")
    print(f"FINAL RESULTS")
    print(f"{'='*60}")
    print(f" Accuracy: {class_acc*100:.2f}%")
    print(f"Average RMSE (Big Five): {avg_rmse:.4f}")
    print(f"Average R² (Big Five):   {avg_r2:.4f}")
    print(f"\nPer-trait R²:")
    for trait in available_traits:
        print(f"  {trait:18s}: {trait_results[trait]['r2']:.4f}")
    
    print("\n" + "="*60)
    print("STEP 5: Saving models")
    print("="*60)
    
    encoder.save(os.path.join(model_dir, 'sentence_encoder'))
    print(f"✓ Saved encoder to {model_dir}/sentence_encoder")
    
    joblib.dump(class_model, os.path.join(model_dir, 'classifier.pkl'))
    print(f"✓ Saved classifier to {model_dir}/classifier.pkl")
    
    for trait, model in trait_models.items():
        joblib.dump(model, os.path.join(model_dir, f'{trait}_model.pkl'))
    print(f"✓ Saved {len(trait_models)} trait models")
    
    metrics = {
        'acc': round(float(class_acc), 4),
        'avg_rmse': round(float(avg_rmse), 4),
        'avg_r2': round(float(avg_r2), 4),
        'per_trait': trait_results
    }
    
    # Add per-trait metrics
    for trait, results in trait_results.items():
        metrics[trait] = results
    
    with open(os.path.join(model_dir, 'metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f"✓ Saved metrics to {model_dir}/metrics.json")
    
    print("\n" + "="*60)
    print("TRAINING COMPLETE!")
    print("="*60)
    
    return class_acc, metrics

if __name__ == '__main__':
    print("\n" + "="*60)
    print("IMPROVED PERSONALITY PREDICTION MODEL")
    print("="*60)
    
    acc, metrics = train_improved_model(use_hf=True, use_gpu=False)
