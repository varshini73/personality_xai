# src/train_llm_fixed.py - FIXED VERSION
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
from datasets import Dataset, load_dataset
from sklearn.metrics import mean_squared_error, r2_score
import numpy as np
import pandas as pd
import re
import os
import warnings
warnings.filterwarnings('ignore')

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'http\S+', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text[:512]

def train_llm_champion():
    print("\n" + "="*60)
    print("🏆 LLM CHAMPION - DistilRoBERTa (FIXED)")
    print("="*60)
    
    # Check device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    if device == "cpu":
        print("\n⚠️ WARNING: Running on CPU will be slow!")
        print("   Consider using Google Colab for GPU training")
        print("   Continuing anyway...\n")
    
    # Load data
    print("\n📚 Loading PANDORA dataset...")
    ds = load_dataset("Fatima0923/Automated-Personality-Prediction")
    df = pd.concat([ds[split].to_pandas() for split in ds.keys()], ignore_index=True)
    
    # Clean text
    df['clean_posts'] = df['text'].apply(clean_text)
    df = df[df['clean_posts'].str.split().str.len() >= 10]
    
    # Use smaller subset for CPU
    if device == "cpu":
        df = df.sample(n=5000, random_state=42)  # 5k samples for CPU
    else:
        df = df.sample(n=20000, random_state=42)  # 20k samples for GPU
    
    print(f"✅ Using {len(df)} samples")
    
    # Normalize traits
    traits = ['openness', 'conscientiousness', 'extraversion', 'agreeableness', 'neuroticism']
    for trait in traits:
        df[trait] = df[trait] / 99.0
    
    # Convert to HuggingFace Dataset
    dataset = Dataset.from_pandas(df[['clean_posts'] + traits])
    
    # Split
    dataset = dataset.train_test_split(test_size=0.2, seed=42)
    
    # Load model and tokenizer
    print("\n🔧 Loading DistilRoBERTa model...")
    model_name = "distilroberta-base"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, 
        num_labels=5,
        problem_type="regression"
    )
    
    # Tokenize function
    def tokenize_function(examples):
        return tokenizer(
            examples['clean_posts'], 
            padding="max_length", 
            truncation=True, 
            max_length=256
        )
    
    print("\n📝 Tokenizing data...")
    tokenized_datasets = dataset.map(tokenize_function, batched=True)
    
    # Remove text column
    tokenized_datasets = tokenized_datasets.remove_columns(['clean_posts'])
    
    # Set format for PyTorch
    tokenized_datasets.set_format("torch", columns=['input_ids', 'attention_mask'] + traits)
    
    # FIXED: Use 'eval_strategy' instead of 'evaluation_strategy' (newer version)
    training_args = TrainingArguments(
        output_dir="./results",
        num_train_epochs=3,
        per_device_train_batch_size=4,  # Smaller batch for CPU
        per_device_eval_batch_size=4,
        warmup_steps=100,
        weight_decay=0.01,
        logging_dir="./logs",
        logging_steps=50,
        eval_strategy="epoch",  # ← FIXED: changed from evaluation_strategy
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        report_to="none",
        fp16=False,  # Disable fp16 for CPU
    )
    
    # Define metrics
    def compute_metrics(eval_pred):
        predictions, labels = eval_pred
        rmse_scores = []
        r2_scores = []
        
        for i in range(5):
            rmse = np.sqrt(mean_squared_error(labels[:, i], predictions[:, i]))
            r2 = r2_score(labels[:, i], predictions[:, i])
            rmse_scores.append(rmse)
            r2_scores.append(r2)
        
        return {
            'avg_rmse': np.mean(rmse_scores),
            'avg_r2': np.mean(r2_scores),
        }
    
    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_datasets["train"],
        eval_dataset=tokenized_datasets["test"],
        compute_metrics=compute_metrics,
    )
    
    # Train
    print("\n🎯 Training model...")
    print("   This will take 30-60 minutes on CPU")
    print("   Progress will show below:\n")
    
    trainer.train()
    
    # Evaluate
    print("\n📊 Evaluating...")
    eval_results = trainer.evaluate()
    
    print(f"\n{'='*60}")
    print(f"RESULTS")
    print(f"{'='*60}")
    print(f"Average RMSE: {eval_results['eval_avg_rmse']:.4f}")
    print(f"Average R²:   {eval_results['eval_avg_r2']:.4f}")
    
    # Compare to base paper
    print(f"\n{'='*60}")
    print(f"COMPARISON TO BASE PAPER (RoBERTa Large)")
    print(f"{'='*60}")
    print(f"Base Paper R²: 0.2404")
    print(f"Our Model R²:  {eval_results['eval_avg_r2']:.4f}")
    
    if eval_results['eval_avg_r2'] > 0.2404:
        improvement = (eval_results['eval_avg_r2'] - 0.2404) / 0.2404 * 100
        print(f"\n🎉🎉🎉 SUCCESS! We beat the base paper!")
        print(f"   Improvement: +{improvement:.1f}%")
        print(f"   R²: {eval_results['eval_avg_r2']:.4f} > 0.2404")
    else:
        gap = 0.2404 - eval_results['eval_avg_r2']
        print(f"\n⚠️ Need more data or GPU training")
        print(f"   Gap to beat: {gap:.4f} R²")
        print(f"\n   To beat base paper, try:")
        print(f"   1. Use Google Colab with GPU (free)")
        print(f"   2. Increase samples to 50k+")
        print(f"   3. Train for 5-10 epochs")
    
    # Save model
    os.makedirs('models', exist_ok=True)
    model.save_pretrained('models/llm_champion')
    tokenizer.save_pretrained('models/llm_champion')
    print(f"\n✅ Model saved to models/llm_champion")
    
    return eval_results['eval_avg_r2']

if __name__ == '__main__':
    r2 = train_llm_champion()