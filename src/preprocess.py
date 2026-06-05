# src/preprocess.py
import re
import pandas as pd

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'http\S+', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def label_from_extraversion(ext_score):
    if ext_score >= 60:
        return 'Extrovert'
    elif ext_score <= 40:
        return 'Introvert'
    else:
        return 'Ambivert'

def load_pandora_hf() -> pd.DataFrame:
    from datasets import load_dataset
    print("Downloading from HuggingFace: Fatima0923/Automated-Personality-Prediction")
    ds = load_dataset("Fatima0923/Automated-Personality-Prediction")

    frames = []
    for split_name in ds.keys():
        df_split = ds[split_name].to_pandas()
        df_split['split'] = split_name
        frames.append(df_split)
        print(f"  {split_name}: {len(df_split)} rows")

    df = pd.concat(frames, ignore_index=True)
    print(f"  Total combined: {len(df)} rows")
    return _process_pandora_df(df)

def load_pandora_csv(train_path, validation_path=None, test_path=None):
    frames = []
    print(f"Loading train CSV: {train_path}")
    frames.append(pd.read_csv(train_path))
    if validation_path:
        frames.append(pd.read_csv(validation_path))
    if test_path:
        frames.append(pd.read_csv(test_path))
    df = pd.concat(frames, ignore_index=True)
    return _process_pandora_df(df)

def _process_pandora_df(df: pd.DataFrame) -> pd.DataFrame:
    required = ['text', 'extraversion']
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}. Available: {list(df.columns)}")

    df = df.dropna(subset=['text', 'extraversion'])
    df = df[df['text'].astype(str).str.strip() != '']

    # ================================================================
    # FIXED: DON'T OVER-AGGREGATE - Keep individual comments!
    # The model needs to learn from individual posts, not author averages
    # ================================================================
    
    # Just clean the text - NO GROUPING
    df['clean_posts'] = df['text'].apply(clean_text)
    
    # Filter out very short posts (less than 10 words)
    df = df[df['clean_posts'].str.split().str.len() >= 10].reset_index(drop=True)
    
    # Create label from extraversion score
    df['label'] = df['extraversion'].apply(label_from_extraversion)
    
    print(f"Final dataset: {len(df)} documents")
    print(f"Class distribution:")
    vc = df['label'].value_counts()
    for label, count in vc.items():
        print(f"  {label}: {count} ({count/len(df)*100:.1f}%)")
    
    # Show Big Five trait stats if available
    trait_cols = ['openness', 'conscientiousness', 'extraversion', 
                  'agreeableness', 'neuroticism']
    available = [c for c in trait_cols if c in df.columns]
    if available:
        print(f"\nBig Five trait ranges (0-99 scale):")
        for trait in available:
            print(f"  {trait}: {df[trait].min():.0f} - {df[trait].max():.0f} (mean: {df[trait].mean():.1f})")
    
    return df

# MBTI fallback (kept for compatibility)
def label_personality(mbti_type):
    introvert_types = ['INTJ','INTP','INFJ','INFP','ISTJ','ISTP','ISFJ','ISFP']
    extrovert_types = ['ENTJ','ENTP','ENFJ','ENFP','ESTJ','ESTP','ESFJ','ESFP']
    if mbti_type in introvert_types:
        return 'Introvert'
    elif mbti_type in extrovert_types:
        return 'Extrovert'
    else:
        return 'Ambivert'

def load_and_prepare(csv_path):
    df = pd.read_csv(csv_path)
    df = df.dropna()
    df['clean_posts'] = df['posts'].apply(clean_text)
    df['label'] = df['type'].apply(label_personality)
    return df