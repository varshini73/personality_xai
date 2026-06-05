# app_improved.py
from flask import Flask, render_template, request, jsonify
import joblib
import numpy as np
from sentence_transformers import SentenceTransformer
import json
import os

app = Flask(__name__)

# Global variables for models
encoder = None
classifier = None
trait_models = {}
TRAITS = ['openness', 'conscientiousness', 'extraversion', 'agreeableness', 'neuroticism']

def load_models():
    global encoder, classifier, trait_models
    
    print("Loading models...")
    model_dir = 'models'
    
    # Load sentence encoder
    encoder = SentenceTransformer(os.path.join(model_dir, 'sentence_encoder'))
    
    # Load classifier
    classifier = joblib.load(os.path.join(model_dir, 'classifier.pkl'))
    
    # Load trait models
    for trait in TRAITS:
        model_path = os.path.join(model_dir, f'{trait}_model.pkl')
        if os.path.exists(model_path):
            trait_models[trait] = joblib.load(model_path)
    
    print("✓ All models loaded successfully!")

@app.route('/')
def index():
    return render_template('dashboard_improved.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        text = data.get('text', '')
        
        if not text:
            return jsonify({'error': 'No text provided'}), 400
        
        # Generate embedding
        embedding = encoder.encode([text])
        
        # Get personality type
        personality = classifier.predict(embedding)[0]
        
        # Get Big Five scores
        scores = {}
        for trait, model in trait_models.items():
            pred = model.predict(embedding)[0]
            # Convert back to 0-99 scale
            scores[trait] = round(float(pred * 99), 2)
        
        # Generate explanation (simplified)
        explanation = generate_explanation(text, embedding, personality)
        
        return jsonify({
            'personality_type': personality,
            'big_five_scores': scores,
            'explanation': explanation,
            'success': True
        })
        
    except Exception as e:
        return jsonify({'error': str(e), 'success': False}), 500

def generate_explanation(text, embedding, personality):
    """Generate human-readable explanation"""
    
    # Simple keyword-based explanation for demo
    # For full SHAP, implement proper SHAP explainer
    
    text_lower = text.lower()
    
    # Personality-specific keywords
    introvert_keywords = ['alone', 'quiet', 'book', 'read', 'home', 'introvert', 'solitude', 'peace']
    extrovert_keywords = ['party', 'friend', 'social', 'outgoing', 'fun', 'people', 'together', 'meet']
    
    introvert_score = sum(1 for word in introvert_keywords if word in text_lower)
    extrovert_score = sum(1 for word in extrovert_keywords if word in text_lower)
    
    if personality == 'Introvert':
        reasoning = f"Your text shows {introvert_score} introvert-related words (like 'alone', 'quiet') compared to {extrovert_score} extrovert words. This suggests you prefer solitary activities and smaller social circles."
    elif personality == 'Extrovert':
        reasoning = f"Your text shows {extrovert_score} extrovert-related words (like 'party', 'friends') compared to {introvert_score} introvert words. This suggests you gain energy from social interactions."
    else:
        reasoning = f"Your text has a balanced mix of introvert ({introvert_score}) and extrovert ({extrovert_score}) indicators, suggesting you enjoy both social settings and alone time."
    
    return reasoning

@app.route('/api/metrics')
def get_metrics():
    """Return model metrics for dashboard"""
    try:
        with open('models/metrics.json', 'r') as f:
            metrics = json.load(f)
        return jsonify(metrics)
    except:
        return jsonify({'error': 'Metrics not found'}), 404

if __name__ == '__main__':
    load_models()
    print("\n🚀 Server starting at http://localhost:5000")
    app.run(debug=True, port=5000)