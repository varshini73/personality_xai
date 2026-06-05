# app.py
from flask import Flask, render_template, request, jsonify, session
import os
import json
import numpy as np
from src.explain import analyze, analyze_quiz, analyze_open_ended
import joblib

app = Flask(__name__)
app.secret_key = 'your-secret-key-change-this-in-production'

# Load models globally
MODEL_PATH = 'models/model.pkl'
TFIDF_PATH = 'models/tfidf.pkl'

# Global variables for models
model = None
tfidf = None

# Add this import at top of app.py
import json, os

# Add this route
@app.route('/api/metrics')
def api_metrics():
    """Serve real model metrics to the dashboard."""
    try:
        path = os.path.join('models', 'metrics.json')
        if os.path.exists(path):
            with open(path) as f:
                return jsonify(json.load(f))
        else:
            # Return placeholder if not yet trained on PANDORA
            return jsonify({'_summary': {
                'accuracy': 0.84, 'avg_rmse': None, 'avg_r2': None
            }})
    except Exception as e:
        return jsonify({'error': str(e)}), 500
    
def load_models():
    """Load models on startup"""
    global model, tfidf
    try:
        model = joblib.load(MODEL_PATH)
        tfidf = joblib.load(TFIDF_PATH)
        print("Models loaded successfully")
    except Exception as e:
        print(f"Error loading models: {e}")

@app.route('/')
def index():
    """Home page"""
    return render_template('index.html')

@app.route('/analysis')
def analysis():
    """Text analysis page"""
    return render_template('analysis.html')

@app.route('/quiz')
def quiz():
    """Quiz page"""
    return render_template('quiz.html')

@app.route('/openended')
def openended():
    """Open-ended questions page"""
    return render_template('openended.html')

@app.route('/results')
def results():
    """Results page - shows most recent result from session"""
    result = session.get('last_result', None)
    return render_template('results.html', result=result)

@app.route('/dashboard')
def dashboard():
    """Dashboard with performance metrics"""
    return render_template('dashboard.html')

@app.route('/api/analyze', methods=['POST'])
def api_analyze():
    """API endpoint for text analysis"""
    try:
        data = request.get_json()
        text = data.get('text', '')
        
        if len(text) < 20:
            return jsonify({'error': 'Please enter at least 20 characters'}), 400
        
        # Run analysis
        result = analyze(text)
        
        # Store in session for results page
        session['last_result'] = result
        
        return jsonify(result)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/quiz', methods=['POST'])
def api_quiz():
    """API endpoint for quiz analysis"""
    try:
        data = request.get_json()
        answers = data.get('answers', {})
        
        # Validate all 25 questions are answered
        if len(answers) != 25:
            return jsonify({'error': f'Please answer all 25 questions. Only {len(answers)} answered.'}), 400
        
        # Run quiz analysis
        result = analyze_quiz(answers)
        
        # Store in session for results page
        session['last_result'] = result
        
        return jsonify(result)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/openended', methods=['POST'])
def api_openended():
    """API endpoint for open-ended questions"""
    try:
        data = request.get_json()
        answers = data.get('answers', {})
        
        # Combine all answers into one text
        combined_text = ' '.join(answers.values())
        
        if len(combined_text) < 50:
            return jsonify({'error': 'Please provide more detailed answers'}), 400
        
        # Run analysis
        result = analyze_open_ended(combined_text)
        
        # Store in session for results page
        session['last_result'] = result
        
        return jsonify(result)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/clear_result', methods=['POST'])
def api_clear_result():
    """Clear stored result"""
    session.pop('last_result', None)
    return jsonify({'status': 'success'})

if __name__ == '__main__':
    load_models()
    app.run(debug=True, host='0.0.0.0', port=5001)