# src/explain.py
import shap
import numpy as np
import joblib
from src.preprocess import clean_text

tfidf = joblib.load('models/tfidf.pkl')
model = joblib.load('models/model.pkl')

TRAIT_COLORS = {
    'Openness': '#60d0f0',
    'Conscientiousness': '#c8f060',
    'Extraversion': '#f0c060',
    'Agreeableness': '#b060f0',
    'Neuroticism': '#f06060'
}

BIG_FIVE_PROFILES = {
    'Introvert': {'Openness': 74, 'Conscientiousness': 66, 'Extraversion': 18, 'Agreeableness': 57, 'Neuroticism': 58},
    'Extrovert': {'Openness': 62, 'Conscientiousness': 63, 'Extraversion': 88, 'Agreeableness': 72, 'Neuroticism': 30},
    'Ambivert':  {'Openness': 68, 'Conscientiousness': 61, 'Extraversion': 53, 'Agreeableness': 64, 'Neuroticism': 44}
}

DESCRIPTIONS = {
    'Introvert': "You recharge in solitude. You prefer meaningful one-on-one conversations, enjoy deep thinking, and feel drained by large social gatherings. Your inner world is rich and you value depth over breadth in relationships.",
    'Extrovert': "You gain energy from social interaction. You thrive in groups, enjoy being expressive, and feel most alive when engaging with the world around you. You think out loud and love meeting new people.",
    'Ambivert':  "You balance both worlds naturally. You can be social when needed and reflective when necessary, adapting to your environment with ease. You have the best of both personality types."
}

def build_why_explanation(label: str, big_five: dict) -> dict:
    """
    Returns a structured 'why' explanation:
    - which traits drove the classification
    - what each dominant trait means for this person
    - a human-readable reasoning paragraph
    """
    ext = big_five.get('Extraversion', 50)
    neu = big_five.get('Neuroticism', 50)
    opn = big_five.get('Openness', 50)
    con = big_five.get('Conscientiousness', 50)
    agr = big_five.get('Agreeableness', 50)

    trait_insights = []

    # Openness
    if opn >= 70:
        trait_insights.append({'trait': 'Openness', 'level': 'High', 'icon': '🔭',
            'insight': 'You are intellectually curious and love exploring new ideas, art, and experiences. You embrace change and enjoy thinking about abstract concepts.'})
    elif opn <= 40:
        trait_insights.append({'trait': 'Openness', 'level': 'Low', 'icon': '🔭',
            'insight': 'You prefer familiarity and routine over novelty. You are practical, down-to-earth, and prefer traditional approaches to problems.'})

    # Conscientiousness
    if con >= 70:
        trait_insights.append({'trait': 'Conscientiousness', 'level': 'High', 'icon': '📋',
            'insight': 'You are highly organized, disciplined, and goal-oriented. You plan ahead, follow through on commitments, and take responsibilities seriously.'})
    elif con <= 40:
        trait_insights.append({'trait': 'Conscientiousness', 'level': 'Low', 'icon': '📋',
            'insight': 'You tend to be flexible and spontaneous rather than strictly organized. You adapt as situations evolve and prefer going with the flow.'})

    # Extraversion
    if ext >= 70:
        trait_insights.append({'trait': 'Extraversion', 'level': 'High', 'icon': '⚡',
            'insight': 'Your high extraversion score is the primary driver of your Extrovert classification. You draw energy from social environments, thrive around others, and enjoy being the center of attention.'})
    elif ext <= 30:
        trait_insights.append({'trait': 'Extraversion', 'level': 'Low', 'icon': '⚡',
            'insight': 'Your low extraversion score is the primary driver of your Introvert classification. You prefer solitary or small-group settings, recharge by being alone, and value deep conversations over small talk.'})
    else:
        trait_insights.append({'trait': 'Extraversion', 'level': 'Moderate', 'icon': '⚡',
            'insight': 'Your moderate extraversion places you squarely in Ambivert territory — you are comfortable in social settings but equally at ease alone. You adapt your energy to the situation.'})

    # Agreeableness
    if agr >= 70:
        trait_insights.append({'trait': 'Agreeableness', 'level': 'High', 'icon': '🤝',
            'insight': 'You are warm, cooperative, and empathetic. You value harmony, trust others easily, and tend to put others\' needs alongside your own.'})
    elif agr <= 40:
        trait_insights.append({'trait': 'Agreeableness', 'level': 'Low', 'icon': '🤝',
            'insight': 'You tend to be direct, competitive, and skeptical. You prioritize logic and results over social harmony, and aren\'t afraid to challenge others.'})

    # Neuroticism
    if neu >= 60:
        trait_insights.append({'trait': 'Neuroticism', 'level': 'High', 'icon': '🌊',
            'insight': 'You experience emotions intensely and may be prone to stress or anxiety. This emotional depth allows you to be empathetic and self-aware.'})
    elif neu <= 35:
        trait_insights.append({'trait': 'Neuroticism', 'level': 'Low', 'icon': '🌊',
            'insight': 'You are emotionally stable and resilient. You handle pressure well, recover quickly from setbacks, and maintain composure under stress.'})

    # Primary driver sentence
    if label == 'Introvert':
        primary_reason = (
            f"You are classified as an Introvert primarily because your Extraversion score is very low ({ext}%), "
            f"meaning you consistently prefer solitude, quiet environments, and deep focus over social stimulation. "
            f"Your {opn}% Openness and {neu}% Neuroticism scores show how you process the world thoughtfully and emotionally."
        )
    elif label == 'Extrovert':
        primary_reason = (
            f"You are classified as an Extrovert primarily because your Extraversion score is very high ({ext}%), "
            f"indicating you actively seek out social environments and draw energy from being around people. "
            f"Your {con}% Conscientiousness and {agr}% Agreeableness show how you engage with goals and relationships."
        )
    else:
        primary_reason = (
            f"You are classified as an Ambivert because your Extraversion score sits in the middle range ({ext}%), "
            f"meaning you are comfortable in both social and solitary environments depending on context. "
            f"You have the flexibility to adapt your social energy based on the situation and your mood."
        )

    return {
        'primary_reason': primary_reason,
        'trait_insights': trait_insights
    }


def predict_personality_with_confidence(text):
    """
    Predict personality with confidence score and return probabilities for all classes
    """
    cleaned = clean_text(text)
    vec = tfidf.transform([cleaned])
    
    # Get predictions for all classes (if model supports multiclass)
    try:
        # Try multiclass prediction first
        proba = model.predict_proba(vec)[0]
        label_idx = np.argmax(proba)
        label = model.classes_[label_idx]
        confidence = round(float(max(proba)) * 100, 1)
        
        # Create probability dictionary for all classes
        proba_dict = {cls: round(float(prob) * 100, 1) for cls, prob in zip(model.classes_, proba)}
        
    except:
        # Fallback to binary prediction with ambivert logic
        label = model.predict(vec)[0]
        proba = model.predict_proba(vec)[0]
        confidence = round(float(max(proba)) * 100, 1)
        
        # If confidence is low, consider as ambivert
        if confidence < 65:
            label = 'Ambivert'
            # Adjust probabilities
            proba_dict = {
                'Introvert': round(proba[0] * 70, 1),
                'Extrovert': round(proba[1] * 70, 1),
                'Ambivert': 30.0
            }
        else:
            proba_dict = {
                'Introvert': round(proba[0] * 100, 1),
                'Extrovert': round(proba[1] * 100, 1),
                'Ambivert': 0.0
            }
    
    return label, confidence, cleaned, vec, proba_dict


def predict_personality(text):
    """Legacy function for backward compatibility"""
    label, confidence, cleaned, vec, _ = predict_personality_with_confidence(text)
    return label, confidence, cleaned, vec


def get_shap_words(vec, label, top_n=15):
    explainer = shap.LinearExplainer(model, shap.maskers.Independent(vec))
    shap_values = explainer(vec)
    feature_names = tfidf.get_feature_names_out()

    sv_raw = shap_values.values

    if sv_raw.ndim == 3:
        # Multiclass: pick the slice for the predicted class
        try:
            class_index = list(model.classes_).index(label)
            sv = sv_raw[0, :, class_index]
        except:
            sv = sv_raw[0, :, 0]  # Fallback to first class
    else:
        # Binary
        try:
            class_index = list(model.classes_).index(label)
            sv = sv_raw[0, :] if class_index == 1 else -sv_raw[0, :]
        except:
            sv = sv_raw[0, :]

    pairs = list(zip(feature_names, sv))
    pairs_sorted = sorted(pairs, key=lambda x: x[1], reverse=True)
    top_positive = [(w, float(v)) for w, v in pairs_sorted[:top_n] if v > 0]
    top_negative = [(w, float(v)) for w, v in pairs_sorted[-top_n:] if v < 0]
    return top_positive, top_negative

def annotate_text(original_text, top_positive, top_negative):
    pos_words = {w: v for w, v in top_positive}
    neg_words = {w: v for w, v in top_negative}
    max_pos = max(pos_words.values(), default=1)
    max_neg = abs(min(neg_words.values(), default=-1))
    annotated = []
    for word in original_text.split():
        w = word.lower()
        if w in pos_words:
            s = pos_words[w] / max_pos
            lvl = 'high' if s > 0.6 else 'medium' if s > 0.3 else 'low'
            annotated.append({'word': word, 'type': f'pos_{lvl}', 'value': round(pos_words[w], 4)})
        elif w in neg_words:
            s = abs(neg_words[w]) / max_neg
            lvl = 'high' if s > 0.6 else 'medium' if s > 0.3 else 'low'
            annotated.append({'word': word, 'type': f'neg_{lvl}', 'value': round(neg_words[w], 4)})
        else:
            annotated.append({'word': word, 'type': 'neutral', 'value': 0.0})
    return annotated


def _build_response(label, confidence, big_five, top_pos=None, top_neg=None, annotated=None, proba_dict=None):
    why = build_why_explanation(label, big_five)

    return {
        'personality': label,
        'confidence': confidence,
        'description': DESCRIPTIONS.get(label, ''),
        'big_five': big_five,
        'why': why,
        'top_positive_words': top_pos or [],
        'top_negative_words': top_neg or [],
        'annotated_words': annotated or [],
        'has_shap': top_pos is not None,
        'probabilities': proba_dict or {}
    }


def analyze(text):
    """Main analysis function for text input"""
    label, confidence, cleaned, vec, proba_dict = predict_personality_with_confidence(text)
    top_pos, top_neg = get_shap_words(vec, label)
    annotated = annotate_text(cleaned, top_pos, top_neg)
    big_five = BIG_FIVE_PROFILES.get(label, BIG_FIVE_PROFILES['Ambivert'])

    result = _build_response(label, confidence, big_five, top_pos, top_neg, annotated, proba_dict)
    return result


def analyze_quiz(answers: dict) -> dict:
    """Analyze quiz responses with Ambivert support"""
    trait_map = {
        'q1': 'Extraversion', 'q2': 'Extraversion', 'q3': 'Extraversion', 'q4': 'Extraversion',
        'q5': 'Openness', 'q6': 'Openness', 'q7': 'Openness', 'q8': 'Openness',
        'q9': 'Conscientiousness', 'q10': 'Conscientiousness',
        'q11': 'Conscientiousness', 'q12': 'Conscientiousness',
        'q13': 'Agreeableness', 'q14': 'Agreeableness',
        'q15': 'Agreeableness', 'q16': 'Agreeableness',
        'q17': 'Neuroticism', 'q18': 'Neuroticism',
        'q19': 'Neuroticism', 'q20': 'Neuroticism',
        'q21': 'Extraversion', 'q22': 'Extraversion',
        'q23': 'Openness', 'q24': 'Conscientiousness',
        'q25': 'Agreeableness'
    }
    reverse = {'q2', 'q4', 'q6', 'q10', 'q14', 'q18'}

    trait_scores = {t: [] for t in ['Extraversion', 'Openness', 'Conscientiousness', 'Agreeableness', 'Neuroticism']}
    for q, val in answers.items():
        trait = trait_map.get(q)
        if not trait:
            continue
        score = (6 - int(val)) if q in reverse else int(val)
        trait_scores[trait].append(score)

    big_five = {}
    for trait, scores in trait_scores.items():
        avg = sum(scores) / len(scores) if scores else 3
        big_five[trait] = round((avg / 5) * 100)

    ext = big_five['Extraversion']
    
    # Three-class classification with proper thresholds
    if ext >= 70:
        label = 'Extrovert'
        confidence = min(round((ext - 50) * 1.5, 1), 95.0)
        # Probability distribution
        proba_dict = {
            'Introvert': max(0, 15 - (ext - 70)),
            'Extrovert': confidence,
            'Ambivert': max(0, 100 - confidence - 5)
        }
    elif ext <= 30:
        label = 'Introvert'
        confidence = min(round((50 - ext) * 1.5, 1), 95.0)
        proba_dict = {
            'Introvert': confidence,
            'Extrovert': max(0, 15 - (30 - ext)),
            'Ambivert': max(0, 100 - confidence - 5)
        }
    else:
        label = 'Ambivert'
        # For ambivert, confidence peaks at 50% extraversion
        distance_from_extreme = min(abs(ext - 50), 20)
        confidence = min(round((20 - distance_from_extreme) * 5, 1), 95.0)
        proba_dict = {
            'Introvert': max(0, 30 - ext) if ext < 50 else 0,
            'Extrovert': max(0, ext - 70) if ext > 50 else 0,
            'Ambivert': confidence
        }
    
    # Normalize probabilities to sum to 100
    total = sum(proba_dict.values())
    if total > 0:
        proba_dict = {k: round((v/total)*100, 1) for k, v in proba_dict.items()}
    
    result = _build_response(label, confidence, big_five, proba_dict=proba_dict)
    return result

# Add this function to src/explain.py (or modify existing)

def predict_with_ambivert_threshold(text):
    """
    Predict with Ambivert based on confidence threshold
    """
    cleaned = clean_text(text)
    vec = tfidf.transform([cleaned])
    
    # Get binary prediction
    label = model.predict(vec)[0]
    proba = model.predict_proba(vec)[0]
    confidence = round(float(max(proba)) * 100, 1)
    
    # If confidence is below threshold, classify as Ambivert
    # This is a simple way to add Ambivert without retraining
    if confidence < 70:
        label = 'Ambivert'
        # Adjust probabilities for three classes
        proba_dict = {
            'Introvert': round(proba[0] * 70, 1) if model.classes_[0] == 'Introvert' else round(proba[1] * 70, 1),
            'Extrovert': round(proba[1] * 70, 1) if model.classes_[1] == 'Extrovert' else round(proba[0] * 70, 1),
            'Ambivert': 30.0
        }
    else:
        proba_dict = {
            model.classes_[0]: round(proba[0] * 100, 1),
            model.classes_[1]: round(proba[1] * 100, 1),
            'Ambivert': 0.0
        }
    
    return label, confidence, cleaned, vec, proba_dict

def analyze_open_ended(combined_text: str) -> dict:
    """Analyze open-ended responses"""
    return analyze(combined_text)