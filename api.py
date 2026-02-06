"""
Simple Flask API for MMA Fight Predictions
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import joblib
import json

app = Flask(__name__)
CORS(app)  # Enable CORS for React frontend

# Load model and data on startup
print("Loading model...")
model = joblib.load('fight_predictor_model.pkl')
scaler = joblib.load('scaler.pkl')
fighters_df = pd.read_csv('fighters_data.csv')

with open('model_metadata.json', 'r') as f:
    metadata = json.load(f)

print(f"✓ Model loaded ({metadata['model_name']})")
print(f"✓ {len(fighters_df)} fighters available")

@app.route('/api/fighters', methods=['GET'])
def get_fighters():
    """Return list of all fighters"""
    fighters = fighters_df.to_dict('records')
    return jsonify({
        'fighters': fighters,
        'count': len(fighters)
    })

@app.route('/api/predict', methods=['POST'])
def predict_fight():
    """
    Predict fight outcome between two fighters
    Expected JSON: {"fighter1": "Jon Jones", "fighter2": "Israel Adesanya"}
    """
    data = request.json
    fighter1_name = data.get('fighter1')
    fighter2_name = data.get('fighter2')
    
    if not fighter1_name or not fighter2_name:
        return jsonify({'error': 'Both fighter1 and fighter2 are required'}), 400
    
    # Get fighter stats
    fighter1 = fighters_df[fighters_df['name'] == fighter1_name]
    fighter2 = fighters_df[fighters_df['name'] == fighter2_name]
    
    if fighter1.empty:
        return jsonify({'error': f'Fighter not found: {fighter1_name}'}), 404
    if fighter2.empty:
        return jsonify({'error': f'Fighter not found: {fighter2_name}'}), 404
    
    fighter1 = fighter1.iloc[0]
    fighter2 = fighter2.iloc[0]
    
    # Prepare features (same as training)
    features = {
        'wins_diff': fighter1['wins'] - fighter2['wins'],
        'losses_diff': fighter1['losses'] - fighter2['losses'],
        'win_rate_diff': fighter1['win_rate'] - fighter2['win_rate'],
        'height_diff': fighter1['height_cm'] - fighter2['height_cm'],
        'reach_diff': fighter1['reach_cm'] - fighter2['reach_cm'],
        'striking_acc_diff': fighter1['striking_accuracy'] - fighter2['striking_accuracy'],
        'takedown_acc_diff': fighter1['takedown_accuracy'] - fighter2['takedown_accuracy'],
        'sub_avg_diff': fighter1['submissions_avg'] - fighter2['submissions_avg'],
        'fighter1_wins': fighter1['wins'],
        'fighter1_win_rate': fighter1['win_rate'],
        'fighter1_striking_acc': fighter1['striking_accuracy'],
        'fighter2_wins': fighter2['wins'],
        'fighter2_win_rate': fighter2['win_rate'],
        'fighter2_striking_acc': fighter2['striking_accuracy'],
    }
    
    # Create DataFrame with correct column order
    X = pd.DataFrame([features], columns=metadata['features'])
    
    # Scale features
    X_scaled = scaler.transform(X)
    
    # Predict
    prediction = model.predict(X_scaled)[0]
    probabilities = model.predict_proba(X_scaled)[0]
    
    # Winner is fighter1 if prediction == 1, fighter2 if prediction == 0
    winner = fighter1_name if prediction == 1 else fighter2_name
    fighter1_prob = float(probabilities[1])  # Probability fighter1 wins
    fighter2_prob = float(probabilities[0])  # Probability fighter2 wins
    
    result = {
        'fighter1': {
            'name': fighter1_name,
            'win_probability': fighter1_prob,
            'stats': {
                'record': f"{int(fighter1['wins'])}-{int(fighter1['losses'])}",
                'win_rate': f"{fighter1['win_rate']:.1%}",
                'height': f"{int(fighter1['height_cm'])} cm",
                'reach': f"{int(fighter1['reach_cm'])} cm",
                'striking_accuracy': f"{fighter1['striking_accuracy']:.1%}",
                'takedown_accuracy': f"{fighter1['takedown_accuracy']:.1%}",
            }
        },
        'fighter2': {
            'name': fighter2_name,
            'win_probability': fighter2_prob,
            'stats': {
                'record': f"{int(fighter2['wins'])}-{int(fighter2['losses'])}",
                'win_rate': f"{fighter2['win_rate']:.1%}",
                'height': f"{int(fighter2['height_cm'])} cm",
                'reach': f"{int(fighter2['reach_cm'])} cm",
                'striking_accuracy': f"{fighter2['striking_accuracy']:.1%}",
                'takedown_accuracy': f"{fighter2['takedown_accuracy']:.1%}",
            }
        },
        'prediction': {
            'winner': winner,
            'confidence': max(fighter1_prob, fighter2_prob),
            'analysis': f"{winner} is favored with {max(fighter1_prob, fighter2_prob):.1%} probability"
        },
        'key_factors': analyze_key_factors(features)
    }
    
    return jsonify(result)

def analyze_key_factors(features):
    """Analyze which factors favor which fighter"""
    factors = []
    
    if features['win_rate_diff'] > 0.1:
        factors.append("Fighter 1 has superior win rate")
    elif features['win_rate_diff'] < -0.1:
        factors.append("Fighter 2 has superior win rate")
    
    if features['reach_diff'] > 5:
        factors.append("Fighter 1 has significant reach advantage")
    elif features['reach_diff'] < -5:
        factors.append("Fighter 2 has significant reach advantage")
    
    if features['striking_acc_diff'] > 0.05:
        factors.append("Fighter 1 more accurate striker")
    elif features['striking_acc_diff'] < -0.05:
        factors.append("Fighter 2 more accurate striker")
    
    if features['takedown_acc_diff'] > 0.1:
        factors.append("Fighter 1 superior grappler")
    elif features['takedown_acc_diff'] < -0.1:
        factors.append("Fighter 2 superior grappler")
    
    return factors if factors else ["Closely matched fighters"]

@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model': metadata['model_name'],
        'accuracy': metadata['accuracy'],
        'fighters_count': len(fighters_df)
    })

if __name__ == '__main__':
    print("\n🚀 Starting MMA Fight Predictor API...")
    print("📍 Running on http://localhost:5000")
    print("📖 API Endpoints:")
    print("   GET  /api/health    - Health check")
    print("   GET  /api/fighters  - List all fighters")
    print("   POST /api/predict   - Predict fight outcome")
    print("\n")
    app.run(debug=True, host='0.0.0.0', port=5000)
