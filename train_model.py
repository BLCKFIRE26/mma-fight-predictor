"""
MMA Fight Prediction Model
Trains a Random Forest classifier to predict fight outcomes
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
import json

def prepare_features(fights_df):
    """
    Prepare features for model training
    Creates comparative features between fighters
    """
    
    # Comparative features (Fighter 1 vs Fighter 2)
    features_df = pd.DataFrame()
    
    # Win/Loss records
    features_df['wins_diff'] = fights_df['fighter1_wins'] - fights_df['fighter2_wins']
    features_df['losses_diff'] = fights_df['fighter1_losses'] - fights_df['fighter2_losses']
    features_df['win_rate_diff'] = fights_df['fighter1_win_rate'] - fights_df['fighter2_win_rate']
    
    # Physical attributes
    features_df['height_diff'] = fights_df['fighter1_height'] - fights_df['fighter2_height']
    features_df['reach_diff'] = fights_df['fighter1_reach'] - fights_df['fighter2_reach']
    
    # Fighting style/skill stats
    features_df['striking_acc_diff'] = fights_df['fighter1_striking_acc'] - fights_df['fighter2_striking_acc']
    features_df['takedown_acc_diff'] = fights_df['fighter1_takedown_acc'] - fights_df['fighter2_takedown_acc']
    features_df['sub_avg_diff'] = fights_df['fighter1_sub_avg'] - fights_df['fighter2_sub_avg']
    
    # Absolute values (sometimes size matters regardless of opponent)
    features_df['fighter1_wins'] = fights_df['fighter1_wins']
    features_df['fighter1_win_rate'] = fights_df['fighter1_win_rate']
    features_df['fighter1_striking_acc'] = fights_df['fighter1_striking_acc']
    
    features_df['fighter2_wins'] = fights_df['fighter2_wins']
    features_df['fighter2_win_rate'] = fights_df['fighter2_win_rate']
    features_df['fighter2_striking_acc'] = fights_df['fighter2_striking_acc']
    
    # Target: Convert winner (1 or 2) to binary (1 if fighter1 wins, 0 if fighter2 wins)
    target = (fights_df['winner'] == 1).astype(int)
    
    return features_df, target

def train_model(X_train, y_train, X_test, y_test):
    """
    Train and evaluate multiple models, return the best one
    """
    
    models = {
        'Random Forest': RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            random_state=42,
            n_jobs=-1
        ),
        'Gradient Boosting': GradientBoostingClassifier(
            n_estimators=100,
            max_depth=5,
            random_state=42
        )
    }
    
    best_model = None
    best_accuracy = 0
    best_name = ""
    
    print("\n🏋️  Training Models...\n")
    
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        
        print(f"{name}:")
        print(f"  Accuracy: {accuracy:.3f}")
        
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_model = model
            best_name = name
    
    print(f"\n🏆 Best Model: {best_name} (Accuracy: {best_accuracy:.3f})")
    
    return best_model, best_name

def evaluate_model(model, X_test, y_test):
    """
    Detailed model evaluation
    """
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)
    
    print("\n📊 Detailed Evaluation:")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['Fighter 2 Wins', 'Fighter 1 Wins']))
    
    print("\nConfusion Matrix:")
    cm = confusion_matrix(y_test, y_pred)
    print(cm)
    
    # Feature importance
    if hasattr(model, 'feature_importances_'):
        feature_importance = pd.DataFrame({
            'feature': X_test.columns,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print("\n📈 Top 10 Most Important Features:")
        print(feature_importance.head(10).to_string(index=False))
    
    return {
        'accuracy': accuracy_score(y_test, y_pred),
        'predictions': y_pred.tolist(),
        'probabilities': y_pred_proba.tolist()
    }

if __name__ == "__main__":
    print("🥊 MMA Fight Prediction Model Training\n")
    print("=" * 50)
    
    # Load data
    print("\n📂 Loading fight data...")
    fights_df = pd.read_csv('fights_data.csv')
    print(f"   Loaded {len(fights_df)} fights")
    
    # Prepare features
    print("\n🔧 Preparing features...")
    X, y = prepare_features(fights_df)
    print(f"   Created {X.shape[1]} features")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"   Train set: {len(X_train)} fights")
    print(f"   Test set: {len(X_test)} fights")
    
    # Scale features
    print("\n⚖️  Scaling features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Convert back to DataFrame for feature names
    X_train_scaled = pd.DataFrame(X_train_scaled, columns=X.columns)
    X_test_scaled = pd.DataFrame(X_test_scaled, columns=X.columns)
    
    # Train model
    model, model_name = train_model(X_train_scaled, y_train, X_test_scaled, y_test)
    
    # Evaluate
    results = evaluate_model(model, X_test_scaled, y_test)
    
    # Save model and scaler
    print("\n💾 Saving model...")
    joblib.dump(model, 'fight_predictor_model.pkl')
    joblib.dump(scaler, 'scaler.pkl')
    
    # Save metadata
    metadata = {
        'model_name': model_name,
        'accuracy': results['accuracy'],
        'features': X.columns.tolist(),
        'n_features': len(X.columns)
    }
    
    with open('model_metadata.json', 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print("   ✓ fight_predictor_model.pkl")
    print("   ✓ scaler.pkl")
    print("   ✓ model_metadata.json")
    
    print("\n" + "=" * 50)
    print("✅ Model training complete!")
    print(f"   Final Accuracy: {results['accuracy']:.1%}")
