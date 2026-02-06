# 🥊 MMA Fight Predictor

An AI-powered web application that predicts UFC fight outcomes using machine learning. Built with Python (scikit-learn), Flask, and React.

![Project Status](https://img.shields.io/badge/status-active-success.svg)
![ML Model](https://img.shields.io/badge/model-Random%20Forest-blue.svg)
![Accuracy](https://img.shields.io/badge/accuracy-58.3%25-yellow.svg)

## 🎯 Project Overview

This application uses machine learning to predict the outcome of UFC fights based on fighter statistics including:
- Fight records (wins/losses)
- Physical attributes (height, reach)
- Fighting style metrics (striking accuracy, takedown accuracy, submission rate)
- Historical performance data

### Why This Project?

As a software engineer returning to tech after pursuing professional MMA, I wanted to combine my two worlds into a practical machine learning application. This project demonstrates:

- **End-to-end ML pipeline**: Data collection → Model training → Deployment
- **Full-stack development**: Python backend + React frontend
- **Real-world application**: Solves an actual prediction problem
- **Domain expertise**: Understanding of MMA statistics and what matters in fights

## 🚀 Features

- **40 UFC Fighters**: Real fighter statistics from top contenders
- **ML-Powered Predictions**: Random Forest classifier with 58.3% accuracy
- **Interactive UI**: Clean, modern React interface
- **Detailed Analysis**: Win probabilities and key factors affecting the outcome
- **REST API**: Flask backend for scalable predictions

## 📊 Technical Stack

### Backend
- **Python 3.12**
- **scikit-learn**: Machine learning model (Random Forest Classifier)
- **pandas/numpy**: Data manipulation
- **Flask**: REST API
- **joblib**: Model serialization

### Frontend
- **React 18**: UI framework
- **Tailwind CSS**: Styling
- **Fetch API**: Backend communication

### Machine Learning
- **Model**: Random Forest Classifier
- **Features**: 14 comparative features (win rate differential, reach advantage, etc.)
- **Training Data**: 300 synthetic fight records
- **Accuracy**: 58.3% on test set

## 🏗️ Project Structure

```
mma-fight-predictor/
├── scraper.py              # Data collection and dataset generation
├── train_model.py          # ML model training and evaluation
├── api.py                  # Flask REST API
├── index.html              # React frontend application
├── requirements.txt        # Python dependencies
├── fighters_data.csv       # Fighter statistics dataset
├── fights_data.csv         # Historical fight data for training
├── fight_predictor_model.pkl    # Trained ML model
├── scaler.pkl              # Feature scaler
└── model_metadata.json     # Model metadata and performance metrics
```

## 🔧 Installation & Setup

### Prerequisites
- Python 3.8+
- pip

### 1. Clone the Repository
```bash
git clone https://github.com/BLCKFIRE26/mma-fight-predictor.git
cd mma-fight-predictor
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Generate Data and Train Model
```bash
# Generate fighter and fight datasets
python scraper.py

# Train the ML model
python train_model.py
```

### 4. Start the API Server
```bash
python api.py
```
The API will run on `http://localhost:5000`

### 5. Open the Frontend
```bash
# Simply open index.html in your browser, or use a simple HTTP server:
python -m http.server 8000
```
Navigate to `http://localhost:8000`

## 📖 API Documentation

### GET `/api/health`
Health check endpoint

**Response:**
```json
{
  "status": "healthy",
  "model": "Random Forest",
  "accuracy": 0.583,
  "fighters_count": 40
}
```

### GET `/api/fighters`
Get list of all available fighters

**Response:**
```json
{
  "fighters": [
    {
      "name": "Jon Jones",
      "wins": 27,
      "losses": 1,
      "height_cm": 193,
      "reach_cm": 215,
      ...
    }
  ],
  "count": 40
}
```

### POST `/api/predict`
Predict fight outcome

**Request:**
```json
{
  "fighter1": "Jon Jones",
  "fighter2": "Israel Adesanya"
}
```

**Response:**
```json
{
  "fighter1": {
    "name": "Jon Jones",
    "win_probability": 0.67,
    "stats": { ... }
  },
  "fighter2": {
    "name": "Israel Adesanya",
    "win_probability": 0.33,
    "stats": { ... }
  },
  "prediction": {
    "winner": "Jon Jones",
    "confidence": 0.67,
    "analysis": "Jon Jones is favored with 67.0% probability"
  },
  "key_factors": [
    "Fighter 1 has superior win rate",
    "Fighter 1 has significant reach advantage"
  ]
}
```

## 🧠 Model Details

### Features Used
The model uses 14 features comparing the two fighters:

**Comparative Features:**
- Win rate differential
- Total wins differential
- Total losses differential
- Height differential (cm)
- Reach differential (cm)
- Striking accuracy differential
- Takedown accuracy differential
- Submission average differential

**Absolute Features:**
- Fighter 1 total wins
- Fighter 1 win rate
- Fighter 1 striking accuracy
- Fighter 2 total wins
- Fighter 2 win rate
- Fighter 2 striking accuracy

### Model Performance
- **Accuracy**: 58.3%
- **Precision**: 0.63 (Fighter 1 wins), 0.52 (Fighter 2 wins)
- **Recall**: 0.65 (Fighter 1 wins), 0.50 (Fighter 2 wins)

### Feature Importance (Top 5)
1. Win rate differential (9.6%)
2. Takedown accuracy differential (9.4%)
3. Total wins differential (8.8%)
4. Height differential (8.2%)
5. Reach differential (8.0%)

## 🎓 What I Learned

### Technical Skills
- Building end-to-end ML pipelines
- Feature engineering for comparative analysis
- Model evaluation and interpretation
- REST API design and implementation
- Modern React development

### Domain Knowledge
- Which fighter statistics actually matter in predictions
- The importance of comparative features vs. absolute values
- Balancing model complexity with interpretability

### Challenges Overcome
- **Data Scarcity**: Created synthetic fight data based on real fighter stats
- **Feature Selection**: Identified which metrics are most predictive
- **Model Tuning**: Balanced accuracy with interpretability

## 🚀 Future Enhancements

- [ ] Scrape live UFC Stats data for real-time updates
- [ ] Add fighter photos and fight history
- [ ] Implement more advanced models (Neural Networks, XGBoost)
- [ ] Add fight style matchup analysis (striker vs. grappler)
- [ ] Track prediction accuracy against actual UFC results
- [ ] Deploy to cloud (Heroku/AWS/Vercel)
- [ ] Add user authentication and favorite fighters
- [ ] Create mobile app version

## 📝 Lessons for Future Projects

1. **Start Simple**: MVP first, then iterate
2. **Domain Knowledge Matters**: Understanding MMA made feature selection much easier
3. **Synthetic Data Works**: When real data is limited, synthetic data can validate your approach
4. **Full-Stack is Fun**: Combining ML + Backend + Frontend creates a complete product

## 👨‍💻 About Me

**Justin Boyde**  
Software Engineer | Former MMA Fighter | AI Enthusiast

After 5 years in software engineering and 2 years pursuing professional MMA, I'm returning to tech with a renewed passion for AI/ML. This project combines my technical skills with my fighting experience.

- **Email**: justin.m.boyde@gmail.com
- **GitHub**: [@BLCKFIRE26](https://github.com/BLCKFIRE26)
- **LinkedIn**: [justin-boyde](https://www.linkedin.com/in/justin-boyde-1a0686143/)

## 📄 License

MIT License - feel free to use this project for learning or building upon it.

## 🙏 Acknowledgments

- UFC Stats for fighter data inspiration
- scikit-learn team for amazing ML tools
- The MMA community for years of excitement

---

**Built with ❤️ and 🥊 by Justin Boyde**

*"Just like in the octagon, data preparation is 80% of the work."*
