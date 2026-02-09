# 🥊 MMA Fight Predictor

AI-powered UFC fight predictor using machine learning to analyze fighter stats and predict outcomes.

![Project Status](https://img.shields.io/badge/status-active-success.svg)
![ML Model](https://img.shields.io/badge/model-Random%20Forest-blue.svg)
![Accuracy](https://img.shields.io/badge/accuracy-58.3%25-yellow.svg)

## What It Does

Predicts UFC fight outcomes based on fighter statistics like win/loss records, physical attributes (height, reach), and fighting style metrics (striking accuracy, takedown accuracy, submissions). 

The app uses a Random Forest classifier trained on historical fight data to give win probabilities for each fighter, plus an analysis of key factors that might influence the fight.

## Why I Built This

I train MMA and work in tech, so this was a fun way to combine both worlds. I wanted to see if I could build something that actually works end-to-end—from collecting data to training a model to deploying a working web app. Plus, I've always been curious about what stats actually matter when predicting fights.

## Tech Stack

**Backend:**
- Python (scikit-learn, pandas, Flask)
- Random Forest ML model
- REST API

**Frontend:**
- React
- Tailwind CSS

**Data:**
- 40 UFC fighters with real stats
- 300+ synthetic fight records for training

## How to Run It

### Installation

```bash
# Clone the repo
git clone https://github.com/BLCKFIRE26/mma-fight-predictor.git
cd mma-fight-predictor

# Install dependencies
pip install -r requirements.txt
```

### Start the API

```bash
python api.py
```

The API runs on `http://localhost:5000`

### Open the Frontend

Just open `index.html` in your browser, or run a simple HTTP server:

```bash
python -m http.server 8000
```

Then go to `http://localhost:8000`

### Test It

```bash
python test_api.py
```

## Project Structure

```
mma-fight-predictor/
├── scraper.py              # Generates fighter data
├── train_model.py          # Trains the ML model
├── api.py                  # Flask REST API
├── index.html              # React frontend
├── test_api.py             # API tests
├── fighters_data.csv       # Fighter stats
├── fights_data.csv         # Historical fights
├── fight_predictor_model.pkl    # Trained model
└── scaler.pkl              # Feature scaler
```

## API Endpoints

### `GET /api/fighters`
Returns list of all fighters

### `GET /api/health`
Health check

### `POST /api/predict`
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
    "confidence": 0.67
  },
  "key_factors": [...]
}
```

## Model Details

**Algorithm:** Random Forest Classifier

**Features:** 14 comparative features between fighters
- Win rate differential
- Physical advantages (height, reach)
- Fighting style differences (striking, grappling, submissions)

**Performance:**
- Accuracy: 58.3%
- Trained on 300 fights
- Uses 40 real UFC fighter profiles

**Top Predictive Features:**
1. Win rate differential (9.6%)
2. Takedown accuracy differential (9.4%)
3. Wins differential (8.8%)

## Challenges & Solutions

**Data:** UFC doesn't have an easy API, so I built a dataset with real fighter stats and generated synthetic fight data based on those stats to train the model.

**Features:** Took some trial and error to figure out which stats actually matter. Turns out comparative features (the *difference* between fighters) work way better than absolute values.

**Accuracy:** 58% might not sound amazing, but MMA is unpredictable by nature. Lots of variables the model can't account for (injuries, game plans, mental state, etc.). For a first pass, it's decent.

## What's Next

Some ideas I might add:
- Scrape live UFC data instead of using static fighter stats
- Add more fighters
- Try different ML models (XGBoost, Neural Networks)
- Add fight style matchup analysis (striker vs grappler)
- Track how well predictions match real fight results
- Deploy it somewhere (Heroku or Vercel)

## About

**Justin Boyde**

Software engineer getting back into tech after training MMA. I've worked at Roll20, CoinCloud, and a few other startups building full-stack apps. This project was a way to stay sharp while combining two things I care about.

- Email: justin.m.boyde@gmail.com
- GitHub: [@BLCKFIRE26](https://github.com/BLCKFIRE26)
- LinkedIn: [justin-boyde](https://www.linkedin.com/in/justin-boyde-1a0686143/)

## License

MIT - do whatever you want with it

---

Built with Python, React, and way too much time thinking about fight stats 🥊
