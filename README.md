<div align="center">

<img src="docs/hero.jpg" alt="Clawback: analyze your complaint and generate a formal complaint letter" width="760">

# Clawback

### Describe your complaint. Get a data-driven analysis and a letter built to win.

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-3.0-000000?style=flat-square&logo=flask&logoColor=white)
![Data](https://img.shields.io/badge/Data-CFPB%20Complaints-1f6feb?style=flat-square)

</div>

---

## ⚡ What it does

You describe what went wrong (a double charge, a cancelled service that's still billing you). Clawback then:

1. 🏷️ **Classifies** your complaint into an official CFPB category
2. 🎯 **Predicts** how likely you are to get money back, plus the odds of a non-monetary fix or no relief
3. 🏢 **Looks up** how that company has historically resolved complaints
4. 🔍 **Spots** which "winning phrases" you already used, and which ones you're missing
5. ✍️ **Drafts** a complaint letter shaped by the patterns that worked for others

## 📊 By the numbers

| | |
|---|---|
| **78.8%** | category-classification accuracy |
| **100K** | real complaints sampled for training (from ~2.9M CFPB narratives) |
| **3** | outcomes predicted: money back · non-monetary fix · no relief |
| **100** | top "winning phrases" mined with lift statistics |

## 🚀 Run it in 60 seconds

The trained models are already in `models/`, so there's nothing to train first.

```bash
git clone https://github.com/Muhammad-Faizan-DS/clawback.git
cd clawback
pip install -r requirements.txt     # Python 3.11 recommended
python app.py
```

Open **http://localhost:5000** and try a complaint.

## 🧠 How it works

| Stage | Method |
|---|---|
| **Category model** | TF-IDF (5,000 features, 1–2 grams) → Logistic Regression, multi-class |
| **Outcome model** | TF-IDF (3,000 features, 1–2 grams) + 4 engineered features (length, word count, has a $ amount, has legal terms) → Logistic Regression with balanced class weights |
| **Pattern mining** | Compares phrases in complaints that won money against those that didn't, ranked by **lift** (winner rate ÷ loser rate) |
| **Letter generation** | Template-based with suggestions for missing winning phrases |

**Data:** [CFPB Consumer Complaint Database](https://www.consumerfinance.gov/data-research/consumer-complaints/) (public domain).

### Model evaluation (baseline vs trained)

| Task | Baseline (majority class) | Trained model | Lift |
|---|---|---|---|
| Category classification | 57.8% accuracy, 0.21 F1 | **78.8% accuracy**, 0.78 F1 | +21 pp accuracy, +0.57 F1 |
| Outcome prediction | 61.0% accuracy, 0.23 F1 | 53.4% accuracy, **0.54 F1** | +0.31 F1 |

The outcome model intentionally trades majority-class accuracy for minority-class recall: it finds 84% of monetary-relief cases (vs 0% for the baseline), which is the metric that matters for the user. Full results in [`docs/model_evaluation.json`](docs/model_evaluation.json).

## 📁 Project map

```
clawback/
├── app.py                 # Flask backend + ML inference (POST /api/analyze)
├── models/                # trained models, encoders, company stats, winning patterns
├── notebooks/             # training notebook (also: Clawback_ML_Training_updated.ipynb)
├── templates/  static/    # landing page + analyzer UI
└── Procfile               # gunicorn entrypoint for deployment
```

## ⚠️ Good to know

- Predictions come from **historical company responses** in CFPB data. They're a data-driven estimate, not a guarantee and not legal advice.
- The letter generator is **rule/template-based**, not an LLM.
- If the models fail to load, the app runs in **demo mode**: category shows "General complaint" and score cards are hidden.

---

<div align="center">

Built by [**Muhammad Faizan**](https://github.com/Muhammad-Faizan-DS) · Data × Creative

</div>
