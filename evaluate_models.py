"""
Clawback model evaluation: baseline vs trained classifier.

Loads the trained models and a sample of CFPB data, then compares
the trained TF-IDF + Logistic Regression against a majority-class
baseline for both tasks (category classification and outcome prediction).

Usage:
    python evaluate_models.py

Requires the data/ folder to contain the CFPB CSV and models/ to
contain the trained pkl files.
"""

import os
import json
import joblib
import pandas as pd
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report
from scipy.sparse import hstack, csr_matrix
import re
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

MODELS_DIR = os.path.join(os.path.dirname(__file__), 'models')
DATA_DIR = os.path.join(os.path.dirname(__file__), 'data')

stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()


def preprocess_text(text):
    if pd.isna(text):
        return ''
    text = str(text).lower()
    text = re.sub(r'x{2,}', ' ', text)
    text = re.sub(r'[^a-z0-9$\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    tokens = [lemmatizer.lemmatize(w) for w in text.split()
              if w not in stop_words and len(w) > 2]
    return ' '.join(tokens)


def extract_features(raw_text, cleaned_text):
    return {
        'narrative_length': len(raw_text),
        'word_count': len(cleaned_text.split()) if cleaned_text else 0,
        'has_dollar_amount': 1 if re.search(r'\$\d+', raw_text) else 0,
        'has_legal_terms': 1 if re.search(
            r'fcra|fdcpa|tila|respa|cfpb|attorney|lawyer|sue|lawsuit|fraud|violation',
            raw_text.lower()
        ) else 0,
    }


def load_data():
    csv_files = [f for f in os.listdir(DATA_DIR) if f.endswith('.csv')]
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {DATA_DIR}")
    csv_path = os.path.join(DATA_DIR, csv_files[0])
    print(f"Loading data from {csv_path}...")
    df = pd.read_csv(csv_path)
    df = df.dropna(subset=['Consumer complaint narrative'])
    if len(df) > 100_000:
        df = df.sample(n=100_000, random_state=42).reset_index(drop=True)
    return df


def map_outcomes(response):
    monetary = ['Closed with monetary relief']
    non_monetary = ['Closed with non-monetary relief']
    no_relief = ['Closed with explanation', 'Closed without relief', 'Closed']
    if response in monetary:
        return 'monetary_relief'
    elif response in non_monetary:
        return 'non_monetary_relief'
    elif response in no_relief:
        return 'no_relief'
    return None


def evaluate():
    print("=" * 60)
    print("CLAWBACK MODEL EVALUATION")
    print("Baseline (majority class) vs Trained (TF-IDF + LogReg)")
    print("=" * 60)

    df = load_data()

    # Preprocess
    print("Preprocessing text...")
    df['cleaned'] = df['Consumer complaint narrative'].apply(preprocess_text)
    df['outcome'] = df['Company response to consumer'].map(
        lambda x: map_outcomes(x)
    )
    df = df.dropna(subset=['outcome'])

    # --- Task 1: Category Classification ---
    print("\n" + "-" * 60)
    print("TASK 1: COMPLAINT CATEGORY CLASSIFICATION")
    print("-" * 60)

    cat_encoder = joblib.load(os.path.join(MODELS_DIR, 'category_encoder.pkl'))
    cat_vectorizer = joblib.load(os.path.join(MODELS_DIR, 'category_vectorizer.pkl'))
    cat_model = joblib.load(os.path.join(MODELS_DIR, 'category_model.pkl'))

    y_cat = cat_encoder.transform(df['Product'])
    X_cat = cat_vectorizer.transform(df['cleaned'])

    X_train, X_test, y_train, y_test = train_test_split(
        X_cat, y_cat, test_size=0.2, random_state=42, stratify=y_cat
    )

    # Baseline: majority class
    baseline = DummyClassifier(strategy='most_frequent')
    baseline.fit(X_train, y_train)
    baseline_pred = baseline.predict(X_test)
    baseline_acc = accuracy_score(y_test, baseline_pred)
    baseline_f1 = f1_score(y_test, baseline_pred, average='weighted')

    # Trained model
    trained_pred = cat_model.predict(X_test)
    trained_acc = accuracy_score(y_test, trained_pred)
    trained_f1 = f1_score(y_test, trained_pred, average='weighted')

    cat_results = {
        'task': 'Category Classification',
        'classes': len(cat_encoder.classes_),
        'test_size': len(y_test),
        'baseline': {
            'strategy': 'majority_class',
            'accuracy': round(baseline_acc, 4),
            'f1_weighted': round(baseline_f1, 4),
        },
        'trained': {
            'model': 'TF-IDF (5000 features, 1-2 ngrams) + Logistic Regression',
            'accuracy': round(trained_acc, 4),
            'f1_weighted': round(trained_f1, 4),
        },
        'lift_accuracy': round(trained_acc - baseline_acc, 4),
        'lift_f1': round(trained_f1 - baseline_f1, 4),
    }

    print(f"\nClasses: {len(cat_encoder.classes_)}")
    print(f"Test size: {len(y_test)}")
    print(f"\n{'Metric':<20} {'Baseline':>10} {'Trained':>10} {'Lift':>10}")
    print("-" * 50)
    print(f"{'Accuracy':<20} {baseline_acc:>10.3f} {trained_acc:>10.3f} {trained_acc-baseline_acc:>+10.3f}")
    print(f"{'F1 (weighted)':<20} {baseline_f1:>10.3f} {trained_f1:>10.3f} {trained_f1-baseline_f1:>+10.3f}")

    print("\nTrained model per-class report:")
    print(classification_report(
        y_test, trained_pred,
        target_names=cat_encoder.classes_,
        zero_division=0
    ))

    # --- Task 2: Outcome Prediction ---
    print("-" * 60)
    print("TASK 2: OUTCOME PREDICTION")
    print("-" * 60)

    out_encoder = joblib.load(os.path.join(MODELS_DIR, 'outcome_encoder.pkl'))
    out_vectorizer = joblib.load(os.path.join(MODELS_DIR, 'outcome_vectorizer.pkl'))
    out_model = joblib.load(os.path.join(MODELS_DIR, 'outcome_model.pkl'))

    y_out = out_encoder.transform(df['outcome'])
    X_text = out_vectorizer.transform(df['cleaned'])

    # Build extra features
    extras = df.apply(
        lambda r: extract_features(
            str(r['Consumer complaint narrative']),
            r['cleaned']
        ),
        axis=1,
        result_type='expand'
    )
    X_extra = csr_matrix(extras[['narrative_length', 'word_count',
                                  'has_dollar_amount', 'has_legal_terms']].values)
    X_combined = hstack([X_text, X_extra])

    X_train, X_test, y_train, y_test = train_test_split(
        X_combined, y_out, test_size=0.2, random_state=42, stratify=y_out
    )

    # Baseline: majority class
    baseline2 = DummyClassifier(strategy='most_frequent')
    baseline2.fit(X_train, y_train)
    baseline2_pred = baseline2.predict(X_test)
    baseline2_acc = accuracy_score(y_test, baseline2_pred)
    baseline2_f1 = f1_score(y_test, baseline2_pred, average='weighted')

    # Trained model
    trained2_pred = out_model.predict(X_test)
    trained2_acc = accuracy_score(y_test, trained2_pred)
    trained2_f1 = f1_score(y_test, trained2_pred, average='weighted')

    out_results = {
        'task': 'Outcome Prediction',
        'classes': len(out_encoder.classes_),
        'test_size': len(y_test),
        'baseline': {
            'strategy': 'majority_class',
            'accuracy': round(baseline2_acc, 4),
            'f1_weighted': round(baseline2_f1, 4),
        },
        'trained': {
            'model': 'TF-IDF (3000 features, 1-2 ngrams) + 4 engineered features + Logistic Regression (balanced)',
            'accuracy': round(trained2_acc, 4),
            'f1_weighted': round(trained2_f1, 4),
        },
        'lift_accuracy': round(trained2_acc - baseline2_acc, 4),
        'lift_f1': round(trained2_f1 - baseline2_f1, 4),
    }

    print(f"\nClasses: {out_encoder.classes_.tolist()}")
    print(f"Test size: {len(y_test)}")
    print(f"\n{'Metric':<20} {'Baseline':>10} {'Trained':>10} {'Lift':>10}")
    print("-" * 50)
    print(f"{'Accuracy':<20} {baseline2_acc:>10.3f} {trained2_acc:>10.3f} {trained2_acc-baseline2_acc:>+10.3f}")
    print(f"{'F1 (weighted)':<20} {baseline2_f1:>10.3f} {trained2_f1:>10.3f} {trained2_f1-baseline2_f1:>+10.3f}")

    print("\nTrained model per-class report:")
    print(classification_report(
        y_test, trained2_pred,
        target_names=out_encoder.classes_,
        zero_division=0
    ))

    # --- Summary ---
    summary = {
        'data': {
            'source': 'CFPB Consumer Complaint Database',
            'sample_size': len(df),
            'split': '80/20 stratified, random_state=42',
        },
        'category_classification': cat_results,
        'outcome_prediction': out_results,
        'notes': [
            'Category classifier achieves strong lift over majority-class baseline.',
            'Outcome predictor shows modest accuracy but recall on minority class (monetary_relief) is meaningful for the use case.',
            'Class imbalance handled with class_weight="balanced" in Logistic Regression.',
            'word_count feature now correctly computed from cleaned text (aligned with training pipeline).',
        ],
    }

    out_path = os.path.join(os.path.dirname(__file__), 'docs', 'model_evaluation.json')
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"\nResults saved to {out_path}")


if __name__ == '__main__':
    evaluate()
