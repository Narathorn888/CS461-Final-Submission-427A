import os
import json
from datetime import datetime
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
from src.preprocessor import (
    tokenize_thai,
    split_contrast_clauses,
    CONTRAST_SPLIT_RE,
    GENZ_POS_LEXICON,
    GENZ_NEG_LEXICON,
    NEUTRAL_PROTECTED_PHRASES,
    POS_NEGATED_IDIOMS,
    NEUTRAL_INQUIRY_CUES,
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)

MODEL_FILE = os.path.join(MODELS_DIR, "baseline_model.pkl")
METRICS_FILE = os.path.join(MODELS_DIR, "evaluation_results.json")

SUPPORTED_MODEL_TYPES = [
    "Logistic Regression (Balanced)",
    "LinearSVC (Calibrated)",
    "Multinomial Naive Bayes",
    "Random Forest (Balanced)",
]


def create_pipeline(
    model_type="Logistic Regression (Balanced)",
    max_features=8000,
    ngram_range=(1, 2),
    c_value=1.0,
    n_estimators=100,
):
    """
    Creates a TF-IDF + classifier pipeline for Thai sentiment classification.
    """
    if model_type == "LinearSVC (Calibrated)":
        clf = CalibratedClassifierCV(
            LinearSVC(C=c_value, class_weight="balanced", random_state=42),
            cv=3,
        )
    elif model_type == "Multinomial Naive Bayes":
        clf = MultinomialNB(alpha=1.0)
    elif model_type == "Random Forest (Balanced)":
        clf = RandomForestClassifier(
            n_estimators=int(n_estimators),
            class_weight="balanced",
            n_jobs=-1,
            random_state=42,
        )
    else:
        clf = LogisticRegression(
            C=c_value,
            class_weight="balanced",
            max_iter=500,
            random_state=42,
        )

    return Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                tokenizer=tokenize_thai,
                token_pattern=None,
                ngram_range=ngram_range,
                max_features=max_features,
                min_df=3,
            ),
        ),
        ("clf", clf),
    ])


def create_baseline_pipeline(max_features=8000, ngram_range=(1, 2)):
    """
    Creates TF-IDF + Logistic Regression pipeline with balanced class weights.
    """
    return create_pipeline(
        model_type="Logistic Regression (Balanced)",
        max_features=max_features,
        ngram_range=ngram_range,
        c_value=1.0,
    )


def train_and_evaluate(
    train_df,
    test_df,
    save_artifacts=True,
    model_type="Logistic Regression (Balanced)",
    max_features=8000,
    ngram_range=(1, 2),
    c_value=1.0,
    n_estimators=100,
):
    """
    Trains the selected model on train_df and evaluates on test_df.
    Saves model and metrics to models/ directory.
    """
    train_clean = train_df[["review_text", "sentiment_th"]].dropna().copy()
    test_clean = test_df[["review_text", "sentiment_th"]].dropna().copy()
    train_clean["review_text"] = train_clean["review_text"].astype(str).str.strip()
    test_clean["review_text"] = test_clean["review_text"].astype(str).str.strip()
    train_clean = train_clean[train_clean["review_text"] != ""]
    test_clean = test_clean[test_clean["review_text"] != ""]

    X_train = train_clean["review_text"].tolist()
    y_train = train_clean["sentiment_th"].tolist()
    X_test = test_clean["review_text"].tolist()
    y_test = test_clean["sentiment_th"].tolist()

    pipeline = create_pipeline(
        model_type=model_type,
        max_features=max_features,
        ngram_range=ngram_range,
        c_value=c_value,
        n_estimators=n_estimators,
    )
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)

    default_order = ["เชิงกลาง", "เชิงบวก", "เชิงลบ"]
    present_labels = set(y_train) | set(y_test)
    classes = [c for c in default_order if c in present_labels]
    for extra in sorted(present_labels - set(classes)):
        classes.append(extra)

    acc = float(accuracy_score(y_test, y_pred))
    macro_f1 = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))

    report_dict = classification_report(
        y_test, y_pred, labels=classes, target_names=classes, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_test, y_pred, labels=classes).tolist()

    results = {
        "model_name": f"TF-IDF + {model_type}",
        "model_type": model_type,
        "tokenizer": "PyThaiNLP newmm",
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "hyperparameters": {
            "max_features": int(max_features),
            "ngram_range": list(ngram_range),
            "c_value": float(c_value),
            "n_estimators": int(n_estimators),
        },
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "classes": classes,
        "classification_report": report_dict,
        "confusion_matrix": cm,
        "train_samples": len(X_train),
        "test_samples": len(X_test),
        "train_distribution": train_clean["sentiment_th"].value_counts().to_dict(),
        "test_distribution": test_clean["sentiment_th"].value_counts().to_dict(),
    }

    if save_artifacts:
        joblib.dump(pipeline, MODEL_FILE)
        with open(METRICS_FILE, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)

    return pipeline, results

def load_trained_model():
    """Loads the trained model pipeline."""
    if os.path.exists(MODEL_FILE):
        try:
            return joblib.load(MODEL_FILE)
        except Exception:
            return None
    return None

def load_metrics():
    """Loads saved evaluation results."""
    if os.path.exists(METRICS_FILE):
        try:
            with open(METRICS_FILE, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception:
            return None
    return None

def predict_single(model, text: str) -> dict:
    """
    Predicts sentiment and returns probabilities for all classes.
    """
    if not isinstance(text, str) or not text.strip():
        return {
            "prediction": "เชิงกลาง",
            "confidence": 0.0,
            "probabilities": {"เชิงกลาง": 0.0, "เชิงบวก": 0.0, "เชิงลบ": 0.0}
        }
        
    probs = model.predict_proba([text])[0]
    classes = list(model.classes_)
    pred_idx = np.argmax(probs)
    
    prob_dict = {cls: round(float(p), 4) for cls, p in zip(classes, probs)}
    
    return {
        "prediction": classes[pred_idx],
        "confidence": round(float(probs[pred_idx]), 4),
        "probabilities": prob_dict
    }


def predict_batch(model, texts) -> tuple:
    """
    Fast vectorized batch sentiment prediction for large comment files.
    Returns (predictions_list, confidences_list).
    """
    raw_list = ["" if pd.isna(t) else str(t).strip() for t in texts]
    n = len(raw_list)
    predictions = ["เชิงกลาง"] * n
    confidences = [0.0] * n

    valid_indices = [i for i, t in enumerate(raw_list) if t]
    if not valid_indices or model is None:
        return predictions, confidences

    valid_texts = [raw_list[i] for i in valid_indices]
    probs_matrix = model.predict_proba(valid_texts)
    classes = list(model.classes_)
    best_indices = np.argmax(probs_matrix, axis=1)

    for idx_pos, orig_idx in enumerate(valid_indices):
        best_c = int(best_indices[idx_pos])
        predictions[orig_idx] = str(classes[best_c])
        confidences[orig_idx] = round(float(probs_matrix[idx_pos, best_c]), 4)

    return predictions, confidences


_SORTED_NEUTRAL_PROTECTED = sorted(NEUTRAL_PROTECTED_PHRASES, key=len, reverse=True)
_SORTED_POS_NEGATED = sorted(POS_NEGATED_IDIOMS, key=len, reverse=True)
_SORTED_NEG_LEXICON = sorted(GENZ_NEG_LEXICON, key=len, reverse=True)
_SORTED_POS_LEXICON = sorted(GENZ_POS_LEXICON, key=len, reverse=True)
_SORTED_NEUTRAL_CUES = sorted(NEUTRAL_INQUIRY_CUES, key=len, reverse=True)


def _has_neutral_cue(text: str) -> bool:
    if not isinstance(text, str) or not text.strip():
        return False
    low = text.lower()
    return any(cue in low for cue in _SORTED_NEUTRAL_CUES)


def _detect_slang_polarity(text: str) -> tuple:
    """
    Detects positive and negative modern Thai E-Commerce / Gen Z terms.
    1) Masks neutral protected compounds (e.g. 'ไม่ช้าไม่เร็ว', 'อยู่ดีๆ', 'นิดเดียว').
    2) Detects & masks positive negated-negative idioms (e.g. 'ไม่จกตา', 'ไม่มีบุบ') BEFORE negative scan.
    3) Uses tokenized whole-word matching for short <=3-char words to avoid false substring hits,
       and longest-first phrase matching + masking for >=4-char expressions.
    """
    if not isinstance(text, str) or not text.strip():
        return [], []
    working = text.lower()

    for phrase in _SORTED_NEUTRAL_PROTECTED:
        if phrase in working:
            working = working.replace(phrase, " ")

    matched_pos = []
    for idiom in _SORTED_POS_NEGATED:
        if idiom in working:
            matched_pos.append(idiom)
            working = working.replace(idiom, " ")

    token_set = set(t.lower() for t in tokenize_thai(working, remove_stop=False))

    matched_neg = []
    for kw in _SORTED_NEG_LEXICON:
        kw_l = kw.lower()
        if len(kw_l) <= 3:
            if kw_l in token_set:
                matched_neg.append(kw)
                token_set.discard(kw_l)
        elif kw_l in working:
            matched_neg.append(kw)
            working = working.replace(kw_l, " ")

    # Refresh token set after multi-word negative masking so positive short tokens don't overlap
    if matched_neg:
        token_set = set(t.lower() for t in tokenize_thai(working, remove_stop=False))

    for kw in _SORTED_POS_LEXICON:
        kw_l = kw.lower()
        if len(kw_l) <= 3:
            if kw_l in token_set:
                matched_pos.append(kw)
                token_set.discard(kw_l)
        elif kw_l in working:
            matched_pos.append(kw)
            working = working.replace(kw_l, " ")

    return matched_pos, matched_neg


def _adjust_probs_with_slang(probs_dict: dict, matched_pos: list, matched_neg: list, is_neutral_cue: bool = False) -> dict:
    """
    Smoothly incorporates detected Gen Z / E-Commerce lexicon signals and neutral inquiry cues
    into class probabilities and re-normalizes so all classes sum to 1.0.
    """
    adjusted = {
        "เชิงกลาง": float(probs_dict.get("เชิงกลาง", 0.0)),
        "เชิงบวก": float(probs_dict.get("เชิงบวก", 0.0)),
        "เชิงลบ": float(probs_dict.get("เชิงลบ", 0.0)),
    }
    for k, v in probs_dict.items():
        if k not in adjusted:
            adjusted[k] = float(v)

    if matched_pos:
        adjusted["เชิงบวก"] += min(0.70, 0.28 * len(matched_pos))
    if matched_neg:
        adjusted["เชิงลบ"] += min(0.70, 0.28 * len(matched_neg))
    if is_neutral_cue and not matched_neg and not matched_pos:
        adjusted["เชิงกลาง"] += 0.55

    total = sum(adjusted.values())
    if total > 0:
        adjusted = {k: round(v / total, 4) for k, v in adjusted.items()}
    return adjusted


def _predict_clause_polarity(model, clause_text: str) -> str:
    """Predicts polarity label of a single clause using ML + Gen Z slang boost."""
    base = predict_single(model, clause_text)
    c_pos, c_neg = _detect_slang_polarity(clause_text)
    if c_pos and not c_neg:
        return "เชิงบวก"
    if c_neg and not c_pos:
        return "เชิงลบ"
    adj = _adjust_probs_with_slang(base["probabilities"], c_pos, c_neg, _has_neutral_cue(clause_text))
    return max(adj, key=adj.get)


def analyze_comment(model, text: str) -> dict:
    """
    Analyzes a Thai review with Gen Z slang boosting, negated-positive handling,
    and Mixed Sentiment detection via contrast clause splitting + close-margin ambiguity checks.
    """
    if not isinstance(text, str) or not text.strip():
        return {
            "prediction": "เชิงกลาง",
            "confidence": 0.0,
            "probabilities": {"เชิงกลาง": 0.0, "เชิงบวก": 0.0, "เชิงลบ": 0.0},
            "is_mixed": False,
            "positive_parts": [],
            "negative_parts": [],
            "slang_pos": [],
            "slang_neg": [],
        }

    base = predict_single(model, text) if model is not None else {
        "prediction": "เชิงกลาง",
        "confidence": 0.34,
        "probabilities": {"เชิงกลาง": 0.34, "เชิงบวก": 0.33, "เชิงลบ": 0.33},
    }
    matched_pos, matched_neg = _detect_slang_polarity(text)
    neutral_cue = _has_neutral_cue(text)
    prob_dict = _adjust_probs_with_slang(base["probabilities"], matched_pos, matched_neg, neutral_cue)

    best_cls = max(prob_dict, key=prob_dict.get)
    max_prob = float(prob_dict[best_cls])
    prob_pos = float(prob_dict.get("เชิงบวก", 0.0))
    prob_neg = float(prob_dict.get("เชิงลบ", 0.0))

    clauses = split_contrast_clauses(text)
    pos_parts, neg_parts = [], []
    if len(clauses) >= 2 and model is not None:
        for cl in clauses:
            cl_label = _predict_clause_polarity(model, cl)
            if cl_label == "เชิงบวก":
                pos_parts.append(cl)
            elif cl_label == "เชิงลบ":
                neg_parts.append(cl)

    has_clause_mix = bool(pos_parts and neg_parts)
    has_lexicon_mix = len(clauses) < 2 and bool(matched_pos and matched_neg)
    has_close_margin_mix = (
        not neutral_cue
        and not (matched_neg and not matched_pos)
        and not (matched_pos and not matched_neg)
        and max_prob < 0.44
        and abs(prob_pos - prob_neg) <= 0.14
        and prob_pos >= 0.25
        and prob_neg >= 0.25
    )

    is_mixed = has_clause_mix or has_lexicon_mix or has_close_margin_mix
    if is_mixed:
        final_pred = "ก่ำกึ่ง (ผสม)"
        if has_clause_mix or has_lexicon_mix:
            conf = min(0.95, max(max_prob, (prob_pos + prob_neg) * 0.88))
        else:
            conf = max_prob
    else:
        final_pred = best_cls
        conf = max_prob

    return {
        "prediction": final_pred,
        "confidence": round(float(conf), 4),
        "probabilities": prob_dict,
        "is_mixed": is_mixed,
        "positive_parts": pos_parts,
        "negative_parts": neg_parts,
        "slang_pos": matched_pos,
        "slang_neg": matched_neg,
    }


def analyze_batch(model, texts) -> list:
    """
    Fast batch analyzer that leverages vectorized ML inference and invokes
    clause-level mixed-sentiment & slang adjustment only when needed.
    """
    raw_list = ["" if pd.isna(t) else str(t).strip() for t in texts]
    n = len(raw_list)
    if n == 0:
        return []

    base_preds, base_confs = predict_batch(model, raw_list)
    probs_matrix = None
    classes = []
    valid_map = {}
    valid_indices = [i for i, t in enumerate(raw_list) if t]
    if valid_indices and model is not None:
        valid_texts = [raw_list[i] for i in valid_indices]
        probs_matrix = model.predict_proba(valid_texts)
        classes = list(model.classes_)
        for pos, orig_i in enumerate(valid_indices):
            valid_map[orig_i] = pos

    results = []
    for i, text in enumerate(raw_list):
        if not text:
            results.append({
                "prediction": "เชิงกลาง",
                "confidence": 0.0,
                "probabilities": {"เชิงกลาง": 0.0, "เชิงบวก": 0.0, "เชิงลบ": 0.0},
                "is_mixed": False,
                "positive_parts": [],
                "negative_parts": [],
                "slang_pos": [],
                "slang_neg": [],
            })
            continue

        matched_pos, matched_neg = _detect_slang_polarity(text)
        has_contrast = bool(CONTRAST_SPLIT_RE.search(text))
        needs_deep = (
            has_contrast
            or bool(matched_pos)
            or bool(matched_neg)
            or _has_neutral_cue(text)
            or base_confs[i] < 0.48
        )

        if needs_deep:
            results.append(analyze_comment(model, text))
        else:
            p_row = probs_matrix[valid_map[i]] if probs_matrix is not None and i in valid_map else []
            p_dict = {str(c): round(float(p), 4) for c, p in zip(classes, p_row)}
            results.append({
                "prediction": base_preds[i],
                "confidence": base_confs[i],
                "probabilities": p_dict,
                "is_mixed": False,
                "positive_parts": [],
                "negative_parts": [],
                "slang_pos": [],
                "slang_neg": [],
            })
    return results

