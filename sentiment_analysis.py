"""
Sentiment Analysis of Amazon Product Reviews
============================================

Classifies product reviews as positive or negative.

Label
    The star rating given by the customer: 4-5 stars = positive, 1-2 stars = negative.
    3-star reviews are neutral and left out.

Steps
    1. Text preprocessing (lowercase, punctuation, numbers, stopwords, lemmatization)
    2. Text visualisation: most frequent words and a word cloud (optional, --eda)
    3. Lexicon baseline: VADER sentiment scores, without any training
    4. Machine learning: TF-IDF / count features with logistic regression and random forest,
       compared with cross-validation and evaluated once on a held-out test set

Usage:
    python sentiment_analysis.py --data data/amazon_reviews.csv
    python sentiment_analysis.py --data data/amazon_reviews.csv --eda
"""

import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt
import nltk
import pandas as pd
from nltk.corpus import stopwords
from nltk.sentiment import SentimentIntensityAnalyzer
from nltk.stem import WordNetLemmatizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline

SEED = 42
# Negations and intensifiers change the meaning of a sentence, so they are NOT removed.
KEEP_WORDS = {"no", "nor", "not", "very", "too", "don't", "doesn't", "didn't", "isn't", "wasn't",
              "aren't", "weren't", "won't", "wouldn't", "couldn't", "shouldn't", "can't", "haven't"}


def download_nltk_data():
    for resource, path in [("stopwords", "corpora/stopwords"), ("wordnet", "corpora/wordnet"),
                           ("vader_lexicon", "sentiment/vader_lexicon.zip")]:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(resource, quiet=True)


# -----------------------------------------------------------------------------
# 1. Data and preprocessing
# -----------------------------------------------------------------------------
def load_data(path):
    """Read the reviews and create the label from the star rating."""
    df = pd.read_csv(path)
    df = df.dropna(subset=["reviewText"])
    df = df[df["overall"] != 3].copy()
    df["label"] = (df["overall"] >= 4).astype(int)   # 1 = positive, 0 = negative
    return df.reset_index(drop=True)


def make_cleaner():
    stop_words = set(stopwords.words("english")) - KEEP_WORDS
    lemmatizer = WordNetLemmatizer()

    def clean(text):
        text = text.lower().replace("’", "'")
        text = re.sub(r"n't\b", " not", text)        # "doesn't" -> "does not"
        text = re.sub(r"[^a-z\s]", " ", text)         # punctuation and numbers
        words = [lemmatizer.lemmatize(w) for w in text.split() if w not in stop_words and len(w) > 1]
        return " ".join(words)

    return clean


# -----------------------------------------------------------------------------
# 2. Visualisation
# -----------------------------------------------------------------------------
def plot_words(df, output):
    words = pd.Series(" ".join(df["clean_text"]).split()).value_counts()
    fig, ax = plt.subplots(figsize=(10, 5))
    words.head(25).plot.bar(ax=ax)
    ax.set_title("Most frequent words")
    fig.tight_layout()
    fig.savefig(output / "top_words.png", dpi=120)
    plt.close(fig)

    try:
        from wordcloud import WordCloud
    except ImportError:
        print("wordcloud is not installed; word cloud skipped")
        return
    cloud = WordCloud(max_words=100, background_color="white", width=1000, height=500)
    cloud.generate(" ".join(df["clean_text"])).to_file(str(output / "wordcloud.png"))


# -----------------------------------------------------------------------------
# 3.-4. Models
# -----------------------------------------------------------------------------
def models():
    """Text features and classifiers in one pipeline, so that the vocabulary
    is learned from the training folds only."""
    return {
        "TF-IDF (words) + Logistic Regression": make_pipeline(
            TfidfVectorizer(min_df=2), LogisticRegression(max_iter=1000, class_weight="balanced")),
        "TF-IDF (1-2 grams) + Logistic Regression": make_pipeline(
            TfidfVectorizer(min_df=2, ngram_range=(1, 2)), LogisticRegression(max_iter=1000, class_weight="balanced")),
        "Counts + Random Forest": make_pipeline(
            CountVectorizer(min_df=2), RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                                              random_state=SEED, n_jobs=-1)),
    }


def main():
    parser = argparse.ArgumentParser(description="Sentiment analysis of Amazon reviews")
    parser.add_argument("--data", default="data/amazon_reviews.csv", help="Path to the input CSV")
    parser.add_argument("--output", default="output", help="Folder for results and figures")
    parser.add_argument("--eda", action="store_true", help="Save word frequency plots and a word cloud")
    args = parser.parse_args()

    output = Path(args.output)
    output.mkdir(exist_ok=True)
    download_nltk_data()

    df = load_data(args.data)
    df["clean_text"] = df["reviewText"].apply(make_cleaner())
    print(f"Reviews: {len(df)} (3-star reviews left out)")
    print(f"Positive: {df['label'].mean():.1%}, negative: {1 - df['label'].mean():.1%}")
    if args.eda:
        plot_words(df, output)

    train, test = train_test_split(df, test_size=0.2, stratify=df["label"], random_state=SEED)

    # Lexicon baseline: VADER works best on the original text (it uses punctuation, capitals, "not").
    sia = SentimentIntensityAnalyzer()
    vader = test["reviewText"].apply(lambda text: sia.polarity_scores(text)["compound"])
    results = {"VADER (no training)": {
        "ROC AUC": roc_auc_score(test["label"], vader),
        "F1 (macro)": f1_score(test["label"], (vader > 0).astype(int), average="macro"),
    }}

    print("\n5-fold CV ROC AUC on the training set:")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    fitted = {}
    for name, model in models().items():
        auc = cross_val_score(model, train["clean_text"], train["label"], cv=cv, scoring="roc_auc")
        print(f"  {name:<42} {auc.mean():.3f} (± {auc.std():.3f})")
        fitted[name] = model.fit(train["clean_text"], train["label"])
        prob = fitted[name].predict_proba(test["clean_text"])[:, 1]
        results[name] = {
            "ROC AUC": roc_auc_score(test["label"], prob),
            "F1 (macro)": f1_score(test["label"], (prob >= 0.5).astype(int), average="macro"),
        }

    results = pd.DataFrame(results).T.round(3)
    print("\nTest set performance:")
    print(results)
    results.to_csv(output / "test_results.csv")

    best = results.drop(index="VADER (no training)")["ROC AUC"].idxmax()
    print(f"\nBest model: {best}")
    print(classification_report(test["label"], fitted[best].predict(test["clean_text"]),
                                target_names=["negative", "positive"]))

    clean = make_cleaner()
    examples = ["This product is great", "It stopped working after a week, very disappointed",
                "Not bad, but not as good as I expected"]
    print("Example predictions (probability of positive):")
    for text in examples:
        print(f"  {fitted[best].predict_proba([clean(text)])[0, 1]:.2f}  {text}")


if __name__ == "__main__":
    main()
