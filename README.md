# Sentiment Analysis of Amazon Product Reviews

Classifying Amazon product reviews as positive or negative, and comparing a ready-made sentiment lexicon (VADER) with machine learning models trained on the reviews.

## Business problem

Online shops receive far more reviews than anyone can read. An automatic sentiment classifier helps to spot dissatisfied customers and recurring product problems early.

## Data

Amazon reviews of an electronics product. The main columns are:

| Column | Description |
|---|---|
| `reviewText` | Text of the review |
| `overall` | Star rating given by the customer (1–5) |

**Label:** the customer's own star rating. Reviews with 4–5 stars are **positive** and reviews with 1–2 stars are **negative**. 3-star reviews are neutral and left out. Most reviews are positive, so the classes are imbalanced. The models therefore use class weights, and results are reported with ROC AUC and macro F1 instead of accuracy.

> The dataset is not included in this repository. Save it as `data/amazon_reviews.csv`.

## Method

1. **Text preprocessing:** lowercase, expand "n't" to "not", remove punctuation and numbers, remove stopwords and lemmatize words (NLTK). Negations and intensifiers such as *not*, *no* and *very* are **kept**, because removing them would turn "not good" into "good".
2. **Text visualisation** (optional): bar chart of the most frequent words and a word cloud.
3. **Lexicon baseline:** VADER gives each review a sentiment score without any training. It is applied to the original text, because it uses punctuation and capital letters.
4. **Machine learning:** three text pipelines are compared:
   - TF-IDF of single words + logistic regression
   - TF-IDF of single words and word pairs (bigrams) + logistic regression
   - Word counts + random forest

   The vocabulary is learned inside each pipeline, so the test data never influence it. Models are compared with 5-fold cross-validation on 80% of the data and evaluated once on the remaining 20%.

## How to run

```bash
pip install -r requirements.txt
python sentiment_analysis.py --data data/amazon_reviews.csv          # models only
python sentiment_analysis.py --data data/amazon_reviews.csv --eda    # also word frequency plot and word cloud
```

The NLTK resources (stopwords, WordNet and the VADER lexicon) are downloaded on the first run. The script prints the cross-validation and test results, a classification report for the best model and predictions for a few example sentences. Results and figures are saved in the `output/` folder.

## Tech stack

Python, pandas, NLTK, scikit-learn, matplotlib, wordcloud
