# 🩺 Medical Spelling Correction & Fake Review Detection

Group project with **Ong Yen Lin** for the MSc Natural Language Processing module (Asia Pacific University, 2026). We built both parts together.

The project has two parts:
1. **Medical spelling correction:** a probabilistic spell checker for medical text, with a five-tab web interface.
2. **Fake review detection:** a classifier that tells computer-generated product reviews from human-written ones.

---

## Part 1: Medical spelling correction

![Spell checker flagging errors in a medical sentence](images/spell_checker.png)

**How it works:**
- **Corpus:** a medical dictionary combined with a medical domain text corpus, about 2 million tokens in total (41,967-word base vocabulary).
- **Model:** a Noisy Channel Model with a Laplace-smoothed bigram language model, so context helps pick the right word.
- **Candidates:** Levenshtein and Damerau-Levenshtein edit distance (Damerau also catches swapped letters, like "recieved").
- **Vocabulary expansion:** morphological rules grow the vocabulary to about 712,000 forms, so inflected words like "complained" aren't flagged.
- **Error types:** non-word errors ("diabetis") and real-word errors, where a valid word doesn't fit its context ("could effect the patient").
- **Extras:** part-of-speech tagging, Word2Vec semantic similarity and TF-IDF retrieval of related passages from the corpus.
- **Interface:** a Flask web app with five tabs: Spell Checker, POS Analysis, Semantics, IR Retrieval and Dictionary.

**Results:** all 16 medical misspelling test cases were corrected at top-1. That's a small hand-picked test set, so the next step is a larger benchmark. The screenshot also shows a limit: "blud" is corrected to "blue" rather than "blood", because the candidate ranking leans on edit distance over medical context.

---

## Part 2: Fake review detection

![Fake Review Detector app classifying a review as computer-generated](images/fake_review_app.png)

**Data:** 40,432 balanced product reviews labelled computer-generated (CG) or original (OR). EDA showed original reviews are noticeably longer on average (397 vs 306 characters).

**Approach:** TF-IDF features (up to trigrams) with Logistic Regression and Linear SVM, a base model each plus 3 tuned configurations each using RandomizedSearchCV with 3-fold cross-validation on the training set, 8 configurations in total. 80/20 stratified train/test split.

| Model | Accuracy | F1 | ROC-AUC |
|---|---|---|---|
| Logistic Regression (base) | 0.9343 | 0.9353 | 0.9823 |
| Linear SVM (base) | 0.9460 | 0.9461 | 0.9877 |
| **Logistic Regression (tuned)** | **0.9551** | **0.9554** | **0.9908** |
| Linear SVM (tuned) | 0.9550 | 0.9552 | 0.9908 |

Tuning added about 2 points of accuracy to Logistic Regression. The two tuned models are practically tied, so the simpler, interpretable Logistic Regression was chosen. It's also exported to a standalone HTML page that classifies reviews offline in the browser.

![Performance of all 8 model configurations](images/fake_review_results.png)

---

## Repository structure

```
nlp-medical-spelling-fake-reviews/
├── README.md
├── images/
└── notebooks/
    ├── 01_medical_spelling_correction.ipynb
    └── 02_fake_review_detection.ipynb
```

## Tech stack

Python · NLTK · Gensim (Word2Vec) · scikit-learn · Flask · ipywidgets · pdfplumber · pandas · Matplotlib · Seaborn

## Data

- **Fake reviews:** Fake Reviews Dataset by mexwell on Kaggle.
- **Spelling corpus:** a medical dictionary PDF and a 2 GB medical domain corpus (JSONL). Neither is included here because of size and copyright. Notebook 01 shows how they were processed.
