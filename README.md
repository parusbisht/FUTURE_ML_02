# Customer Support Ticket Classification & Prioritization

An ML system that reads a support ticket's text and automatically predicts its **category** (Billing, Technical Issue, Cancellation, Refund, Product Inquiry) and **priority** (Critical / High / Medium / Low) — built as a decision-support tool for support teams, not another chatbot.

## Overview

Support teams lose time manually sorting tickets before they can even start solving them. This project builds the ML pipeline that automates that sorting: text cleaning → TF-IDF feature extraction → classification models → evaluation, plus a transparent keyword-based urgency rule as a practical complement to the ML model.

## Project Structure

```
ticket-classification-project/
├── data/
│   └── customer_support_tickets.csv
├── ticket_classification.ipynb     # full analysis notebook
├── requirements.txt
├── .gitignore
└── README.md
```

## Notebook Walkthrough

| Step | What it does |
|---|---|
| 1. Data Loading & Exploration | Loads tickets, checks class balance for category and priority |
| 2. Text Cleaning | Lowercasing, removing unfilled template placeholders, punctuation/number stripping |
| 3. Feature Extraction | TF-IDF vectorization (unigrams + bigrams, 2000 features) |
| 4. Category Classification | Logistic Regression & Naive Bayes, evaluated against a majority-class baseline |
| 5. Priority Classification | Logistic Regression, same evaluation approach |
| 6. Keyword Urgency Overlay | A transparent, rule-based urgency scorer as a bonus/complementary layer |
| 7. Model Comparison | Accuracy summary across every model and task |
| Business Interpretation | How this pipeline is meant to be used, and what to expect on real production data |

## Getting Started

```bash
git clone <your-repo-url>
cd ticket-classification-project
python3 -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook ticket_classification.ipynb
```

## Honest Result — and Why It's Reported This Way

On this specific public dataset, neither classifier beats a simple majority-class guess. The notebook investigates why and confirms it directly: the ticket text in this dataset is templated/synthetic, and category/priority labels were assigned independently of the text content (verified with a cross-tabulation showing near-uniform label distribution across every ticket subject).

This is reported transparently rather than papered over, because it's the more useful finding for anyone reusing this code: **the pipeline is built and validated correctly** — cleaning, TF-IDF, classification, and evaluation all work as intended — and is ready to show a real accuracy lift the moment it's pointed at real historical support tickets, where urgent language genuinely correlates with urgent issues.

## Recommended Next Step for Real Deployment

- Re-run this exact notebook on a company's own historical tickets (with true resolved category/priority labels) — that's the one input that needs to change.
- Keep the keyword-based urgency rule alongside the ML model in production: it's cheap, explainable, and catches obvious urgent language immediately, even before the ML model has enough labeled data to be confident.
- Retrain periodically as new tickets are labeled — this is meant to be a living system, not a one-time model.

## Tools Used

Python, Pandas, NumPy, Scikit-learn (TF-IDF, Logistic Regression, Naive Bayes), Matplotlib, Jupyter
