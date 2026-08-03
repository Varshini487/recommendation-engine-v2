# 🎯 Recommendation Engine v2

A deep-learning recommender using **Neural Collaborative Filtering (NCF)** and learned user/item embeddings. It predicts how strongly a user will interact with an item and returns personalized recommendations.

## How it works
1. Convert user-item interactions into integer IDs.
2. Learn separate embedding vectors for users and items.
3. Feed the embeddings into a Generalized Matrix Factorization branch and an MLP branch.
4. Concatenate both branches and predict an interaction probability.
5. Rank unseen items by predicted score and serve the top-N list.

## Tech stack
- Python, Pandas, NumPy
- TensorFlow/Keras embedding model
- Scikit-learn for evaluation and train/test splitting
- Streamlit demo UI

## Run
```bash
git clone https://github.com/Varshini487/recommendation-engine-v2
cd recommendation-engine-v2
pip install -r requirements.txt
streamlit run app.py
```

## Interview-ready points
- **Why NCF?** Matrix factorization uses a dot product, while NCF learns nonlinear user-item interactions through an MLP; that captures preferences such as genre combinations and context.
- **How do you avoid leakage?** Split interactions by time or user, and evaluate only on items the user had not seen during training.
- **What metrics matter?** Precision@K, Recall@K, and NDCG@K are more useful than accuracy because recommendation is a ranking problem.

> This repository uses a small synthetic dataset for a reproducible demo. Replace it with anonymized production interactions for a real deployment.
