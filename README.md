# GNN book recommender

An interactive book recommender built on graph neural networks. You rate a few books, the model fine-tunes on your
ratings, and the site shows ten varied suggestions. This was my bachelor's thesis at the Faculty of Computer Science
and Engineering in Skopje (2024).

![Screenshot of the app](https://github.com/user-attachments/assets/4e92702e-abfd-4bb4-a925-154cd4071177)

## How it works

1. **Data:** the [Amazon Books Reviews](https://www.kaggle.com/datasets/mohamedbakhet/amazon-books-reviews) dataset
   from Kaggle, cleaned and enriched with Google Books and Wikipedia.
2. **Graph:** 24,675 users and 11,585 books, joined by 496,857 reviews with a score of 3 or higher.
3. **Models:** GraphSAGE, a graph transformer and a graph attention network (GAT), each trained to predict whether a
   user reviewed a book. They learn from the review graph alone.
4. **App:** a Flask API runs the GAT and a SvelteKit site shows the results. Books too similar to one already picked
   are skipped, judged by author, publisher, category and RoBERTa embeddings of the title and description.

## Results

Validation set: 10 % of the reviews, plus two random non-reviewed pairs for each real one (149,055 pairs in total).

| Model | ROC AUC | Precision in top 5,000 | Precision in top 10,000 | Precision in top 50,000 |
|---|---:|---:|---:|---:|
| GraphSAGE | 0.821 | 0.994 | 0.975 | 0.587 |
| Graph transformer | 0.859 | **0.999** | **0.992** | 0.687 |
| GAT (used in the app) | **0.915** | 0.989 | 0.977 | **0.702** |

Precision in the top *k* is the share of real reviews among the *k* highest-scored pairs (called `hit@k` in the
notebook). It is measured over all users together, so it is not a per-user recommendation score. These are validation
scores, not test scores. Training and evaluation are in
[`model_training.ipynb`](book-recommender-backend/gnn/training/model_training.ipynb).

## Run it

> **Missing file:** the backend reads `book-recommender-backend/data/newBooks6.csv`, the final enriched book table,
> which is not in this repository yet. Without it the API will not start.

You need Python 3.10 and Node.js. `requirements.txt` pins the CUDA 12.1 builds of PyTorch and its extensions.

```bash
git clone https://github.com/arsovskii/diplomska-recommender.git
cd diplomska-recommender

# Backend, http://localhost:5000
pip install -r requirements.txt \
  --extra-index-url https://download.pytorch.org/whl/cu121 \
  -f https://data.pyg.org/whl/torch-2.4.0+cu121.html
cd book-recommender-backend
python app.py

# Frontend, in a second terminal from the repository root
cd book-recommender-frontend
npm install
npm run dev
```

## Built with

PyTorch, PyTorch Geometric, Transformers (RoBERTa), pandas, scikit-learn, Flask, SvelteKit, Tailwind CSS, DaisyUI
