"""Categorized NLP experimentation catalog linked to editable Python scripts."""
from __future__ import annotations

import importlib.util
from dataclasses import dataclass


@dataclass(frozen=True)
class ExperimentTemplate:
    id: str
    category: str
    title: str
    summary: str
    filename: str
    requires: tuple[str, ...]
    code_template: str

    def is_available(self) -> tuple[bool, list[str]]:
        missing = [pkg for pkg in self.requires if importlib.util.find_spec(pkg) is None]
        return (len(missing) == 0), missing


CATEGORIES: tuple[str, ...] = (
    "Text Representation",
    "Linguistic Processing",
    "Classification",
    "Clustering",
    "Topic Modelling",
    "Sentiment Analysis",
    "Similarity & Retrieval",
)

CATALOG: tuple[ExperimentTemplate, ...] = (
    # ── Text Representation ─────────────────────────────────────────────────
    ExperimentTemplate(
        id="bow",
        category="Text Representation",
        title="Bag of Words (CountVectorizer)",
        summary="Build a document-term frequency matrix and inspect the most common terms.",
        filename="exp_bag_of_words.py",
        requires=("sklearn", "pandas"),
        code_template='''"""Bag of Words representation — fully editable."""
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

df = pd.read_csv("{dataset_path}")
texts = df["text"].fillna("").astype(str).tolist()

vec = CountVectorizer(max_features=40, stop_words="english")
X = vec.fit_transform(texts)
bow_df = pd.DataFrame(X.toarray(), columns=vec.get_feature_names_out())
print(f"BoW matrix shape: {bow_df.shape}")
bow_df.head(15)
''',
    ),
    ExperimentTemplate(
        id="tfidf",
        category="Text Representation",
        title="TF-IDF Vectorization",
        summary="Weight terms by inverse document frequency and plot top mean TF-IDF scores.",
        filename="exp_tfidf.py",
        requires=("sklearn", "pandas", "plotly"),
        code_template='''"""TF-IDF representation with interactive Plotly output."""
import pandas as pd
import plotly.express as px
from sklearn.feature_extraction.text import TfidfVectorizer

df = pd.read_csv("{dataset_path}")
texts = df["text"].fillna("").astype(str).tolist()

vec = TfidfVectorizer(max_features=500, stop_words="english", ngram_range=(1, 2))
X = vec.fit_transform(texts)
mean_scores = (
    pd.Series(X.mean(axis=0).A1, index=vec.get_feature_names_out())
    .sort_values(ascending=False)
    .head(20)
    .reset_index()
)
mean_scores.columns = ["term", "mean_tfidf"]
fig = px.bar(mean_scores.sort_values("mean_tfidf"), x="mean_tfidf", y="term", orientation="h",
             title="Top 20 Mean TF-IDF Terms")
fig.show()
mean_scores
''',
    ),
    ExperimentTemplate(
        id="ngram_rep",
        category="Text Representation",
        title="N-gram Feature Extraction",
        summary="Inspect frequent unigrams, bigrams, and trigrams across the active dataset.",
        filename="exp_ngrams.py",
        requires=("pandas",),
        code_template='''"""N-gram frequency extraction — edit N below."""
import re
from collections import Counter
import pandas as pd

N = 2
df = pd.read_csv("{dataset_path}")
counts = Counter()
for text in df["text"].fillna("").astype(str):
    toks = re.findall(r"[a-z0-9']+", text.lower())
    counts.update(" ".join(toks[i:i+N]) for i in range(len(toks) - N + 1))

pd.DataFrame(counts.most_common(30), columns=[f"{N}_gram", "count"])
''',
    ),
    ExperimentTemplate(
        id="sentence_embeddings",
        category="Text Representation",
        title="Sentence Embeddings (SentenceTransformers)",
        summary="Encode documents into dense semantic vectors (requires local sentence-transformers model).",
        filename="exp_sentence_embeddings.py",
        requires=("sentence_transformers", "pandas"),
        code_template='''"""Dense sentence embeddings with SentenceTransformers."""
import pandas as pd
from sentence_transformers import SentenceTransformer

df = pd.read_csv("{dataset_path}")
texts = df["text"].fillna("").astype(str).head(50).tolist()

model = SentenceTransformer("all-MiniLM-L6-v2")
embeddings = model.encode(texts, show_progress_bar=False)
print("Embeddings shape:", embeddings.shape)
''',
    ),
    ExperimentTemplate(
        id="word2vec",
        category="Text Representation",
        title="Word2Vec (Gensim)",
        summary="Train local skip-gram or CBOW word embeddings from your corpus.",
        filename="exp_word2vec.py",
        requires=("gensim", "pandas"),
        code_template='''"""Train local Word2Vec embeddings on your active dataset."""
import re
import pandas as pd
from gensim.models import Word2Vec

df = pd.read_csv("{dataset_path}")
sentences = [re.findall(r"[a-z]+", t.lower()) for t in df["text"].fillna("").astype(str)]
model = Word2Vec(sentences, vector_size=100, window=5, min_count=2, workers=2)
print("Vocabulary size:", len(model.wv))
print(model.wv.index_to_key[:20])
''',
    ),
    # ── Linguistic Processing ───────────────────────────────────────────────
    ExperimentTemplate(
        id="tokenization",
        category="Linguistic Processing",
        title="Tokenization Comparison",
        summary="Compare whitespace vs regex tokenization and inspect token length distribution.",
        filename="exp_tokenization.py",
        requires=("pandas",),
        code_template='''"""Tokenization comparison on active dataset."""
import re
import pandas as pd

df = pd.read_csv("{dataset_path}")
texts = df["text"].fillna("").astype(str)
df["ws_tokens"] = texts.str.split().str.len()
df["re_tokens"] = texts.apply(lambda t: len(re.findall(r"[A-Za-z0-9']+", t)))
df[["text", "ws_tokens", "re_tokens"]].head(20)
''',
    ),
    ExperimentTemplate(
        id="stem_lemma",
        category="Linguistic Processing",
        title="Stemming vs Lemmatization",
        summary="Compare Porter stemming with optional WordNet lemmatization side by side.",
        filename="exp_stem_vs_lemma.py",
        requires=("nltk", "pandas"),
        code_template='''"""Compare PorterStemmer vs WordNetLemmatizer (if WordNet is downloaded)."""
import re
import pandas as pd
from nltk.stem import PorterStemmer

df = pd.read_csv("{dataset_path}")
ps = PorterStemmer()
sample_words = sorted({w for t in df["text"].fillna("").head(30) for w in re.findall(r"[a-z]+", str(t).lower())})[:30]
rows = [{"word": w, "stem": ps.stem(w)} for w in sample_words]
try:
    from nltk.stem import WordNetLemmatizer
    lem = WordNetLemmatizer()
    for r in rows:
        r["lemma"] = lem.lemmatize(r["word"])
except Exception:
    print("Note: WordNet corpus not downloaded locally; showing Porter stems only.")

pd.DataFrame(rows)
''',
    ),
    ExperimentTemplate(
        id="pos_ner",
        category="Linguistic Processing",
        title="POS Tagging & NER (spaCy)",
        summary="Run part-of-speech tagging and named entity recognition with spaCy.",
        filename="exp_spacy_pos_ner.py",
        requires=("spacy", "pandas"),
        code_template='''"""POS tagging and Named Entity Recognition via spaCy."""
import pandas as pd
import spacy

df = pd.read_csv("{dataset_path}")
nlp = spacy.load("en_core_web_sm")
rows = []
for doc_text in df["text"].fillna("").head(20):
    doc = nlp(str(doc_text))
    rows.append({
        "text": str(doc_text)[:80],
        "entities": [(e.text, e.label_) for e in doc.ents],
        "pos_sample": [(t.text, t.pos_) for t in doc[:8]],
    })
pd.DataFrame(rows)
''',
    ),
    # ── Classification ──────────────────────────────────────────────────────
    ExperimentTemplate(
        id="naive_bayes",
        category="Classification",
        title="Naive Bayes Baseline",
        summary="Train & evaluate a Multinomial Naive Bayes classifier on a labeled column.",
        filename="exp_naive_bayes.py",
        requires=("sklearn", "pandas"),
        code_template='''"""Multinomial Naive Bayes baseline — set LABEL_COL to your target column."""
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

df = pd.read_csv("{dataset_path}")
LABEL_COL = "label"  # Update to match your dataset's label column (e.g. sender, category)
if LABEL_COL not in df.columns:
    raise ValueError(f"Column '{LABEL_COL}' not found. Available: {list(df.columns)}")

clean = df[["text", LABEL_COL]].dropna()
X_train, X_test, y_train, y_test = train_test_split(
    clean["text"].astype(str), clean[LABEL_COL].astype(str), test_size=0.25, random_state=42
)
pipe = make_pipeline(TfidfVectorizer(stop_words="english"), MultinomialNB())
pipe.fit(X_train, y_train)
print(classification_report(y_test, pipe.predict(X_test)))
''',
    ),
    ExperimentTemplate(
        id="logreg",
        category="Classification",
        title="Logistic Regression Baseline",
        summary="Train TF-IDF + Logistic Regression and inspect top weighted features per class.",
        filename="exp_logistic_regression.py",
        requires=("sklearn", "pandas"),
        code_template='''"""Logistic Regression text classifier — set LABEL_COL below."""
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

df = pd.read_csv("{dataset_path}")
LABEL_COL = "label"
if LABEL_COL not in df.columns:
    raise ValueError(f"Column '{LABEL_COL}' not found. Available: {list(df.columns)}")

clean = df[["text", LABEL_COL]].dropna()
X_train, X_test, y_train, y_test = train_test_split(
    clean["text"].astype(str), clean[LABEL_COL].astype(str), test_size=0.25, random_state=42
)
pipe = make_pipeline(TfidfVectorizer(max_features=3000, ngram_range=(1, 2)), LogisticRegression(max_iter=1000))
pipe.fit(X_train, y_train)
print(classification_report(y_test, pipe.predict(X_test)))
''',
    ),
    ExperimentTemplate(
        id="svm",
        category="Classification",
        title="Linear SVM Classifier",
        summary="Strong linear baseline for sparse high-dimensional TF-IDF text classification.",
        filename="exp_linear_svm.py",
        requires=("sklearn", "pandas"),
        code_template='''"""Linear SVM text classifier — set LABEL_COL below."""
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

df = pd.read_csv("{dataset_path}")
LABEL_COL = "label"
if LABEL_COL not in df.columns:
    raise ValueError(f"Column '{LABEL_COL}' not found. Available: {list(df.columns)}")

clean = df[["text", LABEL_COL]].dropna()
X_train, X_test, y_train, y_test = train_test_split(
    clean["text"].astype(str), clean[LABEL_COL].astype(str), test_size=0.25, random_state=42
)
pipe = make_pipeline(TfidfVectorizer(max_features=5000), LinearSVC())
pipe.fit(X_train, y_train)
print(classification_report(y_test, pipe.predict(X_test)))
''',
    ),
    # ── Clustering ──────────────────────────────────────────────────────────
    ExperimentTemplate(
        id="kmeans",
        category="Clustering",
        title="K-Means Clustering",
        summary="Partition TF-IDF vectors into K clusters and inspect top representative terms.",
        filename="exp_kmeans.py",
        requires=("sklearn", "pandas"),
        code_template='''"""K-Means clustering on TF-IDF features."""
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer

K = 3
df = pd.read_csv("{dataset_path}")
texts = df["text"].fillna("").astype(str).tolist()
k = min(K, max(2, len(texts)))

vec = TfidfVectorizer(max_features=1000, stop_words="english")
X = vec.fit_transform(texts)
km = KMeans(n_clusters=k, n_init=10, random_state=42)
df["cluster"] = km.fit_predict(X)

terms = vec.get_feature_names_out()
for c in range(k):
    top = km.cluster_centers_[c].argsort()[::-1][:8]
    print(f"Cluster {c} ({(df['cluster'] == c).sum()} docs): {', '.join(terms[top])}")
df[["text", "cluster"]].head(20)
''',
    ),
    ExperimentTemplate(
        id="dbscan",
        category="Clustering",
        title="DBSCAN Density Clustering",
        summary="Discover arbitrary-shape clusters and outlier documents using cosine distance.",
        filename="exp_dbscan.py",
        requires=("sklearn", "pandas"),
        code_template='''"""DBSCAN clustering on TF-IDF vectors using cosine metric."""
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.feature_extraction.text import TfidfVectorizer

df = pd.read_csv("{dataset_path}")
vec = TfidfVectorizer(max_features=1000, stop_words="english")
X = vec.fit_transform(df["text"].fillna("").astype(str))
df["cluster"] = DBSCAN(eps=0.75, min_samples=2, metric="cosine").fit_predict(X)
print(df["cluster"].value_counts().sort_index())
df[["text", "cluster"]].head(20)
''',
    ),
    ExperimentTemplate(
        id="hierarchical",
        category="Clustering",
        title="Hierarchical Clustering",
        summary="Agglomerative clustering on TF-IDF representations (best for < 1,000 docs).",
        filename="exp_hierarchical.py",
        requires=("sklearn", "pandas"),
        code_template='''"""Agglomerative hierarchical clustering on TF-IDF subset."""
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.feature_extraction.text import TfidfVectorizer

df = pd.read_csv("{dataset_path}").head(300).copy()
vec = TfidfVectorizer(max_features=500, stop_words="english")
X = vec.fit_transform(df["text"].fillna("").astype(str)).toarray()
k = min(3, max(2, len(df)))
df["cluster"] = AgglomerativeClustering(n_clusters=k).fit_predict(X)
print(df["cluster"].value_counts())
df[["text", "cluster"]].head(20)
''',
    ),
    # ── Topic Modelling ─────────────────────────────────────────────────────
    ExperimentTemplate(
        id="nmf",
        category="Topic Modelling",
        title="NMF Topic Modelling",
        summary="Factorize the TF-IDF matrix into interpretable additive topics.",
        filename="exp_nmf_topics.py",
        requires=("sklearn", "pandas"),
        code_template='''"""NMF topic modelling on TF-IDF matrix."""
import pandas as pd
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import TfidfVectorizer

N_TOPICS = 4
df = pd.read_csv("{dataset_path}")
vec = TfidfVectorizer(max_features=1000, stop_words="english")
X = vec.fit_transform(df["text"].fillna("").astype(str))
n_t = min(N_TOPICS, max(1, min(X.shape) - 1))

nmf = NMF(n_components=n_t, random_state=42)
nmf.fit(X)
terms = vec.get_feature_names_out()
pd.DataFrame([
    {"topic": i, "top_terms": ", ".join(terms[c.argsort()[::-1][:10]])}
    for i, c in enumerate(nmf.components_)
])
''',
    ),
    ExperimentTemplate(
        id="lda",
        category="Topic Modelling",
        title="LDA Topic Modelling",
        summary="Latent Dirichlet Allocation over bag-of-words counts.",
        filename="exp_lda_topics.py",
        requires=("sklearn", "pandas"),
        code_template='''"""LDA topic modelling using CountVectorizer."""
import pandas as pd
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer

N_TOPICS = 4
df = pd.read_csv("{dataset_path}")
vec = CountVectorizer(max_features=1000, stop_words="english")
X = vec.fit_transform(df["text"].fillna("").astype(str))
n_t = min(N_TOPICS, max(1, min(X.shape) - 1))

lda = LatentDirichletAllocation(n_components=n_t, random_state=42)
lda.fit(X)
terms = vec.get_feature_names_out()
pd.DataFrame([
    {"topic": i, "top_terms": ", ".join(terms[c.argsort()[::-1][:10]])}
    for i, c in enumerate(lda.components_)
])
''',
    ),
    ExperimentTemplate(
        id="bertopic",
        category="Topic Modelling",
        title="BERTopic",
        summary="Embedding + UMAP + HDBSCAN topic discovery (optional heavy dependency).",
        filename="exp_bertopic.py",
        requires=("bertopic", "pandas"),
        code_template='''"""BERTopic neural topic modelling."""
import pandas as pd
from bertopic import BERTopic

df = pd.read_csv("{dataset_path}")
docs = df["text"].fillna("").astype(str).tolist()
model = BERTopic()
topics, probs = model.fit_transform(docs)
model.get_topic_info().head(15)
''',
    ),
    # ── Sentiment Analysis ──────────────────────────────────────────────────
    ExperimentTemplate(
        id="lexicon_sentiment",
        category="Sentiment Analysis",
        title="Transparent Lexicon Baseline",
        summary="Editable positive/negative word list scoring — zero black boxes.",
        filename="exp_lexicon_sentiment.py",
        requires=("pandas",),
        code_template='''"""Transparent lexicon sentiment baseline — customize word lists below."""
import re
import pandas as pd

POSITIVE = {"good", "great", "excellent", "happy", "love", "amazing", "best", "nice", "fast", "clear", "thanks"}
NEGATIVE = {"bad", "worst", "terrible", "hate", "slow", "poor", "broken", "error", "awful", "sorry", "sad"}

def score(text: str) -> int:
    toks = re.findall(r"[a-z]+", str(text).lower())
    return sum(1 for t in toks if t in POSITIVE) - sum(1 for t in toks if t in NEGATIVE)

df = pd.read_csv("{dataset_path}")
df["sentiment_score"] = df["text"].fillna("").apply(score)
df["sentiment_label"] = df["sentiment_score"].apply(lambda s: "positive" if s > 0 else ("negative" if s < 0 else "neutral"))
print(df["sentiment_label"].value_counts())
df[["text", "sentiment_score", "sentiment_label"]].head(20)
''',
    ),
    ExperimentTemplate(
        id="vader",
        category="Sentiment Analysis",
        title="VADER Sentiment",
        summary="Rule-based social/chat sentiment scorer (requires vaderSentiment).",
        filename="exp_vader_sentiment.py",
        requires=("vaderSentiment", "pandas"),
        code_template='''"""VADER sentiment scoring."""
import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

df = pd.read_csv("{dataset_path}")
sia = SentimentIntensityAnalyzer()
df["compound"] = df["text"].fillna("").astype(str).apply(lambda t: sia.polarity_scores(t)["compound"])
df[["text", "compound"]].head(20)
''',
    ),
    # ── Similarity & Retrieval ──────────────────────────────────────────────
    ExperimentTemplate(
        id="cosine_tfidf_sim",
        category="Similarity & Retrieval",
        title="TF-IDF Cosine Similarity",
        summary="Compute pairwise cosine similarity matrix and retrieve nearest neighbors.",
        filename="exp_tfidf_similarity.py",
        requires=("sklearn", "pandas"),
        code_template='''"""Pairwise TF-IDF cosine similarity matrix."""
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

df = pd.read_csv("{dataset_path}").head(20).copy()
vec = TfidfVectorizer(stop_words="english")
X = vec.fit_transform(df["text"].fillna("").astype(str))
sim = cosine_similarity(X)
pd.DataFrame(sim, index=[f"doc_{i}" for i in range(len(df))], columns=[f"doc_{i}" for i in range(len(df))]).round(3)
''',
    ),
    ExperimentTemplate(
        id="embedding_sim",
        category="Similarity & Retrieval",
        title="Semantic Embedding Retrieval",
        summary="Retrieve semantically similar documents via SentenceTransformer cosine search.",
        filename="exp_embedding_similarity.py",
        requires=("sentence_transformers", "sklearn", "pandas"),
        code_template='''"""Semantic similarity retrieval with SentenceTransformers."""
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

df = pd.read_csv("{dataset_path}").head(50).copy()
texts = df["text"].fillna("").astype(str).tolist()
model = SentenceTransformer("all-MiniLM-L6-v2")
emb = model.encode(texts, show_progress_bar=False)
sim = cosine_similarity([emb[0]], emb)[0]
df["similarity_to_doc_0"] = sim.round(4)
df[["text", "similarity_to_doc_0"]].sort_values("similarity_to_doc_0", ascending=False).head(10)
''',
    ),
)


def list_by_category() -> dict[str, list[ExperimentTemplate]]:
    grouped: dict[str, list[ExperimentTemplate]] = {c: [] for c in CATEGORIES}
    for item in CATALOG:
        grouped.setdefault(item.category, []).append(item)
    return grouped
