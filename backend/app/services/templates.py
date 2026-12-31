"""Optional editable starter NLP script templates (learning references only)."""
from __future__ import annotations

TEMPLATES: dict[str, str] = {
    "01_dataset_statistics.py": '''"""01 - Basic dataset statistics and length distribution."""
import os
import pandas as pd
import matplotlib.pyplot as plt

# Update this path to match any CSV in data/processed/ or data/filtered/
DATA_FILES = sorted(f for f in os.listdir("data/processed") if f.endswith(".csv"))
if not DATA_FILES:
    raise FileNotFoundError("No processed CSV datasets found. Import a ZIP in Ingestion first.")

dataset_path = f"data/processed/{DATA_FILES[0]}"
df = pd.read_csv(dataset_path)
text_col = "text" if "text" in df.columns else df.columns[0]

df["char_count"] = df[text_col].fillna("").astype(str).str.len()
df["word_count"] = df[text_col].fillna("").astype(str).str.split().str.len()

print(f"Loaded: {dataset_path} ({len(df)} documents)")
print(df[["char_count", "word_count"]].describe().round(2))

fig, ax = plt.subplots(figsize=(8, 4))
df["word_count"].hist(bins=25, ax=ax, color="#38bdf8", edgecolor="#0f1117")
ax.set_title("Document Word Count Distribution")
ax.set_xlabel("Words per Document")
ax.set_ylabel("Count")
plt.tight_layout()
plt.show()
''',
    "02_tokenization.py": '''"""02 - Simple regex tokenization (no external downloads required)."""
import re
from collections import Counter
import pandas as pd

def tokenize(text: str) -> list[str]:
    return re.findall(r"[A-Za-z0-9']+", str(text).lower())

# Replace with your dataset path
if "df" not in globals():
    import os
    files = sorted(f for f in os.listdir("data/processed") if f.endswith(".csv"))
    df = pd.read_csv(f"data/processed/{files[0]}")

text_col = "text" if "text" in df.columns else df.columns[0]
df["tokens"] = df[text_col].fillna("").apply(tokenize)
df["token_count"] = df["tokens"].apply(len)

vocab = Counter(tok for row in df["tokens"] for tok in row)
print(f"Total tokens: {sum(vocab.values()):,} | Unique vocabulary: {len(vocab):,}")
print("Top 15 tokens:", vocab.most_common(15))
df[[text_col, "token_count", "tokens"]].head(10)
''',
    "03_stopword_removal.py": '''"""03 - Stopword removal with an editable stopword set."""
import re
from collections import Counter

STOPWORDS = {
    "the", "and", "a", "an", "to", "of", "in", "is", "it", "for", "on", "that",
    "this", "with", "as", "are", "was", "were", "be", "by", "at", "from", "or",
    "not", "but", "have", "has", "had", "they", "their", "we", "you", "i",
}

def clean_tokens(text: str, stopwords: set[str] = STOPWORDS) -> list[str]:
    tokens = re.findall(r"[a-z]+", str(text).lower())
    return [t for t in tokens if t not in stopwords and len(t) > 1]

sample = "The quick brown fox jumps over the lazy dog and the dog was not amused."
print("Before:", re.findall(r"[a-z]+", sample.lower()))
print("After :", clean_tokens(sample))

if "df" in globals():
    text_col = "text" if "text" in df.columns else df.columns[0]
    df["clean_tokens"] = df[text_col].fillna("").apply(clean_tokens)
    freq = Counter(t for row in df["clean_tokens"] for t in row)
    print("Top 15 non-stopword tokens:", freq.most_common(15))
''',
    "04_stemming_vs_lemmatization.py": '''"""04 - Compare stemming vs rule/NLTK lemmatization."""
import re

words = ["running", "runs", "ran", "studies", "studying", "better", "connected", "connections"]

try:
    from nltk.stem import PorterStemmer
    ps = PorterStemmer()
    stemmed = {w: ps.stem(w) for w in words}
except Exception as exc:
    print(f"PorterStemmer unavailable ({exc}); falling back to suffix trimmer.")
    stemmed = {w: re.sub(r"(ing|ed|es|s)$", "", w) for w in words}

print("Stemming comparison:")
for w, s in stemmed.items():
    print(f"  {w:14s} -> {s}")

print("\\nTip: if NLTK WordNet corpus is downloaded locally, import WordNetLemmatizer to compare.")
''',
    "05_bag_of_words.py": '''"""05 - Bag-of-Words matrix with scikit-learn CountVectorizer."""
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

if "df" not in globals():
    import os
    files = sorted(f for f in os.listdir("data/processed") if f.endswith(".csv"))
    df = pd.read_csv(f"data/processed/{files[0]}")

text_col = "text" if "text" in df.columns else df.columns[0]
texts = df[text_col].fillna("").astype(str).tolist()

vec = CountVectorizer(max_features=30, stop_words="english")
X = vec.fit_transform(texts)
bow_df = pd.DataFrame(X.toarray(), columns=vec.get_feature_names_out())
print(f"BoW shape: {bow_df.shape}")
bow_df.head(10)
''',
    "06_tfidf.py": '''"""06 - TF-IDF vectorization and top weighted terms per corpus."""
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer

if "df" not in globals():
    import os
    files = sorted(f for f in os.listdir("data/processed") if f.endswith(".csv"))
    df = pd.read_csv(f"data/processed/{files[0]}")

text_col = "text" if "text" in df.columns else df.columns[0]
texts = df[text_col].fillna("").astype(str).tolist()

vec = TfidfVectorizer(max_features=500, stop_words="english", ngram_range=(1, 2))
X = vec.fit_transform(texts)
mean_scores = pd.Series(X.mean(axis=0).A1, index=vec.get_feature_names_out()).sort_values(ascending=False)

fig, ax = plt.subplots(figsize=(8, 4))
mean_scores.head(15).sort_values().plot.barh(ax=ax, color="#22d3ee")
ax.set_title("Top 15 Mean TF-IDF Terms")
plt.tight_layout()
plt.show()

mean_scores.head(20).to_frame("mean_tfidf")
''',
    "07_ngram_analysis.py": '''"""07 - Unigram, bigram, and trigram frequency inspection."""
import re
from collections import Counter
import pandas as pd

def ngrams(tokens: list[str], n: int) -> list[str]:
    return [" ".join(tokens[i:i+n]) for i in range(len(tokens) - n + 1)]

if "df" not in globals():
    import os
    files = sorted(f for f in os.listdir("data/processed") if f.endswith(".csv"))
    df = pd.read_csv(f"data/processed/{files[0]}")

text_col = "text" if "text" in df.columns else df.columns[0]
bigrams = Counter()
trigrams = Counter()

for text in df[text_col].fillna("").astype(str):
    toks = re.findall(r"[a-z]+", text.lower())
    bigrams.update(ngrams(toks, 2))
    trigrams.update(ngrams(toks, 3))

print("Top 10 bigrams :", bigrams.most_common(10))
print("Top 10 trigrams:", trigrams.most_common(10))
pd.DataFrame(bigrams.most_common(20), columns=["bigram", "count"])
''',
    "08_word_frequency.py": '''"""08 - Word frequency Zipf plot (Plotly interactive)."""
import re
from collections import Counter
import pandas as pd
import plotly.express as px

if "df" not in globals():
    import os
    files = sorted(f for f in os.listdir("data/processed") if f.endswith(".csv"))
    df = pd.read_csv(f"data/processed/{files[0]}")

text_col = "text" if "text" in df.columns else df.columns[0]
counts = Counter()
for text in df[text_col].fillna("").astype(str):
    counts.update(re.findall(r"[a-z]+", text.lower()))

freq_df = pd.DataFrame(counts.most_common(100), columns=["word", "count"])
freq_df["rank"] = range(1, len(freq_df) + 1)

fig = px.line(freq_df, x="rank", y="count", hover_name="word", log_x=True, log_y=True,
              title="Word Frequency Rank Distribution (Log-Log)")
fig.show()
freq_df.head(20)
''',
    "09_sentiment_analysis.py": '''"""09 - Transparent lexicon-based sentiment baseline (fully editable)."""
import re
import pandas as pd

POSITIVE = {"good", "great", "excellent", "happy", "love", "amazing", "best", "positive", "fast", "clear"}
NEGATIVE = {"bad", "worst", "terrible", "hate", "slow", "poor", "broken", "negative", "error", "awful"}

def lexicon_score(text: str) -> int:
    toks = re.findall(r"[a-z]+", str(text).lower())
    return sum(1 for t in toks if t in POSITIVE) - sum(1 for t in toks if t in NEGATIVE)

if "df" not in globals():
    import os
    files = sorted(f for f in os.listdir("data/processed") if f.endswith(".csv"))
    df = pd.read_csv(f"data/processed/{files[0]}")

text_col = "text" if "text" in df.columns else df.columns[0]
df["sentiment_score"] = df[text_col].fillna("").apply(lexicon_score)
df["sentiment_label"] = df["sentiment_score"].apply(
    lambda s: "positive" if s > 0 else ("negative" if s < 0 else "neutral")
)
print(df["sentiment_label"].value_counts())
df[[text_col, "sentiment_score", "sentiment_label"]].head(15)
''',
    "10_document_similarity.py": '''"""10 - Pairwise cosine similarity on TF-IDF vectors."""
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

if "df" not in globals():
    import os
    files = sorted(f for f in os.listdir("data/processed") if f.endswith(".csv"))
    df = pd.read_csv(f"data/processed/{files[0]}")

text_col = "text" if "text" in df.columns else df.columns[0]
subset = df[text_col].fillna("").astype(str).head(15).tolist()

vec = TfidfVectorizer(stop_words="english")
X = vec.fit_transform(subset)
sim = cosine_similarity(X)
sim_df = pd.DataFrame(sim, index=[f"doc_{i}" for i in range(len(subset))],
                      columns=[f"doc_{i}" for i in range(len(subset))]).round(3)
sim_df
''',
    "11_kmeans_clustering.py": '''"""11 - K-Means document clustering with TF-IDF."""
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer

K = 3

if "df" not in globals():
    import os
    files = sorted(f for f in os.listdir("data/processed") if f.endswith(".csv"))
    df = pd.read_csv(f"data/processed/{files[0]}")

text_col = "text" if "text" in df.columns else df.columns[0]
texts = df[text_col].fillna("").astype(str).tolist()
k = min(K, max(2, len(texts)))

vec = TfidfVectorizer(max_features=1000, stop_words="english")
X = vec.fit_transform(texts)
km = KMeans(n_clusters=k, n_init=10, random_state=42)
df["cluster"] = km.fit_predict(X)

terms = vec.get_feature_names_out()
for c in range(k):
    top_idx = km.cluster_centers_[c].argsort()[::-1][:8]
    print(f"Cluster {c} ({(df['cluster'] == c).sum()} docs): {', '.join(terms[top_idx])}")

df[[text_col, "cluster"]].head(15)
''',
    "12_topic_modelling.py": '''"""12 - NMF topic modeling on TF-IDF features."""
import pandas as pd
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import TfidfVectorizer

N_TOPICS = 4

if "df" not in globals():
    import os
    files = sorted(f for f in os.listdir("data/processed") if f.endswith(".csv"))
    df = pd.read_csv(f"data/processed/{files[0]}")

text_col = "text" if "text" in df.columns else df.columns[0]
texts = df[text_col].fillna("").astype(str).tolist()

vec = TfidfVectorizer(max_features=1000, stop_words="english")
X = vec.fit_transform(texts)
n_topics = min(N_TOPICS, max(1, min(X.shape) - 1))

nmf = NMF(n_components=n_topics, random_state=42)
W = nmf.fit_transform(X)
terms = vec.get_feature_names_out()

topics = []
for idx, comp in enumerate(nmf.components_):
    top_words = [terms[i] for i in comp.argsort()[::-1][:10]]
    topics.append({"topic": idx, "top_terms": ", ".join(top_words)})

pd.DataFrame(topics)
''',
}


def list_templates() -> list[str]:
    return list(TEMPLATES.keys())


def get_template(name: str) -> str:
    if name not in TEMPLATES:
        raise KeyError(f"Unknown template: {name}")
    return TEMPLATES[name]
