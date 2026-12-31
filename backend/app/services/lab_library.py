"""Editable Python script library for Stage 6 Advanced Python Laboratory.

Organized into:
- Major NLP (core linguistics, vectorization, clustering, topic modelling, classification, sentiment)
- Quirky Chat Lab (fun, exploratory conversational scripts)
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class LabScript:
    group: str
    title: str
    filename: str
    description: str
    code: str


LAB_SCRIPTS: tuple[LabScript, ...] = (
    # ── Major NLP ───────────────────────────────────────────────────────────
    LabScript(
        group="Major NLP",
        title="Tokenization & Cleaning Stats",
        filename="01_tokenization_and_cleaning.py",
        description="Compare whitespace vs regex tokenization and inspect token length distribution.",
        code='''"""01 - Tokenization comparison on the active dataset."""
import re
import pandas as pd

df = pd.read_csv("{dataset_path}")
if "record_type" in df.columns:
    df = df[df["record_type"] == "message"].copy()

texts = df["text"].fillna("").astype(str)
df["ws_tokens"] = texts.str.split().str.len()
df["re_tokens"] = texts.apply(lambda t: len(re.findall(r"[A-Za-z0-9']+", t)))
print(f"Records: {len(df):,} | Avg whitespace tokens: {df['ws_tokens'].mean():.2f} | Avg regex tokens: {df['re_tokens'].mean():.2f}")
df[["text", "ws_tokens", "re_tokens"]].head(20)
''',
    ),
    LabScript(
        group="Major NLP",
        title="Stopwords & Vocabulary Richness",
        filename="02_stopwords_and_vocab_richness.py",
        description="Calculate Type-Token Ratio (TTR) and hapax legomena (words occurring exactly once).",
        code='''"""02 - Stopwords, Type-Token Ratio, and Hapax Legomena."""
import re
from collections import Counter
import pandas as pd

STOPWORDS = {
    "the", "and", "a", "an", "to", "of", "in", "is", "it", "for", "on", "that",
    "this", "with", "as", "are", "was", "were", "be", "by", "at", "from", "or",
    "not", "but", "have", "has", "had", "they", "we", "you", "i", "me", "my",
}

df = pd.read_csv("{dataset_path}")
if "record_type" in df.columns:
    df = df[df["record_type"] == "message"].copy()

raw = Counter()
clean = Counter()
for txt in df["text"].fillna("").astype(str):
    for tok in re.findall(r"[a-z]+", txt.lower()):
        raw[tok] += 1
        if tok not in STOPWORDS and len(tok) > 1:
            clean[tok] += 1

hapax = sum(1 for _, c in clean.items() if c == 1)
print(f"Raw tokens: {sum(raw.values()):,} | Unique raw: {len(raw):,} | TTR: {len(raw)/max(1,sum(raw.values())):.4f}")
print(f"Clean tokens: {sum(clean.values()):,} | Unique clean: {len(clean):,} | Hapax legomena: {hapax:,}")
pd.DataFrame(clean.most_common(25), columns=["word", "count"])
''',
    ),
    LabScript(
        group="Major NLP",
        title="Stemming vs Lemmatization",
        filename="03_stemming_vs_lemmatization.py",
        description="Compare PorterStemmer output with WordNetLemmatizer (if WordNet is available locally).",
        code='''"""03 - Stemming vs Lemmatization comparison."""
import re
import pandas as pd
from nltk.stem import PorterStemmer

df = pd.read_csv("{dataset_path}")
if "record_type" in df.columns:
    df = df[df["record_type"] == "message"].copy()

ps = PorterStemmer()
words = sorted({w for t in df["text"].fillna("").head(50) for w in re.findall(r"[a-z]+", str(t).lower()) if len(w) > 3})[:30]
rows = [{"word": w, "stem": ps.stem(w)} for w in words]
try:
    from nltk.stem import WordNetLemmatizer
    lem = WordNetLemmatizer()
    for r in rows:
        r["lemma"] = lem.lemmatize(r["word"])
except Exception:
    print("WordNet corpus not downloaded locally; showing Porter stems only.")

pd.DataFrame(rows)
''',
    ),
    LabScript(
        group="Major NLP",
        title="N-gram Collocations",
        filename="04_ngram_collocations.py",
        description="Extract top unigrams, bigrams, and trigrams with adjustable N.",
        code='''"""04 - N-gram frequency & collocation explorer."""
import re
from collections import Counter
import pandas as pd

N = 2
df = pd.read_csv("{dataset_path}")
if "record_type" in df.columns:
    df = df[df["record_type"] == "message"].copy()

counts = Counter()
for text in df["text"].fillna("").astype(str):
    toks = re.findall(r"[a-z0-9']+", text.lower())
    counts.update(" ".join(toks[i:i+N]) for i in range(len(toks) - N + 1))

print(f"Total {N}-grams: {sum(counts.values()):,} | Unique: {len(counts):,}")
pd.DataFrame(counts.most_common(30), columns=[f"{N}_gram", "count"])
''',
    ),
    LabScript(
        group="Major NLP",
        title="Bag of Words Matrix",
        filename="05_bag_of_words_matrix.py",
        description="Construct a document-term frequency matrix using CountVectorizer.",
        code='''"""05 - Bag of Words (CountVectorizer)."""
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

df = pd.read_csv("{dataset_path}")
if "record_type" in df.columns:
    df = df[df["record_type"] == "message"].copy()

vec = CountVectorizer(max_features=35, stop_words="english")
X = vec.fit_transform(df["text"].fillna("").astype(str))
sparsity = 1.0 - (X.nnz / max(1, X.shape[0] * X.shape[1]))
print(f"BoW shape: {X.shape} | Sparsity: {sparsity:.2%}")
pd.DataFrame(X.toarray(), columns=vec.get_feature_names_out()).head(15)
''',
    ),
    LabScript(
        group="Major NLP",
        title="TF-IDF & Top Weighted Terms",
        filename="06_tfidf_and_top_terms.py",
        description="Compute TF-IDF scores and plot the top 20 weighted terms (Plotly).",
        code='''"""06 - TF-IDF top weighted terms."""
import pandas as pd
import plotly.express as px
from sklearn.feature_extraction.text import TfidfVectorizer

df = pd.read_csv("{dataset_path}")
if "record_type" in df.columns:
    df = df[df["record_type"] == "message"].copy()

vec = TfidfVectorizer(max_features=1000, stop_words="english", ngram_range=(1, 2))
X = vec.fit_transform(df["text"].fillna("").astype(str))
scores = pd.Series(X.mean(axis=0).A1, index=vec.get_feature_names_out()).sort_values(ascending=False).head(20).reset_index()
scores.columns = ["term", "mean_tfidf"]

fig = px.bar(scores.sort_values("mean_tfidf"), x="mean_tfidf", y="term", orientation="h", title="Top 20 Mean TF-IDF Terms")
fig.show()
scores
''',
    ),
    LabScript(
        group="Major NLP",
        title="Document Cosine Similarity",
        filename="07_document_similarity.py",
        description="Pairwise TF-IDF cosine similarity matrix for a sample of documents.",
        code='''"""07 - Pairwise TF-IDF cosine similarity."""
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

df = pd.read_csv("{dataset_path}")
if "record_type" in df.columns:
    df = df[df["record_type"] == "message"].copy()

sub = df["text"].fillna("").astype(str).head(20).tolist()
vec = TfidfVectorizer(stop_words="english")
X = vec.fit_transform(sub)
sim = cosine_similarity(X)
pd.DataFrame(sim, index=[f"d{i}" for i in range(len(sub))], columns=[f"d{i}" for i in range(len(sub))]).round(3)
''',
    ),
    LabScript(
        group="Major NLP",
        title="K-Means Clustering",
        filename="08_kmeans_clustering.py",
        description="Cluster TF-IDF vectors into K topics and inspect top words per cluster.",
        code='''"""08 - K-Means text clustering."""
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer

K = 4
df = pd.read_csv("{dataset_path}")
if "record_type" in df.columns:
    df = df[df["record_type"] == "message"].copy()

vec = TfidfVectorizer(max_features=1000, stop_words="english")
X = vec.fit_transform(df["text"].fillna("").astype(str))
km = KMeans(n_clusters=min(K, max(2, X.shape[0])), n_init=10, random_state=42)
df["cluster"] = km.fit_predict(X)
terms = vec.get_feature_names_out()
for c in range(km.n_clusters):
    top = km.cluster_centers_[c].argsort()[::-1][:8]
    print(f"Cluster {c} ({(df['cluster'] == c).sum()} docs): {', '.join(terms[top])}")
df[["text", "cluster"]].head(20)
''',
    ),
    LabScript(
        group="Major NLP",
        title="DBSCAN Clustering (Cosine)",
        filename="09_dbscan_clustering.py",
        description="Density-based clustering to find natural clusters and outlier messages.",
        code='''"""09 - DBSCAN density clustering on TF-IDF sample."""
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.feature_extraction.text import TfidfVectorizer

df = pd.read_csv("{dataset_path}")
if "record_type" in df.columns:
    df = df[df["record_type"] == "message"].copy()
df = df.head(1500).copy()

vec = TfidfVectorizer(max_features=1000, stop_words="english")
X = vec.fit_transform(df["text"].fillna("").astype(str))
df["cluster"] = DBSCAN(eps=0.75, min_samples=3, metric="cosine").fit_predict(X)
print(df["cluster"].value_counts().head(10))
df[["text", "cluster"]].head(20)
''',
    ),
    LabScript(
        group="Major NLP",
        title="NMF Topic Modelling",
        filename="10_nmf_topic_modelling.py",
        description="Extract interpretable additive topics with Non-Negative Matrix Factorization.",
        code='''"""10 - NMF topic modelling."""
import pandas as pd
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import TfidfVectorizer

N_TOPICS = 5
df = pd.read_csv("{dataset_path}")
if "record_type" in df.columns:
    df = df[df["record_type"] == "message"].copy()

vec = TfidfVectorizer(max_features=1500, stop_words="english")
X = vec.fit_transform(df["text"].fillna("").astype(str))
n_t = min(N_TOPICS, max(1, min(X.shape) - 1))
nmf = NMF(n_components=n_t, random_state=42)
nmf.fit(X)
terms = vec.get_feature_names_out()
pd.DataFrame([{"topic": i, "top_terms": ", ".join(terms[c.argsort()[::-1][:10]])} for i, c in enumerate(nmf.components_)])
''',
    ),
    LabScript(
        group="Major NLP",
        title="LDA Topic Modelling",
        filename="11_lda_topic_modelling.py",
        description="Latent Dirichlet Allocation over bag-of-words term counts.",
        code='''"""11 - LDA topic modelling."""
import pandas as pd
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer

N_TOPICS = 5
df = pd.read_csv("{dataset_path}")
if "record_type" in df.columns:
    df = df[df["record_type"] == "message"].copy()

vec = CountVectorizer(max_features=1200, stop_words="english")
X = vec.fit_transform(df["text"].fillna("").astype(str))
n_t = min(N_TOPICS, max(1, min(X.shape) - 1))
lda = LatentDirichletAllocation(n_components=n_t, random_state=42)
lda.fit(X)
terms = vec.get_feature_names_out()
pd.DataFrame([{"topic": i, "top_terms": ", ".join(terms[c.argsort()[::-1][:10]])} for i, c in enumerate(lda.components_)])
''',
    ),
    LabScript(
        group="Major NLP",
        title="Lexicon Sentiment Over Time",
        filename="12_sentiment_lexicon_timeline.py",
        description="Editable positive/negative lexicon scored across time (Plotly line chart).",
        code='''"""12 - Transparent lexicon sentiment over time."""
import re
import pandas as pd
import plotly.express as px

POS = {"good", "great", "nice", "love", "happy", "best", "thanks", "thank", "awesome", "cool", "glad", "yes"}
NEG = {"bad", "worst", "sad", "sorry", "hate", "no", "tired", "angry", "bored", "ugh", "hurt", "miss"}

def score(t: str) -> int:
    toks = re.findall(r"[a-z]+", str(t).lower())
    return sum(1 for w in toks if w in POS) - sum(1 for w in toks if w in NEG)

df = pd.read_csv("{dataset_path}")
if "record_type" in df.columns:
    df = df[df["record_type"] == "message"].copy()

df["sentiment"] = df["text"].fillna("").apply(score)
df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
daily = df.dropna(subset=["timestamp"]).set_index("timestamp").resample("W")["sentiment"].mean().reset_index()
fig = px.line(daily, x="timestamp", y="sentiment", markers=True, title="Weekly Mean Lexicon Sentiment")
fig.show()
daily.round(3)
''',
    ),
    LabScript(
        group="Major NLP",
        title="Author / Sender Classifier",
        filename="13_author_classification.py",
        description="Train TF-IDF + Logistic Regression to classify sender/label column.",
        code='''"""13 - Authorship / label classification baseline."""
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

TARGET_COL = "sender"  # change to any categorical column
df = pd.read_csv("{dataset_path}")
if "record_type" in df.columns:
    df = df[df["record_type"] == "message"].copy()
if TARGET_COL not in df.columns:
    raise ValueError(f"Column '{TARGET_COL}' not found. Available: {list(df.columns)}")

clean = df[["text", TARGET_COL]].dropna()
clean = clean[clean["text"].astype(str).str.strip().str.len() > 2]
X_tr, X_te, y_tr, y_te = train_test_split(clean["text"].astype(str), clean[TARGET_COL].astype(str), test_size=0.2, random_state=42)
pipe = make_pipeline(TfidfVectorizer(max_features=4000, ngram_range=(1, 2)), LogisticRegression(max_iter=1000))
pipe.fit(X_tr, y_tr)
print(classification_report(y_te, pipe.predict(X_te)))
''',
    ),
    LabScript(
        group="Major NLP",
        title="KWIC Concordance Viewer",
        filename="14_keyword_context_concordance.py",
        description="Inspect every occurrence of a keyword surrounded by N words of context.",
        code='''"""14 - Key Word In Context (KWIC) concordance viewer."""
import re
import pandas as pd

KEYWORD = "okay"
WINDOW = 4

df = pd.read_csv("{dataset_path}")
if "record_type" in df.columns:
    df = df[df["record_type"] == "message"].copy()

rows = []
for _, r in df.iterrows():
    toks = str(r.get("text", "")).split()
    for i, tok in enumerate(toks):
        if re.sub(r"\\W+", "", tok.lower()) == KEYWORD.lower():
            left = " ".join(toks[max(0, i-WINDOW):i])
            right = " ".join(toks[i+1:i+1+WINDOW])
            rows.append({"timestamp": r.get("timestamp"), "sender": r.get("sender"), "left": left, "match": tok, "right": right})

print(f"Found {len(rows)} concordance hits for '{KEYWORD}'")
pd.DataFrame(rows).head(40)
''',
    ),

    # ── Quirky Chat Lab ─────────────────────────────────────────────────────
    LabScript(
        group="Quirky Chat Lab",
        title="Number of 'm' in 'hmm' vs Time",
        filename="q1_hmm_m_count_vs_time.py",
        description="Tracks the length of repeated 'm's in hm/hmm/hmmm/... over timestamps.",
        code='''"""Q1 - Count the number of 'm' in 'hmm' variants against time."""
import re
import pandas as pd
import plotly.express as px

df = pd.read_csv("{dataset_path}")
if "record_type" in df.columns:
    df = df[df["record_type"] == "message"].copy()

rows = []
pat = re.compile(r"\\bh(m+)\\b", re.IGNORECASE)
for _, r in df.iterrows():
    text = str(r.get("text", ""))
    for m in pat.finditer(text):
        rows.append({
            "timestamp": r.get("timestamp"),
            "sender": r.get("sender", "All"),
            "token": m.group(0).lower(),
            "m_count": len(m.group(1)),
        })

hmm_df = pd.DataFrame(rows)
hmm_df["timestamp"] = pd.to_datetime(hmm_df["timestamp"], errors="coerce")
hmm_df = hmm_df.dropna(subset=["timestamp"]).sort_values("timestamp")
print(f"Found {len(hmm_df)} occurrences | avg m = {hmm_df['m_count'].mean():.2f} | max m = {hmm_df['m_count'].max()}")

fig = px.scatter(hmm_df, x="timestamp", y="m_count", color="sender", hover_data=["token"],
                 title="Number of 'm' in 'hmm' vs Time")
fig.show()
hmm_df.set_index("timestamp").resample("W")["m_count"].agg(["count", "mean", "max"]).round(2).reset_index()
''',
    ),
    LabScript(
        group="Quirky Chat Lab",
        title="Double-Texting Streak Detector",
        filename="q2_double_texting_detector.py",
        description="Finds longest consecutive message streaks sent by the same participant.",
        code='''"""Q2 - Double-texting / consecutive message streak detector."""
import pandas as pd

df = pd.read_csv("{dataset_path}")
if "record_type" in df.columns:
    df = df[df["record_type"] == "message"].copy()
if "sender" not in df.columns:
    raise ValueError("Dataset has no sender column.")

streaks = []
cur_s, cur_len, start_ts = None, 0, None
for _, r in df.iterrows():
    s = r["sender"]
    if s == cur_s:
        cur_len += 1
    else:
        if cur_s is not None:
            streaks.append({"sender": cur_s, "streak": cur_len, "start_ts": start_ts})
        cur_s, cur_len, start_ts = s, 1, r.get("timestamp")
if cur_s is not None:
    streaks.append({"sender": cur_s, "streak": cur_len, "start_ts": start_ts})

sdf = pd.DataFrame(streaks).sort_values("streak", ascending=False)
print("Average streak per sender:")
print(sdf.groupby("sender")["streak"].agg(["count", "mean", "max"]).round(2))
sdf.head(15)
''',
    ),
    LabScript(
        group="Quirky Chat Lab",
        title="Laugh Intensity Tracker",
        filename="q3_laugh_intensity_tracker.py",
        description="Tracks haha/hehe/lol/lmao/rofl variants and laugh length over time.",
        code='''"""Q3 - Laugh intensity tracker (haha, hehe, lol, lmao, rofl)."""
import re
import pandas as pd
import plotly.express as px

df = pd.read_csv("{dataset_path}")
if "record_type" in df.columns:
    df = df[df["record_type"] == "message"].copy()

pat = re.compile(r"\\b((?:ha){2,}h?|(?:he){2,}h?|l+o+l+|lm+a+o+|rofl)\\b", re.IGNORECASE)
rows = []
for _, r in df.iterrows():
    for m in pat.finditer(str(r.get("text", ""))):
        tok = m.group(0).lower()
        rows.append({"timestamp": r.get("timestamp"), "sender": r.get("sender", "All"), "token": tok, "length": len(tok)})

ldf = pd.DataFrame(rows)
ldf["timestamp"] = pd.to_datetime(ldf["timestamp"], errors="coerce")
print(f"Found {len(ldf)} laughs | avg len: {ldf['length'].mean():.2f}")
fig = px.scatter(ldf.dropna(subset=["timestamp"]), x="timestamp", y="length", color="sender", hover_data=["token"],
                 title="Laugh Token Length Over Time")
fig.show()
ldf["token"].value_counts().head(20).to_frame("count")
''',
    ),
    LabScript(
        group="Quirky Chat Lab",
        title="Punctuation & CAPS Energy",
        filename="q4_punctuation_energy.py",
        description="Measures !, ?, ..., and ALL-CAPS word rates per participant.",
        code='''"""Q4 - Punctuation (!, ?, ...) and ALL-CAPS energy per participant."""
import re
import pandas as pd

df = pd.read_csv("{dataset_path}")
if "record_type" in df.columns:
    df = df[df["record_type"] == "message"].copy()

txt = df["text"].fillna("").astype(str)
df["exclam"] = txt.str.count(r"!")
df["question"] = txt.str.count(r"\\?")
df["ellipsis"] = txt.str.count(r"\\.\\.\\.")
df["caps_words"] = txt.apply(lambda s: sum(1 for w in re.findall(r"\\b[A-Z]{2,}\\b", s)))

if "sender" in df.columns:
    out = df.groupby("sender")[["exclam", "question", "ellipsis", "caps_words"]].mean().round(3)
    out
else:
    df[["exclam", "question", "ellipsis", "caps_words"]].mean().round(3).to_frame("avg_per_msg")
''',
    ),
    LabScript(
        group="Quirky Chat Lab",
        title="Night Owl vs Early Bird Heatmap",
        filename="q5_night_owl_vs_early_bird.py",
        description="Hour-of-day activity heatmap by participant (Plotly).",
        code='''"""Q5 - Hour-of-day activity heatmap per participant."""
import pandas as pd
import plotly.express as px

df = pd.read_csv("{dataset_path}")
if "record_type" in df.columns:
    df = df[df["record_type"] == "message"].copy()

df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
df = df.dropna(subset=["timestamp"])
df["hour"] = df["timestamp"].dt.hour
if "sender" not in df.columns:
    df["sender"] = "All"

piv = df.pivot_table(index="sender", columns="hour", values="text", aggfunc="count", fill_value=0)
fig = px.imshow(piv, aspect="auto", title="Messages by Hour of Day (0-23) & Participant", labels=dict(x="Hour", y="Sender", color="Messages"))
fig.show()
piv
''',
    ),
    LabScript(
        group="Quirky Chat Lab",
        title="Signature Words per Participant",
        filename="q6_signature_words_per_sender.py",
        description="Log-odds ratio revealing the most distinctive words used by each participant.",
        code='''"""Q6 - Signature / distinctive words per participant (log-odds ratio)."""
import math
import re
from collections import Counter
import pandas as pd

df = pd.read_csv("{dataset_path}")
if "record_type" in df.columns:
    df = df[df["record_type"] == "message"].copy()
if "sender" not in df.columns:
    raise ValueError("Requires a sender column.")

top_senders = df["sender"].value_counts().head(2).index.tolist()
if len(top_senders) < 2:
    raise ValueError("Need at least 2 participants to compare signature words.")

s_a, s_b = top_senders[0], top_senders[1]
ca, cb = Counter(), Counter()
for _, r in df[df["sender"].isin([s_a, s_b])].iterrows():
    toks = re.findall(r"[a-z]{3,}", str(r["text"]).lower())
    (ca if r["sender"] == s_a else cb).update(toks)

ta, tb = sum(ca.values()) + 1, sum(cb.values()) + 1
rows = []
for w in set(ca) | set(cb):
    if ca[w] + cb[w] < 10:
        continue
    score = math.log(((ca[w] + 1) / ta) / ((cb[w] + 1) / tb))
    rows.append({"word": w, f"{s_a}_count": ca[w], f"{s_b}_count": cb[w], "log_odds_a_vs_b": round(score, 3)})

res = pd.DataFrame(rows).sort_values("log_odds_a_vs_b", ascending=False)
print(f"Most distinctive for {s_a}:", res.head(10)["word"].tolist())
print(f"Most distinctive for {s_b}:", res.tail(10)["word"].tolist())
res.head(20)
''',
    ),

    # ── Visualizations & Plots ──────────────────────────────────────────────
    LabScript(
        group="Visualizations & Plots",
        title="Daily Volume + Rolling Avg",
        filename="v1_daily_activity_rolling.py",
        description="Interactive bar + 7-day rolling average trend of messages over time (Plotly).",
        code='''"""V1 - Daily message volume with 7-day rolling average."""
import pandas as pd
import plotly.graph_objects as go

df = pd.read_csv("{dataset_path}")
if "record_type" in df.columns:
    df = df[df["record_type"] == "message"].copy()

df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
daily = df.dropna(subset=["timestamp"]).set_index("timestamp").resample("D").size().rename("count").reset_index()
daily["rolling_7d"] = daily["count"].rolling(7, min_periods=1).mean()

fig = go.Figure()
fig.add_bar(x=daily["timestamp"], y=daily["count"], name="Daily messages", opacity=0.6)
fig.add_scatter(x=daily["timestamp"], y=daily["rolling_7d"], name="7-day avg", mode="lines", line=dict(width=2.5))
fig.update_layout(title="Daily Message Volume & 7-Day Rolling Average", xaxis_title="Date", yaxis_title="Messages")
fig.show()
daily.tail(14)
''',
    ),
    LabScript(
        group="Visualizations & Plots",
        title="Participant Timeline Comparison",
        filename="v2_sender_timeline_comparison.py",
        description="Weekly message counts plotted separately for each participant (Plotly).",
        code='''"""V2 - Weekly messages over time by participant."""
import pandas as pd
import plotly.express as px

df = pd.read_csv("{dataset_path}")
if "record_type" in df.columns:
    df = df[df["record_type"] == "message"].copy()

df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
df = df.dropna(subset=["timestamp"])
if "sender" not in df.columns:
    df["sender"] = "All"

df["week"] = df["timestamp"].dt.to_period("W").dt.start_time
weekly = df.groupby(["week", "sender"]).size().reset_index(name="messages")
fig = px.line(weekly, x="week", y="messages", color="sender", markers=True, title="Weekly Messages by Participant")
fig.show()
weekly.tail(14)
''',
    ),
    LabScript(
        group="Visualizations & Plots",
        title="Message Length Boxplot by Sender",
        filename="v3_message_length_boxplot.py",
        description="Compare word count distributions and outliers across participants (Plotly).",
        code='''"""V3 - Word count distribution boxplot by participant."""
import pandas as pd
import plotly.express as px

df = pd.read_csv("{dataset_path}")
if "record_type" in df.columns:
    df = df[df["record_type"] == "message"].copy()

df["word_count"] = df["text"].fillna("").astype(str).str.split().str.len()
if "sender" not in df.columns:
    df["sender"] = "All"

# Cap extreme outliers for readability (edit cap as needed)
clipped = df[df["word_count"] <= df["word_count"].quantile(0.99)]
fig = px.box(clipped, x="sender", y="word_count", color="sender", points=False,
             title="Word Count Distribution by Participant (up to 99th percentile)")
fig.show()
df.groupby("sender")["word_count"].describe().round(2)
''',
    ),
    LabScript(
        group="Visualizations & Plots",
        title="Weekday × Hour Heatmap",
        filename="v4_weekday_hour_heatmap.py",
        description="2D heatmap showing peak chatting hours for every day of the week (Plotly).",
        code='''"""V4 - Weekday x Hour-of-Day activity heatmap."""
import pandas as pd
import plotly.express as px

df = pd.read_csv("{dataset_path}")
if "record_type" in df.columns:
    df = df[df["record_type"] == "message"].copy()

df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
df = df.dropna(subset=["timestamp"])
order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
df["weekday"] = pd.Categorical(df["timestamp"].dt.day_name(), categories=order, ordered=True)
df["hour"] = df["timestamp"].dt.hour

piv = df.pivot_table(index="weekday", columns="hour", values="text", aggfunc="count", fill_value=0, observed=False)
fig = px.imshow(piv, aspect="auto", title="Activity Heatmap: Weekday vs Hour of Day", labels=dict(x="Hour", y="Weekday", color="Messages"))
fig.show()
piv
''',
    ),
    LabScript(
        group="Visualizations & Plots",
        title="Top Emojis by Participant",
        filename="v5_top_emojis_by_sender.py",
        description="Grouped bar chart comparing the top Unicode emojis per participant.",
        code='''"""V5 - Top Unicode emojis compared by participant."""
import pandas as pd
import plotly.express as px
from collections import Counter
import regex

df = pd.read_csv("{dataset_path}")
if "record_type" in df.columns:
    df = df[df["record_type"] == "message"].copy()
if "sender" not in df.columns:
    df["sender"] = "All"

g_re = regex.compile(r"\\X")
def get_emojis(s):
    if not isinstance(s, str) or s.isascii():
        return []
    return [g for g in g_re.findall(s) if any(0x1F300 <= ord(c) <= 0x1FAFF or 0x2600 <= ord(c) <= 0x27BF for c in g)]

rows = []
for _, r in df.iterrows():
    for em in get_emojis(r.get("text", "")):
        rows.append({"sender": r["sender"], "emoji": em})

edf = pd.DataFrame(rows)
if edf.empty:
    print("No emojis found.")
else:
    top_em = edf["emoji"].value_counts().head(12).index.tolist()
    sub = edf[edf["emoji"].isin(top_em)].groupby(["emoji", "sender"]).size().reset_index(name="count")
    fig = px.bar(sub, x="emoji", y="count", color="sender", barmode="group", title="Top 12 Emojis by Participant")
    fig.show()
    sub.sort_values("count", ascending=False).head(20)
''',
    ),
    LabScript(
        group="Visualizations & Plots",
        title="Response-Time Distribution",
        filename="v6_response_time_histogram.py",
        description="Histogram of cross-participant reply times in minutes (capped at 120 min).",
        code='''"""V6 - Cross-participant response-time distribution (<= 120 min)."""
import pandas as pd
import plotly.express as px

CAP_MIN = 120
df = pd.read_csv("{dataset_path}")
if "record_type" in df.columns:
    df = df[df["record_type"] == "message"].copy()
if "sender" not in df.columns:
    raise ValueError("Requires a sender column.")

df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
df = df.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)

rows = []
for i in range(1, len(df)):
    if df.loc[i, "sender"] != df.loc[i - 1, "sender"]:
        mins = (df.loc[i, "timestamp"] - df.loc[i - 1, "timestamp"]).total_seconds() / 60.0
        if 0 <= mins <= CAP_MIN:
            rows.append({"responder": df.loc[i, "sender"], "minutes": round(mins, 2)})

rdf = pd.DataFrame(rows)
fig = px.histogram(rdf, x="minutes", color="responder", barmode="overlay", nbins=40, opacity=0.65,
                   title=f"Response Time Histogram (<= {CAP_MIN} min)")
fig.show()
rdf.groupby("responder")["minutes"].agg(["count", "median", "mean"]).round(2)
''',
    ),
    LabScript(
        group="Visualizations & Plots",
        title="Word Frequency Zipf Curve (Log-Log)",
        filename="v7_word_zipf_curve.py",
        description="Log-log rank vs frequency plot illustrating Zipf's law on your corpus.",
        code='''"""V7 - Log-log Zipf word frequency curve."""
import re
from collections import Counter
import pandas as pd
import plotly.express as px

df = pd.read_csv("{dataset_path}")
if "record_type" in df.columns:
    df = df[df["record_type"] == "message"].copy()

counts = Counter()
for txt in df["text"].fillna("").astype(str):
    counts.update(re.findall(r"[a-z]+", txt.lower()))

zdf = pd.DataFrame(counts.most_common(500), columns=["word", "frequency"])
zdf["rank"] = range(1, len(zdf) + 1)
fig = px.line(zdf, x="rank", y="frequency", hover_name="word", log_x=True, log_y=True,
              title="Zipf Curve: Word Rank vs Frequency (Log-Log)")
fig.show()
zdf.head(20)
''',
    ),
    LabScript(
        group="Visualizations & Plots",
        title="Cumulative Messages Growth",
        filename="v8_monthly_growth_cumulative.py",
        description="Cumulative message count curve over time per participant (Plotly).",
        code='''"""V8 - Cumulative message growth over time."""
import pandas as pd
import plotly.express as px

df = pd.read_csv("{dataset_path}")
if "record_type" in df.columns:
    df = df[df["record_type"] == "message"].copy()

df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
df = df.dropna(subset=["timestamp"]).sort_values("timestamp")
if "sender" not in df.columns:
    df["sender"] = "All"

df["day"] = df["timestamp"].dt.floor("D")
daily = df.groupby(["day", "sender"]).size().reset_index(name="n")
daily["cumulative"] = daily.groupby("sender")["n"].cumsum()
fig = px.line(daily, x="day", y="cumulative", color="sender", title="Cumulative Message Growth Over Time")
fig.show()
daily.tail(10)
''',
    ),
    LabScript(
        group="Visualizations & Plots",
        title="TF-IDF 2D PCA Scatter",
        filename="v9_tfidf_pca_2d_scatter.py",
        description="Project TF-IDF document vectors to 2D with PCA and color by participant.",
        code='''"""V9 - 2D PCA projection of TF-IDF vectors (sample of 600 messages)."""
import pandas as pd
import plotly.express as px
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

df = pd.read_csv("{dataset_path}")
if "record_type" in df.columns:
    df = df[df["record_type"] == "message"].copy()

sub = df[df["text"].fillna("").astype(str).str.split().str.len() >= 4].head(600).copy()
vec = TfidfVectorizer(max_features=800, stop_words="english")
X = vec.fit_transform(sub["text"].astype(str))
coords = TruncatedSVD(n_components=2, random_state=42).fit_transform(X)
sub["x"], sub["y"] = coords[:, 0], coords[:, 1]
sub["preview"] = sub["text"].astype(str).str[:80]

fig = px.scatter(sub, x="x", y="y", color="sender" if "sender" in sub.columns else None,
                 hover_data=["preview"], opacity=0.75, title="2D LSA/SVD Projection of Messages")
fig.show()
sub[["preview", "x", "y"]].head(10)
''',
    ),
    LabScript(
        group="Visualizations & Plots",
        title="Matplotlib 2×2 Summary Grid",
        filename="v10_matplotlib_summary_grid.py",
        description="Clean 2×2 Matplotlib figure: word lengths, hourly bar, top words, sender split.",
        code='''"""V10 - Matplotlib 2x2 corpus summary dashboard."""
import re
from collections import Counter
import matplotlib.pyplot as plt
import pandas as pd

df = pd.read_csv("{dataset_path}")
if "record_type" in df.columns:
    df = df[df["record_type"] == "message"].copy()

df["word_count"] = df["text"].fillna("").astype(str).str.split().str.len()
df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")

fig, axes = plt.subplots(2, 2, figsize=(11, 7))
fig.suptitle("TextLab Corpus Summary", fontsize=14, fontweight="bold")

# 1. Word count histogram
wc = df["word_count"].clip(upper=df["word_count"].quantile(0.98))
axes[0, 0].hist(wc, bins=25, color="#5b8def", edgecolor="#0e1014")
axes[0, 0].set_title("Word Count per Message (<= 98th pct)")

# 2. Hourly activity
hrs = df["timestamp"].dropna().dt.hour.value_counts().reindex(range(24), fill_value=0).sort_index()
axes[0, 1].bar(hrs.index, hrs.values, color="#34d399")
axes[0, 1].set_title("Messages by Hour of Day")

# 3. Top 10 words
vocab = Counter(w for t in df["text"].fillna("").astype(str) for w in re.findall(r"[a-z]{3,}", t.lower()))
top10 = vocab.most_common(10)[::-1]
axes[1, 0].barh([w for w, _ in top10], [c for _, c in top10], color="#a78bfa")
axes[1, 0].set_title("Top 10 Words (>=3 letters)")

# 4. Messages per sender
if "sender" in df.columns:
    sc = df["sender"].value_counts().head(6)
    axes[1, 1].bar(sc.index.astype(str), sc.values, color="#fbbf24")
    axes[1, 1].set_title("Messages by Participant")
else:
    axes[1, 1].text(0.5, 0.5, "No sender column", ha="center", va="center")

plt.tight_layout()
plt.show()
''',
    ),
)


def grouped_lab_scripts() -> dict[str, list[LabScript]]:
    out: dict[str, list[LabScript]] = {
        "Major NLP": [],
        "Visualizations & Plots": [],
        "Quirky Chat Lab": [],
    }
    for s in LAB_SCRIPTS:
        out.setdefault(s.group, []).append(s)
    return out
