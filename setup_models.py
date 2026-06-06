"""
setup_models.py
===============
Jalankan script ini SEKALI setelah clone repository untuk men-generate
model BERTopic dari data yang sudah ada.

Cara penggunaan:
    python setup_models.py

Requirements:
    - Semua dependensi di requirements.txt sudah terinstall
    - File data/processed/final_complaint_analysis.csv sudah ada
"""

import os
import sys
import json
import pandas as pd
from collections import Counter

print("=" * 60)
print("  SmartShopper - Model Setup Script")
print("=" * 60)

# Check data file exists
data_path = "data/processed/final_complaint_analysis.csv"
if not os.path.exists(data_path):
    print(f"\n[ERROR] File tidak ditemukan: {data_path}")
    print("Pastikan Anda sudah menjalankan notebook 01-05 terlebih dahulu.")
    sys.exit(1)

print(f"\n[1/4] Memuat dataset dari {data_path}...")
from src.preprocessing.text_cleaning import clean_topic_text
df = pd.read_csv(data_path)
df["topic_text"] = df["clean_review"].apply(clean_topic_text)
docs = df["topic_text"].dropna().astype(str).tolist()
print(f"      Jumlah dokumen: {len(docs)}")

print("\n[2/4] Memuat SentenceTransformer embedding model...")
from sentence_transformers import SentenceTransformer
embedding_model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")

print("\n[3/4] Training BERTopic model (random_state=42 untuk konsistensi)...")
from umap import UMAP
from hdbscan import HDBSCAN
from bertopic import BERTopic

umap_model = UMAP(n_neighbors=15, n_components=5, min_dist=0.0, metric="cosine", random_state=42)
hdbscan_model = HDBSCAN(min_cluster_size=20, metric="euclidean", cluster_selection_method="eom", prediction_data=True)

topic_model = BERTopic(
    embedding_model=embedding_model,
    umap_model=umap_model,
    hdbscan_model=hdbscan_model,
    min_topic_size=20,
    verbose=True
)

topics, probs = topic_model.fit_transform(docs)
new_topics = topic_model.reduce_outliers(docs, topics)
topic_model.update_topics(docs, new_topics)

print("\n[4/4] Menyimpan model dan topic mapping...")
os.makedirs("models", exist_ok=True)

# Auto-generate topic mapping from original labels
mapping = {}
for topic_id in set(new_topics):
    if topic_id == -1:
        mapping[int(topic_id)] = "General User Dissatisfaction"
        continue
    indices = [i for i, t in enumerate(new_topics) if t == topic_id]
    original_labels = df.iloc[indices]["topic_label"].dropna().tolist()
    if original_labels:
        mapping[int(topic_id)] = Counter(original_labels).most_common(1)[0][0]
    else:
        mapping[int(topic_id)] = "General User Dissatisfaction"

with open("models/topic_mapping.json", "w", encoding="utf-8") as f:
    json.dump(mapping, f, indent=2, ensure_ascii=False)
print("      Saved: models/topic_mapping.json")

topic_model.save("models/bertopic_model", serialization="pickle")
print("      Saved: models/bertopic_model")

print("\n" + "=" * 60)
print("  Setup selesai! Model siap digunakan.")
print("  Jalankan: streamlit run app.py")
print("=" * 60)
