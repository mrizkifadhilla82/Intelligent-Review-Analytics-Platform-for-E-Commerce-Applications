"""
Topic Modeling Module
"""

import os
import pandas as pd
from sentence_transformers import SentenceTransformer
from bertopic import BERTopic
from src.modeling.category_mapping import map_category

# =====================================================
# TOPIC LABEL MAPPING
# =====================================================

TOPIC_LABEL_MAPPING = {
    0: "Shipping & Delivery Issues",
    1: "Advertising & Promotional Ads",
    2: "Refund & Balance Issues",
    3: "Free Shipping Promotion Issues",
    4: "App Performance Issues",
    5: "Healthcare Service Issues",
    6: "Voucher & Benefits Issues",
    7: "Cash on Delivery (COD) Issues",
    8: "Application Bugs",
    9: "Account Login Issues",
    10: "Discount & Pricing Promotion Issues",
    11: "Shopping Experience Issues",
    12: "Customer Service Issues",
    13: "Payment Method Issues",
    14: "Application Responsiveness Issues",
    15: "Application Update Issues",
    16: "Account Verification Issues",
    17: "General User Dissatisfaction",
    18: "Product Pricing Issues"
}


# =====================================================
# MODEL INITIALIZATION
# =====================================================

def get_embedding_model(model_name="paraphrase-multilingual-MiniLM-L12-v2"):
    """
    Initialize and return the SentenceTransformer embedding model.
    """
    return SentenceTransformer(model_name)


def get_bertopic_model(embedding_model=None, min_topic_size=20, verbose=True):
    """
    Initialize and return the BERTopic model.
    """
    if embedding_model is None:
        embedding_model = get_embedding_model()

    return BERTopic(
        embedding_model=embedding_model,
        min_topic_size=min_topic_size,
        verbose=verbose
    )


# =====================================================
# OUTLIER REDUCTION
# =====================================================

def reduce_outliers(topic_model, docs, topics, strategy=None):
    """
    Reduce outlier topics (-1) using BERTopic's outlier reduction.
    Returns original topics if no outliers exist or an error occurs.
    """
    try:
        if strategy is None:
            return topic_model.reduce_outliers(docs, topics)
        return topic_model.reduce_outliers(docs, topics, strategy=strategy)
    except ValueError as e:
        if "No outliers to reduce" in str(e):
            return topics
        raise e



# Global variable to store dynamically loaded topic mapping
LOADED_TOPIC_MAPPING = {}


# =====================================================
# LABEL MAPPING HELPERS
# =====================================================

def get_topic_label(topic_id):
    """
    Map a topic ID to its descriptive label.
    Maps -1 or unmapped IDs to 'General User Dissatisfaction'.
    """
    if topic_id == -1:
        return "General User Dissatisfaction"
    
    # Try dynamic loaded mapping first (keys in JSON are loaded as strings)
    if LOADED_TOPIC_MAPPING:
        label = LOADED_TOPIC_MAPPING.get(str(topic_id)) or LOADED_TOPIC_MAPPING.get(topic_id)
        if label:
            return label
            
    return TOPIC_LABEL_MAPPING.get(topic_id, "General User Dissatisfaction")


# =====================================================
# SAVE AND LOAD BERTopic MODEL
# =====================================================

def save_topic_model(topic_model, path, serialization="pickle"):
    """
    Save the trained BERTopic model to a file.
    """
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    try:
        topic_model.save(path, serialization=serialization)
    except Exception:
        topic_model.save(path)


def load_topic_model(path, embedding_model=None):
    """
    Load a trained BERTopic model from a file.
    """
    global LOADED_TOPIC_MAPPING
    # Try to load topic_mapping.json from the same directory
    mapping_path = os.path.join(os.path.dirname(path), "topic_mapping.json")
    if os.path.exists(mapping_path):
        try:
            import json
            with open(mapping_path, "r", encoding="utf-8") as f:
                loaded = json.load(f)
                LOADED_TOPIC_MAPPING = {str(k): v for k, v in loaded.items()}
                print(f"Loaded dynamic topic mapping from {mapping_path}")
        except Exception as e:
            print(f"Failed to load topic mapping from {mapping_path}: {e}")

    if embedding_model is None:
        embedding_model = get_embedding_model()
    return BERTopic.load(path, embedding_model=embedding_model)


# =====================================================
# PIPELINE EXECUTION
# =====================================================

def run_topic_modeling_pipeline(df, text_column="topic_text", min_topic_size=20, verbose=True):
    """
    Run the full topic modeling, outlier reduction, and mapping pipeline on a DataFrame.
    """
    df = df.copy()

    # Extract documents
    docs = df[text_column].dropna().astype(str).tolist()
    if not docs:
        raise ValueError(f"No documents found in column '{text_column}'")

    # Train topic model
    embedding_model = get_embedding_model()
    topic_model = get_bertopic_model(
        embedding_model=embedding_model,
        min_topic_size=min_topic_size,
        verbose=verbose
    )

    topics, probs = topic_model.fit_transform(docs)

    # Reduce outliers
    new_topics = reduce_outliers(topic_model, docs, topics)

    # Assign new topics
    df["topic"] = new_topics

    # Map topic IDs to labels
    df["topic_label"] = df["topic"].apply(get_topic_label)

    # Map topic labels to broad category
    df["complaint_category"] = df["topic_label"].apply(map_category)

    return df, topic_model
