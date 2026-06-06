"""
Text Cleaning Utilities
"""

import re

from Sastrawi.StopWordRemover.StopWordRemoverFactory import (
    StopWordRemoverFactory
)


# =====================================================
# STOPWORDS
# =====================================================

factory = StopWordRemoverFactory()

stopwords = factory.get_stop_words()


# =====================================================
# BASIC CLEANING
# =====================================================

def clean_text(text):

    text = str(text).lower()

    # remove url
    text = re.sub(
        r'http\S+',
        '',
        text
    )

    # remove mention
    text = re.sub(
        r'@\w+',
        '',
        text
    )

    # remove hashtag
    text = re.sub(
        r'#\w+',
        '',
        text
    )

    # remove numbers
    text = re.sub(
        r'\d+',
        '',
        text
    )

    # remove punctuation
    text = re.sub(
        r'[^\w\s]',
        '',
        text
    )

    # remove extra spaces
    text = re.sub(
        r'\s+',
        ' ',
        text
    ).strip()

    return text


# =====================================================
# STOPWORD REMOVAL
# =====================================================

def remove_stopwords(text):

    words = text.split()

    filtered_words = [
        word
        for word in words
        if word not in stopwords
    ]

    return " ".join(filtered_words)


# =====================================================
# BERTopic EXTRA CLEANING
# =====================================================

def clean_topic_text(text):

    custom_stopwords = [
        "ga",
        "gak",
        "gk",
        "nya",
        "aja",
        "nih",
        "sih",
        "dong",
        "yg",
        "udah",
        "sudah",
        "di"
    ]

    words = str(text).split()

    words = [
        word
        for word in words
        if word not in custom_stopwords
    ]

    return " ".join(words)


# =====================================================
# PIPELINE
# =====================================================

def prepare_reviews(df):

    df = df.copy()

    # review length
    df["review_length"] = (
        df["review"]
        .astype(str)
        .apply(len)
    )

    # remove short reviews
    df = df[
        df["review_length"] > 5
    ]

    # clean review
    df["clean_review"] = (
        df["review"]
        .apply(clean_text)
    )

    # remove empty
    df = df[
        df["clean_review"]
        .str.strip() != ""
    ]

    # processed review
    df["processed_review"] = (
        df["clean_review"]
        .apply(remove_stopwords)
    )

    # remove empty
    df = df[
        df["processed_review"]
        .str.strip() != ""
    ]

    # topic text
    df["topic_text"] = (
        df["processed_review"]
        .apply(clean_topic_text)
    )

    return df