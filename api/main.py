"""
E-Commerce Customer Intelligence API
"""

import os
import sys
from typing import List, Optional
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

# Add workspace root to sys.path so we can import src modules
_current_dir = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(_current_dir, ".."))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

from src.preprocessing.text_cleaning import clean_text, clean_topic_text
from src.modeling.sentiment import predict_sentiment
from src.modeling.topic_modeling import load_topic_model, get_topic_label
from src.modeling.category_mapping import map_category
from src.database.db_manager import insert_prediction, get_predictions_history, clear_predictions_history

# Initialize FastAPI app
app = FastAPI(
    title="E-Commerce Customer Intelligence API",
    description="API for Sentiment Analysis, Topic Modeling, and business insights from customer reviews.",
    version="1.0.0"
)

# Load the BERTopic model at startup
MODEL_PATH = os.path.join(ROOT_DIR, "models", "bertopic_model")
topic_model = None


@app.on_event("startup")
def load_models():
    global topic_model
    if os.path.exists(MODEL_PATH):
        try:
            topic_model = load_topic_model(MODEL_PATH)
            print("BERTopic model loaded successfully!")
        except Exception as e:
            print(f"Error loading BERTopic model: {e}")
    else:
        print(f"Warning: BERTopic model not found at {MODEL_PATH}. Topic prediction will not be available until a model is saved.")


# =====================================================
# REQUEST & RESPONSE SCHEMAS
# =====================================================

class ReviewInput(BaseModel):
    text: str


class BatchReviewInput(BaseModel):
    reviews: List[str]


class SentimentResponse(BaseModel):
    text: str
    cleaned_text: str
    sentiment: str
    confidence: float


class TopicResponse(BaseModel):
    text: str
    topic_id: int
    topic_label: str
    complaint_category: str


class PipelineResponse(BaseModel):
    text: str
    cleaned_text: str
    sentiment: str
    sentiment_confidence: float
    topic_id: Optional[int] = None
    topic_label: Optional[str] = None
    complaint_category: Optional[str] = None


# =====================================================
# ENDPOINTS
# =====================================================

@app.get("/")
def read_root():
    """
    Root endpoint showing the status of the API.
    """
    return {
        "status": "healthy",
        "message": "E-Commerce Customer Intelligence API is running",
        "bertopic_model_loaded": topic_model is not None
    }


@app.get("/history")
def get_history():
    """
    Get prediction history from database.
    """
    try:
        df = get_predictions_history()
        if df.empty:
            return []
        # Use pandas to_json to safely handle NaN -> null, then parse back
        import json as _json
        return _json.loads(df.to_json(orient="records", force_ascii=False))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to fetch history: {e}")


@app.delete("/history")
def clear_history():
    """
    Clear prediction history in database.
    """
    try:
        clear_predictions_history()
        return {"status": "success", "message": "Prediction history cleared successfully."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to clear history: {e}")


@app.post("/predict/sentiment", response_model=SentimentResponse)
def get_sentiment(input_data: ReviewInput):
    """
    Predict sentiment (positive/negative) for a single review.
    """
    if not input_data.text or not input_data.text.strip():
        raise HTTPException(status_code=400, detail="Review text cannot be empty.")

    cleaned = clean_text(input_data.text)
    result = predict_sentiment(cleaned)

    # Save to database
    try:
        insert_prediction(
            review_text=input_data.text,
            cleaned_text=cleaned,
            sentiment=result["label"],
            confidence=result["confidence"]
        )
    except Exception as e:
        print(f"Error saving sentiment to database: {e}")

    return SentimentResponse(
        text=input_data.text,
        cleaned_text=cleaned,
        sentiment=result["label"],
        confidence=result["confidence"]
    )


@app.post("/predict/topic", response_model=TopicResponse)
def get_topic(input_data: ReviewInput):
    """
    Predict complaint topic and category for a single review.
    """
    global topic_model
    if topic_model is None:
        raise HTTPException(
            status_code=503,
            detail="Topic modeling model is not available. Please ensure the model was trained and saved to models/bertopic_model."
        )

    if not input_data.text or not input_data.text.strip():
        raise HTTPException(status_code=400, detail="Review text cannot be empty.")

    cleaned = clean_text(input_data.text)
    topic_text = clean_topic_text(cleaned)

    if not topic_text.strip():
        # Handle empty text fallback
        topic_id = -1
        topic_label = "General User Dissatisfaction"
        category = "General Feedback"
    else:
        try:
            topics, _ = topic_model.transform([topic_text])
            topic_id = int(topics[0])
            topic_label = get_topic_label(topic_id)
            category = map_category(topic_label)
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Topic prediction failed: {str(e)}")

    # Save to database
    try:
        insert_prediction(
            review_text=input_data.text,
            cleaned_text=cleaned,
            sentiment="negative",
            confidence=1.0,
            topic_id=topic_id,
            topic_label=topic_label,
            complaint_category=category
        )
    except Exception as e:
        print(f"Error saving topic to database: {e}")

    return TopicResponse(
        text=input_data.text,
        topic_id=topic_id,
        topic_label=topic_label,
        complaint_category=category
    )


@app.post("/predict/pipeline", response_model=PipelineResponse)
def run_pipeline(input_data: ReviewInput):
    """
    Run the full inference pipeline (Sentiment + Topic Modeling for negative reviews) on a single review.
    """
    if not input_data.text or not input_data.text.strip():
        raise HTTPException(status_code=400, detail="Review text cannot be empty.")

    # 1. Clean & Sentiment Prediction
    cleaned = clean_text(input_data.text)
    sentiment_result = predict_sentiment(cleaned)
    sentiment_label = sentiment_result["label"]
    sentiment_conf = sentiment_result["confidence"]

    # 2. Topic modeling if sentiment is negative
    topic_id = None
    topic_label = None
    category = None

    if sentiment_label.lower() == "negative":
        if topic_model is not None:
            topic_text = clean_topic_text(cleaned)
            if topic_text.strip():
                try:
                    topics, _ = topic_model.transform([topic_text])
                    topic_id = int(topics[0])
                    topic_label = get_topic_label(topic_id)
                    category = map_category(topic_label)
                except Exception as e:
                    print(f"Error predicting topic in pipeline: {e}")
                    topic_id = -1
                    topic_label = get_topic_label(-1)
                    category = map_category(topic_label)
            else:
                topic_id = -1
                topic_label = get_topic_label(-1)
                category = map_category(topic_label)
        else:
            # Topic model not loaded
            topic_id = -1
            topic_label = get_topic_label(-1)
            category = map_category(topic_label)

    # Save to database
    try:
        insert_prediction(
            review_text=input_data.text,
            cleaned_text=cleaned,
            sentiment=sentiment_label,
            confidence=sentiment_conf,
            topic_id=topic_id,
            topic_label=topic_label,
            complaint_category=category
        )
    except Exception as e:
        print(f"Error saving pipeline prediction to database: {e}")

    return PipelineResponse(
        text=input_data.text,
        cleaned_text=cleaned,
        sentiment=sentiment_label,
        sentiment_confidence=sentiment_conf,
        topic_id=topic_id,
        topic_label=topic_label,
        complaint_category=category
    )


@app.post("/predict/batch", response_model=List[PipelineResponse])
def run_batch_pipeline(input_data: BatchReviewInput):
    """
    Run the full inference pipeline on a batch of reviews.
    """
    results = []

    # Pre-filter reviews to check validity
    valid_reviews = [t for t in input_data.reviews if t and t.strip()]
    if not valid_reviews:
        return []

    # Process each review
    for text in valid_reviews:
        try:
            # 1. Clean & Sentiment
            cleaned = clean_text(text)
            sentiment_result = predict_sentiment(cleaned)
            sentiment_label = sentiment_result["label"]
            sentiment_conf = sentiment_result["confidence"]

            topic_id = None
            topic_label = None
            category = None

            # 2. Topic if negative
            if sentiment_label.lower() == "negative":
                if topic_model is not None:
                    topic_text = clean_topic_text(cleaned)
                    if topic_text.strip():
                        topics, _ = topic_model.transform([topic_text])
                        topic_id = int(topics[0])
                        topic_label = get_topic_label(topic_id)
                        category = map_category(topic_label)
                    else:
                        topic_id = -1
                        topic_label = get_topic_label(-1)
                        category = map_category(topic_label)
                else:
                    topic_id = -1
                    topic_label = get_topic_label(-1)
                    category = map_category(topic_label)

            # Save to database
            try:
                insert_prediction(
                    review_text=text,
                    cleaned_text=cleaned,
                    sentiment=sentiment_label,
                    confidence=sentiment_conf,
                    topic_id=topic_id,
                    topic_label=topic_label,
                    complaint_category=category
                )
            except Exception as e:
                print(f"Error saving batch prediction to database: {e}")

            results.append(PipelineResponse(
                text=text,
                cleaned_text=cleaned,
                sentiment=sentiment_label,
                sentiment_confidence=sentiment_conf,
                topic_id=topic_id,
                topic_label=topic_label,
                complaint_category=category
            ))
        except Exception as e:
            print(f"Error in batch pipeline for text '{text}': {e}")

    return results


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
