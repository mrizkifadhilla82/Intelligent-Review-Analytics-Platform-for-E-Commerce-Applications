"""
Database Manager Module (Supports local SQLite and PostgreSQL/Supabase)
"""

import os
import sqlite3
from dotenv import load_dotenv

# Load env variables
load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")

# Resolve local SQLite database path
_current_dir = os.path.dirname(os.path.abspath(__file__))
SQLITE_DB_PATH = os.path.abspath(os.path.join(_current_dir, "..", "..", "data", "predictions.db"))


def get_connection():
    """
    Get a database connection. Adaptive to SQLite (local) or PostgreSQL (cloud).
    """
    if DATABASE_URL and (DATABASE_URL.startswith("postgres://") or DATABASE_URL.startswith("postgresql://")):
        try:
            import psycopg2
            # Handle standard scheme replacement if needed
            url = DATABASE_URL
            if url.startswith("postgres://"):
                url = url.replace("postgres://", "postgresql://", 1)
            return psycopg2.connect(url), "postgresql"
        except Exception as e:
            print(f"Failed to connect to PostgreSQL cloud database: {e}. Falling back to SQLite.")

    # Ensure directory exists for SQLite
    os.makedirs(os.path.dirname(SQLITE_DB_PATH), exist_ok=True)
    return sqlite3.connect(SQLITE_DB_PATH), "sqlite"


def init_db():
    """
    Initialize database and create predictions table if not exists.
    """
    conn, db_type = get_connection()
    cursor = conn.cursor()

    if db_type == "postgresql":
        create_table_query = """
        CREATE TABLE IF NOT EXISTS predictions (
            id SERIAL PRIMARY KEY,
            review_text TEXT NOT NULL,
            cleaned_text TEXT NOT NULL,
            sentiment VARCHAR(50) NOT NULL,
            confidence REAL NOT NULL,
            topic_id INTEGER,
            topic_label VARCHAR(255),
            complaint_category VARCHAR(255),
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        """
    else:  # sqlite
        create_table_query = """
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            review_text TEXT NOT NULL,
            cleaned_text TEXT NOT NULL,
            sentiment TEXT NOT NULL,
            confidence REAL NOT NULL,
            topic_id INTEGER,
            topic_label TEXT,
            complaint_category TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        """

    try:
        cursor.execute(create_table_query)
        conn.commit()
    except Exception as e:
        print(f"Error initializing database: {e}")
    finally:
        cursor.close()
        conn.close()


def insert_prediction(review_text, cleaned_text, sentiment, confidence, topic_id=None, topic_label=None, complaint_category=None):
    """
    Insert a prediction record into the database.
    """
    conn, db_type = get_connection()
    cursor = conn.cursor()

    if db_type == "postgresql":
        query = """
        INSERT INTO predictions (review_text, cleaned_text, sentiment, confidence, topic_id, topic_label, complaint_category)
        VALUES (%s, %s, %s, %s, %s, %s, %s);
        """
    else:  # sqlite
        query = """
        INSERT INTO predictions (review_text, cleaned_text, sentiment, confidence, topic_id, topic_label, complaint_category)
        VALUES (?, ?, ?, ?, ?, ?, ?);
        """

    try:
        cursor.execute(
            query,
            (review_text, cleaned_text, sentiment, float(confidence),
             int(topic_id) if topic_id is not None else None,
             topic_label, complaint_category)
        )
        conn.commit()
    except Exception as e:
        print(f"Error inserting prediction: {e}")
    finally:
        cursor.close()
        conn.close()


def get_predictions_history():
    """
    Retrieve all prediction history as a pandas DataFrame.
    """
    import pandas as pd
    conn, db_type = get_connection()

    query = "SELECT id, review_text, cleaned_text, sentiment, confidence, topic_id, topic_label, complaint_category, created_at FROM predictions ORDER BY created_at DESC;"

    try:
        df = pd.read_sql_query(query, conn)
        # Replace NaN with None so JSON serialization works correctly
        df = df.where(pd.notnull(df), other=None)
        return df
    except Exception as e:
        print(f"Error reading prediction history: {e}")
        # Return empty dataframe with correct columns
        return pd.DataFrame(columns=[
            "id", "review_text", "cleaned_text", "sentiment",
            "confidence", "topic_id", "topic_label", "complaint_category", "created_at"
        ])
    finally:
        conn.close()


def clear_predictions_history():
    """
    Clear all records from the predictions table.
    """
    conn, db_type = get_connection()
    cursor = conn.cursor()

    try:
        cursor.execute("DELETE FROM predictions;")
        conn.commit()
    except Exception as e:
        print(f"Error clearing history: {e}")
    finally:
        cursor.close()
        conn.close()


# Initialize database
init_db()
