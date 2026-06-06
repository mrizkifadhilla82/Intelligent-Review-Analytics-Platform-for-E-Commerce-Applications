# ==========================================
# IMPORT LIBRARIES
# ==========================================

import os
import streamlit as st
import pandas as pd
import plotly.express as px
import requests
from dotenv import load_dotenv

# Load env variables
load_dotenv()
API_URL = os.getenv("API_URL", "http://localhost:8000")

# ==========================================
# PAGE CONFIG
# ==========================================

st.set_page_config(
    page_title="E-Commerce Customer Intelligence Dashboard",
    page_icon="📊",
    layout="wide"
)

# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.main {
    padding-top: 1rem;
}

.metric-card {
    background-color: #f8f9fa;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #e9ecef;
    text-align: center;
}

.metric-value {
    font-size: 32px;
    font-weight: bold;
}

.metric-label {
    color: gray;
    font-size: 14px;
}

.insight-box {
    background-color: #f8f9fa;
    padding: 20px;
    border-radius: 12px;
    border-left: 5px solid #4CAF50;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# LOAD DATA (STATIC HISTORIS)
# ==========================================

@st.cache_data
def load_static_data():
    reviews_df = pd.read_csv(
        "data/processed/reviews_with_prediction.csv"
    )
    complaints_df = pd.read_csv(
        "data/processed/final_complaint_analysis.csv"
    )
    return reviews_df, complaints_df


# ==========================================
# PAGES DEFINITIONS
# ==========================================

def render_analytics():
    """
    Renders the static Business Analytics Dashboard.
    """
    reviews_df, complaints_df = load_static_data()

    # Load Insights
    try:
        with open(
            "data/processed/business_insights.md",
            "r",
            encoding="utf-8"
        ) as f:
            insight_text = f.read()
    except Exception:
        insight_text = "Insight file not found."

    # Sidebar Filter (specific to analytics)
    st.sidebar.markdown("### 📊 Filter Analytics")
    platforms = sorted(reviews_df["app_name"].dropna().unique())
    selected_platform = st.sidebar.multiselect(
        "Pilih Platform",
        platforms,
        default=platforms,
        key="analytics_platforms"
    )

    reviews_filtered = reviews_df[reviews_df["app_name"].isin(selected_platform)]
    complaints_filtered = complaints_df[complaints_df["app_name"].isin(selected_platform)]

    st.title("📊 E-Commerce Business Analytics Dashboard")
    st.caption("Analisis Ulasan Pelanggan Menggunakan Sentiment Analysis, BERTopic, dan LLM-Based Insight Generation")
    st.divider()

    tab1, tab2, tab3, tab4 = st.tabs([
        "📈 Ringkasan Sentimen",
        "🔍 Analisis Komplain (Topik)",
        "⚖️ Komparasi Platform",
        "🤖 AI Business Insights"
    ])

    # TAB 1: OVERVIEW
    with tab1:
        total_reviews = len(reviews_filtered)
        if total_reviews == 0:
            st.warning("Pilih setidaknya satu platform untuk menampilkan data.")
            return

        positive_reviews = (
            reviews_filtered["sentiment_pred"]
            .str.lower()
            .eq("positive")
            .sum()
        )
        negative_reviews = (
            reviews_filtered["sentiment_pred"]
            .str.lower()
            .eq("negative")
            .sum()
        )
        avg_rating = round(reviews_filtered["rating"].mean(), 2)

        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Ulasan", f"{total_reviews:,}")
        with col2:
            st.metric("Sentimen Positif", f"{positive_reviews:,}")
        with col3:
            st.metric("Sentimen Negatif", f"{negative_reviews:,}")
        with col4:
            st.metric("Rata-rata Rating", avg_rating)

        st.divider()
        col1, col2 = st.columns(2)
        with col1:
            sentiment_counts = (
                reviews_filtered["sentiment_pred"]
                .value_counts()
                .reset_index()
            )
            sentiment_counts.columns = ["Sentiment", "Count"]
            fig = px.pie(
                sentiment_counts,
                names="Sentiment",
                values="Count",
                hole=0.55,
                title="Distribusi Sentimen Ulasan",
                color="Sentiment",
                color_discrete_map={"positive": "#2ca02c", "negative": "#d62728"}
            )
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            fig = px.histogram(
                reviews_filtered,
                x="rating",
                nbins=5,
                title="Distribusi Rating Bintang"
            )
            st.plotly_chart(fig, use_container_width=True)

    # TAB 2: COMPLAINT ANALYSIS
    with tab2:
        if len(complaints_filtered) == 0:
            st.info("Tidak ada komplain terdeteksi untuk pilihan ini.")
            return

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Komplain", len(complaints_filtered))
        with col2:
            st.metric("Kategori Komplain", complaints_filtered["complaint_category"].nunique())
        with col3:
            st.metric("Sub-Topik Spesifik", complaints_filtered["topic_label"].nunique())

        st.divider()

        category_counts = (
            complaints_filtered["complaint_category"]
            .value_counts()
            .reset_index()
        )
        category_counts.columns = ["Category", "Count"]
        fig = px.bar(
            category_counts,
            x="Count",
            y="Category",
            orientation="h",
            title="Distribusi Kategori Komplain Terbesar"
        )
        st.plotly_chart(fig, use_container_width=True)

        topic_counts = (
            complaints_filtered["topic_label"]
            .value_counts()
            .head(15)
            .reset_index()
        )
        topic_counts.columns = ["Topic", "Count"]
        fig = px.bar(
            topic_counts,
            x="Count",
            y="Topic",
            orientation="h",
            title="Top 15 Sub-Topik Komplain Terbanyak"
        )
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Sampel Data Komplain Pelanggan")
        sample_reviews = (
            complaints_filtered[
                [
                    "app_name",
                    "rating",
                    "complaint_category",
                    "review"
                ]
            ]
            .sample(
                min(20, len(complaints_filtered)),
                random_state=1
            )
        )
        st.dataframe(sample_reviews, use_container_width=True)

    # TAB 3: PLATFORM COMPARISON
    with tab3:
        comparison = (
            complaints_filtered
            .groupby(
                [
                    "app_name",
                    "complaint_category"
                ]
            )
            .size()
            .reset_index(name="Count")
        )
        fig = px.bar(
            comparison,
            x="complaint_category",
            y="Count",
            color="app_name",
            barmode="group",
            title="Kategori Komplain: Shopee vs Tokopedia"
        )
        st.plotly_chart(fig, use_container_width=True)

        rating_compare = (
            reviews_filtered
            .groupby("app_name")["rating"]
            .mean()
            .reset_index()
        )
        fig = px.bar(
            rating_compare,
            x="app_name",
            y="rating",
            title="Rata-rata Rating berdasarkan Platform"
        )
        st.plotly_chart(fig, use_container_width=True)

    # TAB 4: AI INSIGHTS
    with tab4:
        st.subheader("LLM-Generated Business Insights")
        st.markdown(insight_text)


def render_realtime_inference():
    """
    Renders the Real-Time Inference tools (Manual & Batch CSV Prediction via API).
    """
    st.title("🔍 Real-Time Inference & Prediksi")
    st.caption("Gunakan Model Sentimen dan Topic Modeling via REST API Backend untuk melakukan klasifikasi baru.")
    st.divider()

    # Check API Health
    api_healthy = False
    try:
        health_resp = requests.get(f"{API_URL}/")
        if health_resp.status_code == 200:
            api_healthy = True
    except Exception:
        pass

    if not api_healthy:
        st.error(f"⚠️ Gagal terhubung ke REST API Backend di {API_URL}. Silakan jalankan backend FastAPI Anda terlebih dahulu di port 8000.")
        st.info("Tip: Jalankan perintah `uvicorn api.main:app --reload` pada terminal proyek Anda.")
        return

    tab_manual, tab_csv = st.tabs(["📝 Input Teks Manual", "📂 Unggah File CSV"])

    # 1. MANUAL INPUT
    with tab_manual:
        st.subheader("Prediksi Ulasan Tunggal")
        st.write("Masukkan ulasan pelanggan secara manual untuk menganalisis sentimen dan topik komplain.")

        review_text = st.text_area("Masukkan teks ulasan:", height=100, placeholder="Contoh: Pengiriman Tokopedia lambat sekali, kurir tidak sopan. Kecewa!")

        if st.button("Prediksi Ulasan", type="primary"):
            if not review_text.strip():
                st.warning("Ulasan tidak boleh kosong.")
            else:
                with st.spinner("Memproses prediksi..."):
                    try:
                        resp = requests.post(f"{API_URL}/predict/pipeline", json={"text": review_text})
                        if resp.status_code == 200:
                            res = resp.json()
                            st.success("Analisis selesai!")

                            col1, col2 = st.columns(2)
                            with col1:
                                st.markdown("### Input & Pembersihan")
                                st.write(f"**Ulasan Asli**: *\"{review_text}\"*")
                                st.write(f"**Teks Hasil Cleaning**: `{res['cleaned_text']}`")

                            with col2:
                                sentiment = res["sentiment"]
                                confidence = res["sentiment_confidence"] * 100

                                if sentiment.lower() == "positive":
                                    st.markdown(f"### Sentimen: <span style='color:green;font-weight:bold;'>POSITIVE</span> ({confidence:.2f}%)", unsafe_allow_html=True)
                                    st.balloons()
                                else:
                                    st.markdown(f"### Sentimen: <span style='color:red;font-weight:bold;'>NEGATIVE</span> ({confidence:.2f}%)", unsafe_allow_html=True)

                                    st.markdown("---")
                                    st.markdown("### Analisis Komplain (BERTopic)")
                                    st.markdown(f"**Topik Komplain**: `{res['topic_label']}` (ID: {res['topic_id']})")
                                    st.markdown(f"**Kategori Utama**: `{res['complaint_category']}`")
                        else:
                            st.error(f"REST API Error: {resp.text}")
                    except Exception as e:
                        st.error(f"Gagal menghubungi REST API: {e}")

    # 2. CSV UPLOAD
    with tab_csv:
        st.subheader("Prediksi Batch via Unggah File CSV")
        st.write("Unggah file CSV berisi data scraping ulasan Anda untuk diproses secara massal secara real-time.")

        uploaded_file = st.file_uploader("Unggah File CSV Ulasan", type=["csv"])

        if uploaded_file is not None:
            df_upload = pd.read_csv(uploaded_file)
            st.success("File CSV berhasil diunggah!")

            st.write("Pratinjau Data Unggahan (5 baris pertama):")
            st.dataframe(df_upload.head(5), use_container_width=True)

            # Let user choose the column containing review text
            columns = df_upload.columns.tolist()
            default_idx = 0
            for i, col in enumerate(columns):
                if col.lower() in ["review", "content", "ulasan", "text", "body"]:
                    default_idx = i
                    break

            selected_col = st.selectbox("Pilih kolom yang berisi teks ulasan pelanggan:", columns, index=default_idx)

            if st.button("Proses Prediksi Batch", type="primary"):
                reviews_list = df_upload[selected_col].dropna().astype(str).tolist()
                if not reviews_list:
                    st.warning("Kolom yang dipilih kosong atau tidak valid.")
                else:
                    with st.spinner(f"Memproses {len(reviews_list)} ulasan melalui REST API backend..."):
                        try:
                            resp = requests.post(f"{API_URL}/predict/batch", json={"reviews": reviews_list})
                            if resp.status_code == 200:
                                st.session_state["batch_results"] = pd.DataFrame(resp.json())
                                # Merge kolom app_name dari upload asli jika ada
                                df_batch = st.session_state["batch_results"]
                                valid_mask = df_upload[selected_col].notna()
                                if "app_name" in df_upload.columns:
                                    app_name_values = df_upload.loc[valid_mask, "app_name"].reset_index(drop=True)
                                    df_batch["app_name"] = app_name_values.values[:len(df_batch)]
                                st.session_state["batch_results"] = df_batch
                                st.session_state.pop("realtime_insight", None)
                            else:
                                st.error(f"Error dari API: {resp.text}")
                        except Exception as e:
                            st.error(f"Gagal memproses batch: {e}")

            if "batch_results" in st.session_state:
                df_results = st.session_state["batch_results"]

                st.success(f"Analisis batch selesai! Berhasil memproses {len(df_results)} ulasan.")
                st.subheader("Hasil Analisis Batch")
                st.dataframe(df_results, use_container_width=True)

                csv_data = df_results.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="📥 Unduh Hasil Prediksi (CSV)",
                    data=csv_data,
                    file_name="hasil_prediksi_scraping_batch.csv",
                    mime="text/csv"
                )

                st.divider()
                st.subheader("Grafik Ringkasan Batch")
                col1, col2 = st.columns(2)
                with col1:
                    sc = df_results["sentiment"].value_counts().reset_index()
                    sc.columns = ["Sentiment", "Count"]
                    fig_pie = px.pie(
                        sc, names="Sentiment", values="Count", hole=0.4,
                        title="Distribusi Sentimen Batch", color="Sentiment",
                        color_discrete_map={"positive": "#2ca02c", "negative": "#d62728"}
                    )
                    st.plotly_chart(fig_pie, use_container_width=True)

                with col2:
                    df_neg = df_results[df_results["sentiment"].str.lower() == "negative"]
                    if not df_neg.empty:
                        cc = df_neg["complaint_category"].value_counts().reset_index()
                        cc.columns = ["Category", "Count"]
                        fig_bar = px.bar(
                            cc, x="Count", y="Category", orientation="h",
                            title="Kategori Komplain Terdeteksi", color="Category"
                        )
                        st.plotly_chart(fig_bar, use_container_width=True)
                    else:
                        st.info("Tidak ada komplain terdeteksi pada batch ini.")

                # Platform Comparison (jika kolom app_name tersedia)
                if "app_name" in df_results.columns and df_results["app_name"].nunique() > 1:
                    st.divider()
                    st.subheader("⚖️ Komparasi Platform")
                    df_neg_plat = df_results[df_results["sentiment"].str.lower() == "negative"]
                    if not df_neg_plat.empty:
                        col_p1, col_p2 = st.columns(2)
                        with col_p1:
                            plat_sent = df_results.groupby(["app_name", "sentiment"]).size().reset_index(name="Count")
                            fig_plat = px.bar(
                                plat_sent, x="app_name", y="Count", color="sentiment",
                                barmode="group", title="Sentimen per Platform",
                                color_discrete_map={"positive": "#2ca02c", "negative": "#d62728"}
                            )
                            st.plotly_chart(fig_plat, use_container_width=True)

                        with col_p2:
                            plat_cat = df_neg_plat.groupby(["app_name", "complaint_category"]).size().reset_index(name="Count")
                            fig_plat_cat = px.bar(
                                plat_cat, x="complaint_category", y="Count", color="app_name",
                                barmode="group", title="Kategori Komplain per Platform"
                            )
                            fig_plat_cat.update_layout(xaxis_tickangle=-30)
                            st.plotly_chart(fig_plat_cat, use_container_width=True)

                df_neg_ai = df_results[df_results["sentiment"].str.lower() == "negative"].copy()
                if not df_neg_ai.empty and "complaint_category" in df_neg_ai.columns:
                    st.divider()
                    st.subheader("🤖 AI Business Insights")
                    st.write("Klik tombol di bawah untuk menghasilkan analisis bisnis otomatis berbasis LLM.")

                    if st.button("✨ Generate AI Business Insight dari Data Ini", type="primary"):
                        with st.spinner("Menghasilkan insight menggunakan LLM (Groq)... Harap tunggu."):
                            try:
                                from src.llm.insight_generator import run_insight_pipeline
                                # Gunakan app_name dari CSV jika ada, fallback ke 'Uploaded Data'
                                if "app_name" not in df_neg_ai.columns:
                                    df_neg_ai["app_name"] = "Uploaded Data"
                                insight_md = run_insight_pipeline(df_neg_ai, output_dir=None)
                                st.session_state["realtime_insight"] = insight_md
                            except Exception as e:
                                st.error(f"Gagal menghasilkan insight: {e}")

                    if "realtime_insight" in st.session_state:
                        st.success("✅ Insight berhasil dihasilkan!")
                        st.markdown(st.session_state["realtime_insight"])
                        st.download_button(
                            label="📥 Unduh AI Insight (Markdown)",
                            data=st.session_state["realtime_insight"],
                            file_name="realtime_ai_insight.md",
                            mime="text/markdown"
                        )


def render_database_history():
    """
    Renders Database History & Management.
    """
    st.title("🗄️ Riwayat Database")
    st.caption("Manajemen database dan audit riwayat seluruh hasil prediksi yang dilakukan di sistem.")
    st.divider()

    # Check API Health
    api_healthy = False
    try:
        health_resp = requests.get(f"{API_URL}/")
        if health_resp.status_code == 200:
            api_healthy = True
    except Exception:
        pass

    if not api_healthy:
        st.error(f"⚠️ Gagal terhubung ke REST API Backend di {API_URL}. Database terintegrasi ke REST API.")
        return

    try:
        # Fetch history via API
        resp = requests.get(f"{API_URL}/history")

        if resp.status_code == 200:
            history_data = resp.json()

            if not history_data:
                st.info("Belum ada riwayat ulasan yang tersimpan di database.")
                return

            df_history = pd.DataFrame(history_data)

            # Stats Metrics
            total_records = len(df_history)
            pos_count = len(df_history[df_history["sentiment"].str.lower() == "positive"])
            neg_count = len(df_history[df_history["sentiment"].str.lower() == "negative"])

            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Total Data di Database", f"{total_records:,}")
            with col2:
                st.metric("Sentimen Positif", f"{pos_count:,}")
            with col3:
                st.metric("Sentimen Negatif (Komplain)", f"{neg_count:,}")

            st.divider()

            st.subheader("Daftar Hasil Prediksi")
            st.dataframe(df_history, use_container_width=True)

            # Database Reset section
            st.divider()
            st.subheader("Bahaya / Reset Database")
            st.warning("Perhatian: Tindakan di bawah ini akan menghapus seluruh data prediksi di database secara permanen.")

            if st.button("🗑️ Hapus Semua Riwayat", type="secondary", help="Hapus seluruh tabel predictions di database"):
                with st.spinner("Menghapus data..."):
                    del_resp = requests.delete(f"{API_URL}/history")
                    if del_resp.status_code == 200:
                        st.success("Database berhasil dikosongkan!")
                        st.rerun()
                    else:
                        st.error(f"Gagal menghapus riwayat: {del_resp.text}")
        else:
            st.error(f"Gagal mengambil riwayat database: {resp.text}")
    except Exception as e:
        st.error(f"Gagal memuat riwayat database: {e}")


# =====================================================
# MAIN ROUTING
# =====================================================

def main():
    st.sidebar.title("🎯 Menu Proyek")
    page = st.sidebar.radio(
        "Pilih Halaman:",
        ["📊 Business Analytics", "🔍 Real-Time Inference", "🗄️ Riwayat Database"]
    )

    if page == "📊 Business Analytics":
        render_analytics()
    elif page == "🔍 Real-Time Inference":
        render_realtime_inference()
    elif page == "🗄️ Riwayat Database":
        render_database_history()


if __name__ == "__main__":
    main()