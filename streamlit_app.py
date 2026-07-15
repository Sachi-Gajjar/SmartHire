import streamlit as st
import pandas as pd
import joblib
import tempfile
import os

from sklearn.metrics.pairwise import cosine_similarity
from src.parsing.resume_parser import extract_text

# -------------------------------
# Page Configuration
# -------------------------------
st.set_page_config(
    page_title="SmartHire",
    page_icon="💼",
    layout="wide"
)

# -------------------------------
# Load Model (Only Once)
# -------------------------------
@st.cache_resource
def load_model():
    model = joblib.load("models/classifier.pkl")
    vectorizer = joblib.load("models/tfidf_vectorizer.pkl")
    return model, vectorizer

model, vectorizer = load_model()

# -------------------------------
# Load Job Dataset (Only Once)
# -------------------------------
@st.cache_data
def load_jobs():
    jobs = pd.read_csv("data/raw/postings.csv")

    jobs = jobs.dropna(subset=["description"])

    # Use only first 1000 jobs for fast execution
    jobs = jobs.head(1000)

    return jobs

jobs_df = load_jobs()

# -------------------------------
# Create Job Vectors (Only Once)
# -------------------------------
@st.cache_resource
def create_job_vectors():
    return vectorizer.transform(jobs_df["description"])

job_vectors = create_job_vectors()

# -------------------------------
# UI
# -------------------------------
st.title("💼 SmartHire")
st.subheader("AI Resume Screening & Job Recommendation System")

st.markdown("### Upload Resume")

uploaded_file = st.file_uploader(
    "Upload Resume (PDF, DOCX or TXT)",
    type=["pdf", "docx", "txt"]
)

resume_text = ""

if uploaded_file is not None:

    suffix = os.path.splitext(uploaded_file.name)[1]

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:

        tmp.write(uploaded_file.getbuffer())

        temp_path = tmp.name

    resume_text = extract_text(temp_path)

    os.remove(temp_path)

    st.success("✅ Resume uploaded successfully!")

    with st.expander("Preview Resume"):

        st.write(resume_text[:2500])

st.markdown("---")

resume_text = st.text_area(
    "Or Paste Resume Text",
    value=resume_text,
    height=300
)

# -------------------------------
# Analyze Button
# -------------------------------
if st.button("Analyze Resume"):

    if resume_text.strip() == "":
        st.warning("Please paste your resume first.")
        st.stop()

    with st.spinner("Analyzing Resume..."):

        # Resume Vector
        resume_vector = vectorizer.transform([resume_text])

        # Resume Category
        category = model.predict(resume_vector)[0]

        # Similarity
        similarity = cosine_similarity(
            resume_vector,
            job_vectors
        ).flatten()

        jobs_df["Match Score"] = similarity

        top_jobs = jobs_df.sort_values(
            by="Match Score",
            ascending=False
        ).head(5)

    st.success(f"Predicted Resume Category: {category}")

    st.subheader("Top 5 Recommended Jobs")

    for _, row in top_jobs.iterrows():

        st.markdown(f"### {row['title']}")

        st.write("**Company:**", row["company_name"])
        st.write("**Location:**", row["location"])
        st.write("**Match Score:**", f"{row['Match Score']*100:.2f}%")

        st.markdown("---")