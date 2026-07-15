import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load datasets
resume_df = pd.read_csv("data/raw/Resume.csv")
jobs_df = pd.read_csv("data/raw/postings.csv")

# Use only jobs with descriptions
jobs_df = jobs_df.dropna(subset=["description"])

# Select one sample resume
resume_text = resume_df["Resume_str"].iloc[0]

# Combine job descriptions with the resume
documents = jobs_df["description"].tolist()
documents.append(resume_text)

# Convert text to TF-IDF vectors
vectorizer = TfidfVectorizer(stop_words="english", max_features=5000)
tfidf_matrix = vectorizer.fit_transform(documents)

# Resume vector
resume_vector = tfidf_matrix[-1]

# Job vectors
job_vectors = tfidf_matrix[:-1]

# Calculate similarity
similarity_scores = cosine_similarity(resume_vector, job_vectors).flatten()

# Add similarity score to jobs
jobs_df["Match Score"] = similarity_scores

# Get Top 5 jobs
top_jobs = jobs_df.sort_values(by="Match Score", ascending=False).head(5)

print("\nTop 5 Recommended Jobs\n")

for i, row in enumerate(top_jobs.itertuples(), start=1):
    print(f"{i}. {row.title}")
    print(f"Company : {row.company_name}")
    print(f"Location: {row.location}")
    print(f"Match Score: {row._32:.4f}")  # Match Score column
    print("-" * 60)