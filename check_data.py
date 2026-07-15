import pandas as pd

print("Loading Resume Dataset...")
resume_df = pd.read_csv("data/raw/Resume.csv")

print("Loading Job Postings...")
postings_df = pd.read_csv("data/raw/postings.csv")

print("Loading Companies...")
companies_df = pd.read_csv("data/raw/companies.csv")

print("Loading Job Skills...")
job_skills_df = pd.read_csv("data/raw/job_skills.csv")

print("\n✅ All datasets loaded successfully!\n")

print("Resume Dataset Shape:", resume_df.shape)
print("Postings Dataset Shape:", postings_df.shape)
print("Companies Dataset Shape:", companies_df.shape)
print("Job Skills Dataset Shape:", job_skills_df.shape)

print("\nResume Dataset Columns:")
print(resume_df.columns.tolist())

print("\nPostings Dataset Columns:")
print(postings_df.columns.tolist())