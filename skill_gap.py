import pandas as pd

# Load job skills dataset only once
job_skills_df = pd.read_csv("data/raw/job_skills.csv")

# Get unique skills
ALL_SKILLS = (
    job_skills_df["skill_abr"]
    .dropna()
    .astype(str)
    .str.lower()
    .unique()
)


def get_skill_gap(resume_text):

    resume_text = resume_text.lower()

    found_skills = []
    missing_skills = []

    for skill in ALL_SKILLS:

        if skill in resume_text:
            found_skills.append(skill)
        else:
            missing_skills.append(skill)

    return {
        "found": sorted(found_skills),
        "missing": sorted(missing_skills)
    }