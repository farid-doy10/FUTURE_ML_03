# FUTURE_ML_03 — Resume / Candidate Screening System (Task 3)

This project implements a practical resume screening workflow using NLP + ML to:
- screen resumes for a target job role
- score and rank candidates
- explain why candidates rank higher
- highlight missing skills for each candidate

It is designed to be simple, explainable, and suitable to show to:
- a recruiter
- an HR manager
- an HR-tech startup

---

## What is included

### Inputs (Datasets)
- `data/Resume.csv`  
  Contains resume text and a labeled `Category` column.
- `data/monster_jobs.csv`  
  Contains real job postings with `job_title` and `job_description`.

### Core outputs (Saved in `outputs/`)
- `job_profile_used.txt`  
  The job profile text created by combining multiple Monster postings for the chosen role keyword.
- `scoring_explanation.txt`  
  A plain-English explanation of how scoring works.
- `ranked_candidates.csv`  
  Candidate ranking with:
  - score breakdown (similarity, skill overlap, must-have coverage)
  - matched skills
  - missing skills (skill gap)
- `top10_candidates_scores.png`  
  A saved plot showing the Top 10 candidates by final score.

---

## How the system works

### Step 1 — Job profile creation
A target role is selected via a keyword (e.g., `data analyst`).  
Multiple relevant Monster job postings are filtered and combined into a single **job profile** text.

### Step 2 — Resume category model (ML component)
A text classifier is trained using resumes and their `Category` labels:
- Vectorization: TF-IDF (1–2 grams)
- Model: Logistic Regression

This model predicts the most likely resume category for the target job profile.
A shortlist step can be applied using this predicted category (if enough candidates exist).

### Step 3 — Skill extraction + skill gap
Skills are extracted from:
- the job profile
- each resume

Extraction uses phrase matching with a curated skill list plus simple alias normalization.
For each candidate:
- `matched_skills = resume_skills ∩ job_skills`
- `missing_skills = job_skills − resume_skills`

### Step 4 — Scoring and ranking
Each resume receives a FINAL SCORE using three signals:

1) **Similarity score** (TF-IDF cosine similarity between resume text and job profile)  
2) **Skill overlap** = matched job skills / total job skills found  
3) **Must-have coverage** (role-specific, when available)

The exact formula and weights are written to:
- `outputs/scoring_explanation.txt`

Ranking is produced by sorting candidates by `final_score` (descending).

---

## How to run

### Option A — Run in Jupyter Notebook (recommended)
Open:
- `notebooks/Task3_Resume_Screening.ipynb`

Run all cells top to bottom.

### Option B — Run from terminal (optional)
If using Jupyter via terminal:
```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
jupyter notebook
