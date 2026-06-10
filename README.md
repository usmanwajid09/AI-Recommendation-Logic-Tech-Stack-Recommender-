# Project 3: AI Recommendation Logic (Tech Stack Career Recommender)
DecodeLabs Industrial Training | Project 3

A content-based recommendation system that analyzes a user's skills and recommends the top-3 most aligned career paths (e.g., Data Scientist, DevOps Engineer, Full Stack Developer) using **TF-IDF Vectorization** and **Cosine Similarity**.

## Pipeline Details
1. **Ingestion**: Standardizes user inputs and represents them as skill vectors.
2. **TF-IDF Vectorization**: Represents job descriptions and user profiles as numeric tf-idf weight vectors.
3. **Similarity Calculation**: Uses Cosine Similarity to measure the geometric angle between the user's skill vector and the job profiles.
4. **Ranking & Filtering**: Sorts the matching scores in descending order and returns the top-3 candidates to prevent choice overload.
5. **Cold Start Bypass**: Detects unknown skills and gracefully falls back to trending industry roles.

## Tech Stack
- **Python 3.x**
- **Libraries**: `numpy`, `matplotlib`, `seaborn`

## Visualizations Generated
- `project3_results.png`: Bar charts representing match confidence profiles for various user archetypes, alongside a similarity heatmap of user profiles vs. career options.

## How to Run
```bash
python project3_recommendation.py
```
