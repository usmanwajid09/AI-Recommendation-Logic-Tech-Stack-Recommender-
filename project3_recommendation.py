"""
============================================================
PROJECT 3: AI Recommendation Logic — Tech Stack Recommender
DecodeLabs Industrial Training Kit | Batch 2026
============================================================
Architecture  : Content-Based Filtering (IPO Model)
Pipeline      : Ingestion → TF-IDF Vectorisation → Cosine Similarity
                → Sorting → Filtering (Top-N)
Key Concepts  : Vector Mapping, Cosine Similarity, Cold Start bypass
Dataset       : raw_skills (embedded — job roles + skill tags)
Input         : Minimum 3 user skills
Output        : Top-3 most aligned career paths
============================================================
"""

import numpy as np
import math
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from collections import defaultdict
import warnings
warnings.filterwarnings("ignore")

print("=" * 60)
print("  PROJECT 3 – AI RECOMMENDATION LOGIC (TECH STACK)")
print("=" * 60)

# ─────────────────────────────────────────────
# DATASET: raw_skills.csv  (embedded)
# Each job role = one "document" of skill tags
# ─────────────────────────────────────────────
JOB_ROLES = {
    "Data Scientist"        : ["python", "machine learning", "sql", "statistics", "data analysis",
                                "pandas", "numpy", "scikit-learn", "jupyter", "visualization"],
    "Machine Learning Engineer": ["python", "machine learning", "tensorflow", "pytorch",
                                   "deep learning", "algorithms", "model deployment", "docker",
                                   "data pipelines", "optimization"],
    "Data Analyst"          : ["sql", "excel", "python", "data analysis", "visualization",
                                "tableau", "power bi", "statistics", "reporting", "dashboards"],
    "Backend Developer"     : ["python", "java", "sql", "apis", "rest", "django", "flask",
                                "databases", "docker", "git"],
    "Frontend Developer"    : ["javascript", "html", "css", "react", "typescript",
                                "ui ux", "git", "responsive design", "nodejs", "web"],
    "Full Stack Developer"  : ["javascript", "python", "html", "css", "react", "nodejs",
                                "sql", "rest", "docker", "git"],
    "DevOps Engineer"       : ["docker", "kubernetes", "aws", "ci cd", "linux", "bash",
                                "automation", "monitoring", "git", "terraform"],
    "Cloud Architect"       : ["aws", "azure", "gcp", "cloud", "kubernetes", "docker",
                                "terraform", "security", "networking", "automation"],
    "Cybersecurity Analyst" : ["security", "networking", "linux", "python", "ethical hacking",
                                "penetration testing", "firewalls", "encryption", "compliance", "siem"],
    "AI Engineer"           : ["python", "machine learning", "deep learning", "nlp",
                                "tensorflow", "pytorch", "algorithms", "data science",
                                "model deployment", "research"],
    "NLP Engineer"          : ["nlp", "python", "transformers", "bert", "text processing",
                                "machine learning", "deep learning", "pytorch", "linguistics",
                                "tokenization"],
    "Computer Vision Engineer": ["computer vision", "python", "deep learning", "opencv",
                                  "convolutional neural networks", "tensorflow", "image processing",
                                  "pytorch", "object detection", "annotation"],
    "Database Administrator": ["sql", "databases", "postgresql", "mysql", "mongodb",
                                 "performance tuning", "backup", "security", "query optimization", "linux"],
    "Systems Analyst"       : ["systems design", "requirements", "uml", "documentation",
                                "sql", "analysis", "communication", "project management",
                                "testing", "agile"],
    "Mobile Developer"      : ["android", "ios", "flutter", "react native", "java",
                                "swift", "kotlin", "mobile ui", "rest", "git"],
}

# ─────────────────────────────────────────────
# STEP 1 – BUILD SHARED VOCABULARY
# ─────────────────────────────────────────────
def build_vocabulary(job_roles: dict) -> list:
    vocab = set()
    for skills in job_roles.values():
        for skill in skills:
            vocab.add(skill.lower())
    return sorted(vocab)

VOCABULARY = build_vocabulary(JOB_ROLES)
VOCAB_INDEX = {word: i for i, word in enumerate(VOCABULARY)}
print(f"\n[INFO] Vocabulary size: {len(VOCABULARY)} unique skills")

# ─────────────────────────────────────────────
# STEP 2 – TF-IDF VECTORISATION
# ─────────────────────────────────────────────
def compute_tf(document: list, vocab_index: dict) -> np.ndarray:
    """Term Frequency: count of term / total terms in document."""
    tf_vec = np.zeros(len(vocab_index))
    for term in document:
        t = term.lower()
        if t in vocab_index:
            tf_vec[vocab_index[t]] += 1
    total = len(document)
    return tf_vec / total if total > 0 else tf_vec

def compute_idf(all_documents: list, vocab_index: dict) -> np.ndarray:
    """Inverse Document Frequency: log(total_docs / docs_with_term)."""
    N = len(all_documents)
    idf_vec = np.zeros(len(vocab_index))
    for term, idx in vocab_index.items():
        docs_with_term = sum(1 for doc in all_documents if term in [t.lower() for t in doc])
        idf_vec[idx] = math.log(N / (docs_with_term + 1))  # +1 smoothing
    return idf_vec

all_docs = list(JOB_ROLES.values())
IDF = compute_idf(all_docs, VOCAB_INDEX)

# Precompute TF-IDF vectors for all job roles
def tfidf_vector(document: list) -> np.ndarray:
    tf = compute_tf(document, VOCAB_INDEX)
    return tf * IDF

JOB_VECTORS = {role: tfidf_vector(skills) for role, skills in JOB_ROLES.items()}
print(f"[INFO] TF-IDF vectors computed for {len(JOB_VECTORS)} job roles")

# ─────────────────────────────────────────────
# STEP 3 – COSINE SIMILARITY (Industry Standard)
# ─────────────────────────────────────────────
def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """
    cos(θ) = (A · B) / (‖A‖ ‖B‖)
    Range: 0 to 1 (since TF-IDF values are non-negative)
    Score 1 = perfect alignment, 0 = no shared characteristics
    """
    dot_product   = np.dot(vec_a, vec_b)
    norm_a        = np.linalg.norm(vec_a)
    norm_b        = np.linalg.norm(vec_b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot_product / (norm_a * norm_b)

# ─────────────────────────────────────────────
# STEP 4 – COLD START BYPASS (Onboarding Survey)
# ─────────────────────────────────────────────
def get_user_profile(user_skills: list) -> np.ndarray:
    """
    Convert user's skill list → TF-IDF vector.
    Cold Start Solution: user provides ≥3 skills (onboarding survey).
    """
    return tfidf_vector(user_skills)

# ─────────────────────────────────────────────
# STEP 5 – 4-STEP RANKING PIPELINE
# ─────────────────────────────────────────────
def recommend(user_skills: list, top_n: int = 3) -> list:
    """
    4-Step Pipeline:
      1. Ingestion  – capture user state (skill vector)
      2. Scoring    – cosine similarity vs all job role vectors
      3. Sorting    – descending by similarity score
      4. Filtering  – return Top-N to prevent choice overload
    """
    if len(user_skills) < 3:
        raise ValueError("Minimum 3 skills required for accurate matching.")

    # Step 1: Ingestion
    user_vec = get_user_profile(user_skills)

    # Cold start guard
    if np.all(user_vec == 0):
        print("[WARNING] Cold Start detected: skills not in vocabulary. "
              "Returning trending fallback.")
        return [("Data Scientist", 0.0), ("AI Engineer", 0.0), ("Backend Developer", 0.0)]

    # Step 2: Scoring
    scores = {}
    for role, role_vec in JOB_VECTORS.items():
        scores[role] = cosine_similarity(user_vec, role_vec)

    # Step 3: Sorting (descending)
    sorted_roles = sorted(scores.items(), key=lambda x: x[1], reverse=True)

    # Step 4: Filtering — Top-N
    return sorted_roles[:top_n]

# ─────────────────────────────────────────────
# DEMO: Multiple User Profiles
# ─────────────────────────────────────────────
demo_profiles = {
    "Data Enthusiast"  : ["python", "machine learning", "statistics", "sql", "data analysis"],
    "Cloud Developer"  : ["aws", "docker", "kubernetes", "automation", "ci cd"],
    "Web Builder"      : ["javascript", "react", "html", "css", "nodejs"],
    "AI Researcher"    : ["deep learning", "pytorch", "nlp", "python", "algorithms"],
    "Security Expert"  : ["security", "linux", "networking", "ethical hacking", "python"],
}

print(f"\n{'='*60}")
print(f"  RECOMMENDATION ENGINE — DEMO RESULTS")
print(f"{'='*60}")

all_results = {}
for profile_name, skills in demo_profiles.items():
    recommendations = recommend(skills)
    all_results[profile_name] = recommendations
    print(f"\n  User: {profile_name}")
    print(f"  Skills: {skills}")
    print(f"  Top-3 Recommended Career Paths:")
    for rank, (role, score) in enumerate(recommendations, 1):
        print(f"    {rank}. {role:35s} | Match Score: {score:.4f} ({score*100:.1f}%)")

# ─────────────────────────────────────────────
# VISUALISATION
# ─────────────────────────────────────────────
fig = plt.figure(figsize=(20, 12))
fig.suptitle("Project 3 – AI Recommendation Logic | Tech Stack Recommender",
             fontsize=16, fontweight='bold')
gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.5, wspace=0.4)

# (a) Bar chart for each user profile
colors_bar = ['#2980b9', '#e74c3c', '#27ae60', '#9b59b6', '#e67e22',
              '#1abc9c', '#f39c12', '#c0392b']

for idx, (profile_name, recommendations) in enumerate(all_results.items()):
    if idx >= 5:
        break
    row, col = divmod(idx, 3)
    ax = fig.add_subplot(gs[row, col])
    roles  = [r[0].replace(" ", "\n") for r in recommendations]
    scores = [r[1] * 100 for r in recommendations]
    bars = ax.bar(roles, scores, color=colors_bar[:3], edgecolor='white', linewidth=1.5)
    ax.set_title(f"{profile_name}", fontsize=11, fontweight='bold')
    ax.set_ylabel("Match Score (%)")
    ax.set_ylim(0, 100)
    for bar, score in zip(bars, scores):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f"{score:.1f}%", ha='center', fontsize=9, fontweight='bold')

# (f) Similarity heatmap for all profiles vs top roles
ax6 = fig.add_subplot(gs[1, 2])
top_roles_all = list(set([r[0] for res in all_results.values() for r in res]))[:8]
profile_names = list(all_results.keys())
heatmap_data  = np.zeros((len(profile_names), len(top_roles_all)))

for i, profile_name in enumerate(profile_names):
    user_vec = get_user_profile(demo_profiles[profile_name])
    for j, role in enumerate(top_roles_all):
        heatmap_data[i, j] = cosine_similarity(user_vec, JOB_VECTORS[role]) * 100

sns.heatmap(heatmap_data, annot=True, fmt=".0f", cmap='YlOrRd',
            xticklabels=[r.replace(" ", "\n") for r in top_roles_all],
            yticklabels=profile_names, ax=ax6, linewidths=0.3,
            annot_kws={"size": 7})
ax6.set_title("Similarity Heatmap\nProfiles vs Roles (%)")
ax6.tick_params(axis='x', labelsize=7)
ax6.tick_params(axis='y', labelsize=8)

plt.savefig("/home/claude/project3_results.png", dpi=150, bbox_inches='tight')
plt.close()
print(f"\n[INFO] Results plot saved → project3_results.png")
print(f"\n[DONE] Project 3 complete.\n")
