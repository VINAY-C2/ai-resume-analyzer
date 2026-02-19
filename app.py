import streamlit as st
import spacy
import re
import pandas as pd
from PyPDF2 import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer


st.markdown("""
<style>

/* ===== GLOBAL BACKGROUND ===== */
.stApp {
    background: radial-gradient(circle at center, #06121f 0%, #020617 70%);
    color: #a5f3fc;
    font-family: "Orbitron", sans-serif;
}

/* GRID LINES */
.stApp::before {
    content: "";
    position: fixed;
    inset: 0;
    background-image:
        linear-gradient(rgba(56,189,248,0.08) 1px, transparent 1px),
        linear-gradient(90deg, rgba(56,189,248,0.08) 1px, transparent 1px);
    background-size: 60px 60px;
    pointer-events: none;
}

/* CENTER SCANNER GLOW */
.hud-center {
    width: 260px;
    height: 260px;
    border-radius: 50%;
    margin: auto;
    position: relative;
    box-shadow: 0 0 80px rgba(56,189,248,0.5),
                inset 0 0 40px rgba(56,189,248,0.3);
    border: 1px solid rgba(56,189,248,0.5);
}

/* ROTATING RING */
.hud-center::before {
    content: "";
    position: absolute;
    inset: -20px;
    border-radius: 50%;
    border: 2px dashed rgba(56,189,248,0.6);
    animation: spin 8s linear infinite;
}

@keyframes spin {
    from { transform: rotate(0deg); }
    to { transform: rotate(360deg); }
}

/* HUD PANELS */
.hud-panel {
    background: rgba(2,6,23,0.7);
    border: 1px solid rgba(56,189,248,0.4);
    padding: 18px;
    border-radius: 12px;
    box-shadow: 0 0 30px rgba(56,189,248,0.2);
}

/* METRIC */
.hud-metric {
    font-size: 34px;
    color: #38bdf8;
    font-weight: 700;
    text-shadow: 0 0 12px rgba(56,189,248,0.8);
}

/* TITLE */
.hud-title {
    text-align: center;
    font-size: 44px;
    font-weight: 800;
    letter-spacing: 3px;
    color: #38bdf8;
    text-shadow: 0 0 20px rgba(56,189,248,0.8);
    margin-bottom: 10px;
}

/* SUB */
.hud-sub {
    text-align: center;
    color: #7dd3fc;
    margin-bottom: 40px;
}

/* SKILL TAG */
.skill-tag {
    display: inline-block;
    border: 1px solid #38bdf8;
    padding: 4px 10px;
    margin: 4px;
    border-radius: 4px;
    font-size: 12px;
    color: #67e8f9;
    background: rgba(56,189,248,0.08);
}

/* GAP TAG */
.gap-tag {
    border-color: #fb7185;
    color: #fda4af;
    background: rgba(244,63,94,0.08);
}

</style>
""", unsafe_allow_html=True)








# ---------------- Load Models ----------------
nlp = spacy.load("en_core_web_sm")
bert_model = SentenceTransformer("all-MiniLM-L6-v2")

# ---------------- Load Skills ----------------
def load_skills():
    with open("skills.txt", "r") as f:
        return [line.strip().lower() for line in f.readlines()]

skills_db = load_skills()

# ---------------- Extract Text ----------------
def extract_text(uploaded_file):
    reader = PdfReader(uploaded_file)
    text = ""
    for page in reader.pages:
        if page.extract_text():
            text += page.extract_text()
    return text.lower()

# ---------------- Skill Extraction ----------------
def extract_skills(text):
    found = set()
    doc = nlp(text)

    for token in doc:
        if token.text in skills_db:
            found.add(token.text)

    for skill in skills_db:
        if skill in text:
            found.add(skill)

    return list(found)

# ---------------- Experience ----------------
def extract_experience(text):
    exp = re.findall(r'\d+\+?\s?years?', text)
    return exp if exp else ["Not mentioned"]

# ---------------- Similarity ----------------
def similarity_tfidf(resume_text, job_text):
    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf = vectorizer.fit_transform([resume_text, job_text])
    score = cosine_similarity(tfidf[0:1], tfidf[1:2])
    return float(score[0][0]) * 100

def similarity_bert(resume_text, job_text):
    emb1 = bert_model.encode([resume_text])
    emb2 = bert_model.encode([job_text])
    score = cosine_similarity(emb1, emb2)
    return float(score[0][0]) * 100

def skill_match(resume_skills, job_skills):
    return len(set(resume_skills) & set(job_skills)) / len(job_skills) * 100

# ---------------- Streamlit UI ----------------
# ================= HUD INTERFACE =================

st.set_page_config(layout="wide")
st.set_page_config(page_title="AI Resume Analyzer", page_icon="📄", layout="wide")

st.title("📄 AI Resume Analyzer")
st.caption("ML + Deep Learning powered resume-job matching")

# ---------- Sidebar ----------
st.sidebar.header("Upload & Job Details")

uploaded_file = st.sidebar.file_uploader("Upload Resume (PDF)", type="pdf")

job_desc = st.sidebar.text_area(
    "Job Description",
    "Looking for Python developer with machine learning, SQL and AWS experience."
)

job_skills_input = st.sidebar.text_input(
    "Job Skills (comma separated)",
    "python, machine learning, sql, aws"
)

method = st.sidebar.radio(
    "Similarity Method",
    ["TF-IDF (Machine Learning)", "Sentence-BERT (Deep Learning)"]
)

# ---------- Main ----------
if uploaded_file:
    resume_text = extract_text(uploaded_file)
    resume_skills = extract_skills(resume_text)
    experience = extract_experience(resume_text)

    job_skills = [s.strip().lower() for s in job_skills_input.split(",")]

    if method == "TF-IDF (Machine Learning)":
        similarity_score = similarity_tfidf(resume_text, job_desc)
    else:
        similarity_score = similarity_bert(resume_text, job_desc)

    match_percent = skill_match(resume_skills, job_skills)
    missing_skills = list(set(job_skills) - set(resume_skills))

    st.subheader("📊 Match Overview")

    col1, col2, col3 = st.columns(3)
    col1.metric("Similarity", f"{similarity_score:.1f}%")
    col2.metric("Skill Match", f"{match_percent:.1f}%")
    col3.metric("Experience", ", ".join(experience))

    st.progress(similarity_score / 100)

    st.divider()

    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("✅ Skills Found")
        if resume_skills:
            st.success(", ".join(resume_skills))
        else:
            st.info("No skills detected")

    with col_right:
        st.subheader("⚠ Missing Skills")
        if missing_skills:
            st.warning(", ".join(missing_skills))
        else:
            st.success("No missing skills 🎉")

    st.divider()

    st.subheader("💡 Suggestions")
    if missing_skills:
        st.write("Consider adding or learning:")
        st.markdown("**" + ", ".join(missing_skills) + "**")
    else:
        st.success("Your resume matches this job well!")

    st.divider()

    report = pd.DataFrame({
        "Resume Skills": pd.Series(resume_skills),
        "Missing Skills": pd.Series(missing_skills)
    })

    st.download_button(
        "📥 Download Analysis Report",
        report.to_csv(index=False),
        "resume_analysis.csv",
        "text/csv"
    )

else:
    st.info("⬅ Upload a resume from the sidebar to begin analysis")






# ---------------- Analysis ----------------
if uploaded_file:
    resume_text = extract_text(uploaded_file)
    resume_skills = extract_skills(resume_text)
    experience = extract_experience(resume_text)

    job_skills = [s.strip().lower() for s in job_skills_input.split(",")]

    if method == "TF-IDF (Machine Learning)":
        similarity_score = similarity_tfidf(resume_text, job_desc)
    else:
        similarity_score = similarity_bert(resume_text, job_desc)

    match_percent = skill_match(resume_skills, job_skills)
    missing_skills = list(set(job_skills) - set(resume_skills))

    col1, col2, col3 = st.columns(3)
    col1.metric("Resume–Job Similarity", f"{similarity_score:.2f}%")
    col2.metric("Skill Match", f"{match_percent:.2f}%")
    col3.metric("Experience", ", ".join(experience))

    st.subheader("Skills Found")
    st.write(resume_skills)

    st.subheader("Missing Skills")
    st.write(missing_skills)

    st.subheader("Suggestions")
    if missing_skills:
        st.write("Consider adding:", ", ".join(missing_skills))
    else:
        st.success("Resume matches job well.")

    report = pd.DataFrame({
        "Resume Skills": pd.Series(resume_skills),
        "Missing Skills": pd.Series(missing_skills)
    })

    st.download_button(
        "Download Analysis Report",
        report.to_csv(index=False),
        "resume_analysis.csv",
        "text/csv"
    )
