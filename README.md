# AI Resume Analyzer (Deep Learning & NLP)

An AI-powered resume analysis web application that evaluates how well a candidate’s resume matches a job description using semantic similarity and NLP-based skill extraction, presented through an interactive Streamlit dashboard.

## Features
- Upload resume in PDF format
- Skill extraction using spaCy NLP
- Semantic similarity using Sentence-BERT
- Optional TF-IDF comparison
- Skill-gap detection
- Experience extraction
- Interactive Streamlit UI
- Downloadable analysis report

## Tech Stack
Python, spaCy, Sentence-BERT, Scikit-learn, Streamlit, PyPDF2, Pandas

## Run Locally
pip install -r requirements.txt  
python -m spacy download en_core_web_sm  
streamlit run app.py

## App Preview

![App Demo](screenshots/app_demo.png)

