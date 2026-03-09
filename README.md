# 🔍 Candidate Recommender

A hybrid recommendation system that matches candidates to job descriptions
using TF-IDF, Sentence Transformers and Skill Matching.

## ⚙️ Setup
```bash
# Clone repo
git clone https://github.com/swatidhavala/candidate-recommender.git
cd candidate-recommender

# Create virtual environment
python -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
python -m spacy download en_core_web_md

# Download dataset
kaggle datasets download -d gauravduttakiit/resume-dataset -p ./data --unzip

# Generate artifacts (run notebook first)
jupyter notebook notebooks/candidate_recommender.ipynb

# Run app
streamlit run app.py
```

## 🛠️ Built With
Python · Streamlit · Sentence Transformers · scikit-learn · spaCy