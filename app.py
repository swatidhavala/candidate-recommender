import os
import pickle
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
import warnings
import streamlit as st
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
#  PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Candidate Recommender",
    page_icon="🔍",
    layout="wide"
)

# ─────────────────────────────────────────────
#  LOAD ARTIFACTS
# ─────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_artifacts():
    with open('./data/artifacts.pkl', 'rb') as f:
        artifacts = pickle.load(f)
    return artifacts

with st.spinner('⚙️ Loading models and data...'):
    artifacts  = load_artifacts()
    tfidf      = artifacts['tfidf']
    tfidf_matrix = artifacts['tfidf_matrix']
    embeddings = artifacts['embeddings']
    embedder   = artifacts['embedder']
    df         = artifacts['df']
    SKILLS     = artifacts['SKILLS']

# ─────────────────────────────────────────────
#  HELPER FUNCTIONS
# ─────────────────────────────────────────────
from sklearn.metrics.pairwise import cosine_similarity

stop_words = set([
    'i', 'me', 'my', 'myself', 'we', 'our', 'ours', 'ourselves', 'you',
    'your', 'yours', 'yourself', 'he', 'him', 'his', 'himself', 'she',
    'her', 'hers', 'herself', 'it', 'its', 'itself', 'they', 'them',
    'their', 'theirs', 'themselves', 'what', 'which', 'who', 'whom',
    'this', 'that', 'these', 'those', 'am', 'is', 'are', 'was', 'were',
    'be', 'been', 'being', 'have', 'has', 'had', 'having', 'do', 'does',
    'did', 'doing', 'a', 'an', 'the', 'and', 'but', 'if', 'or', 'because',
    'as', 'until', 'while', 'of', 'at', 'by', 'for', 'with', 'about',
    'against', 'between', 'into', 'through', 'during', 'before', 'after',
    'above', 'below', 'to', 'from', 'up', 'down', 'in', 'out', 'on',
    'off', 'over', 'under', 'again', 'further', 'then', 'once', 'here',
    'there', 'when', 'where', 'why', 'how', 'all', 'both', 'each', 'few',
    'more', 'most', 'other', 'some', 'such', 'no', 'nor', 'not', 'only',
    'own', 'same', 'so', 'than', 'too', 'very', 's', 't', 'can', 'will',
    'just', 'don', 'should', 'now', 'd', 'll', 'm', 'o', 're', 've', 'y',
])

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    tokens = text.split()
    tokens = [t for t in tokens if t not in stop_words and len(t) > 2]
    return ' '.join(tokens)

def skill_match_score(job_description, candidate_skills):
    jd_lower  = job_description.lower()
    jd_skills = [skill for skill in SKILLS if skill in jd_lower]
    if len(jd_skills) == 0:
        return 0.0
    matched = set(jd_skills) & set(candidate_skills)
    return len(matched) / len(jd_skills)

def hybrid_recommend(job_description, top_n=10,
                     w_tfidf=0.3, w_semantic=0.5, w_skill=0.2,
                     filter_categories=None):

    if filter_categories:
        pool         = df[df['Category'].isin(filter_categories)].copy()
        pool_indices = pool.index.tolist()
        pool_tfidf   = tfidf_matrix[pool_indices]
        pool_emb     = embeddings[pool_indices]
        pool_skills  = pool['skills'].values
    else:
        pool         = df.copy()
        pool_indices = df.index.tolist()
        pool_tfidf   = tfidf_matrix
        pool_emb     = embeddings
        pool_skills  = df['skills'].values

    clean_jd     = clean_text(job_description)
    jd_vector    = tfidf.transform([clean_jd])
    tfidf_scores = cosine_similarity(jd_vector, pool_tfidf).flatten()

    jd_embedding    = embedder.encode([job_description[:512]])
    semantic_scores = cosine_similarity(jd_embedding, pool_emb).flatten()

    skill_scores = np.array([
        skill_match_score(job_description, s) for s in pool_skills
    ])

    def normalise(arr):
        if arr.max() == arr.min():
            return arr
        return (arr - arr.min()) / (arr.max() - arr.min())

    hybrid_scores = (
        w_tfidf    * normalise(tfidf_scores) +
        w_semantic * normalise(semantic_scores) +
        w_skill    * normalise(skill_scores)
    )

    top_indices  = hybrid_scores.argsort()[::-1][:top_n]
    top_pool_idx = [pool_indices[i] for i in top_indices]

    results = df.iloc[top_pool_idx][['ID', 'Category', 'skills', 'Resume_str']].copy()
    results['tfidf_score']    = np.round(tfidf_scores[top_indices],    4)
    results['semantic_score'] = np.round(semantic_scores[top_indices], 4)
    results['skill_score']    = np.round(skill_scores[top_indices],    4)
    results['hybrid_score']   = np.round(hybrid_scores[top_indices],   4)
    results['resume_snippet'] = results['Resume_str'].str[:300]
    results = results.drop(columns=['Resume_str'])
    results = results.sort_values('hybrid_score', ascending=False)
    results = results.reset_index(drop=True)
    results.index += 1

    return results

# ─────────────────────────────────────────────
#  HEADER
# ─────────────────────────────────────────────
st.title('🔍 Candidate Recommender')
st.markdown('Paste a job description and find the best matching candidates instantly.')
st.markdown('---')

# ─────────────────────────────────────────────
#  SIDEBAR
# ─────────────────────────────────────────────
st.sidebar.title('⚙️ Search Settings')

top_n = st.sidebar.slider(
    'Number of candidates to return',
    min_value=5, max_value=20, value=10
)

all_categories = sorted(df['Category'].unique().tolist())
filter_categories = st.sidebar.multiselect(
    'Filter by Category (leave empty for all)',
    all_categories,
    default=[]
)

st.sidebar.markdown('---')
st.sidebar.markdown('#### ⚖️ Adjust Weights')
st.sidebar.caption('Must sum to 1.0')

w_semantic = st.sidebar.slider('Semantic Weight', 0.0, 1.0, 0.5, 0.05)
w_tfidf    = st.sidebar.slider('TF-IDF Weight',   0.0, 1.0, 0.3, 0.05)
w_skill    = st.sidebar.slider('Skill Weight',     0.0, 1.0, 0.2, 0.05)

# Warn if weights don't sum to 1
total_weight = round(w_semantic + w_tfidf + w_skill, 2)
if total_weight != 1.0:
    st.sidebar.warning(f'⚠️ Weights sum to {total_weight}, not 1.0')
else:
    st.sidebar.success(f'✅ Weights sum to 1.0')

# ─────────────────────────────────────────────
#  TABS
# ─────────────────────────────────────────────
tab_search, tab_eda, tab_about = st.tabs([
    '🔍 Find Candidates', '📊 Data Insights', 'ℹ️ About'
])

# ══════════════════════════════════════════════
#  TAB 1 — FIND CANDIDATES
# ══════════════════════════════════════════════
with tab_search:
    st.markdown('### 📋 Paste Job Description')

    jd_input = st.text_area(
        'Job Description',
        height=200,
        placeholder="""Example:
We are looking for a Data Scientist with experience in Python, 
machine learning, SQL and data analysis. The candidate should have 
strong communication skills and experience with deep learning frameworks..."""
    )

    search_btn = st.button('🔍 Find Candidates', use_container_width=True)

    st.markdown('---')

    if not search_btn:
        st.info('👆 Paste a job description above and click **Find Candidates**')

    elif len(jd_input.strip()) < 50:
        st.warning('⚠️ Please enter a more detailed job description (at least 50 characters)')

    else:
        with st.spinner('🔍 Searching for best candidates...'):
            cats = filter_categories if filter_categories else None
            results = hybrid_recommend(
                jd_input,
                top_n=top_n,
                w_tfidf=w_tfidf,
                w_semantic=w_semantic,
                w_skill=w_skill,
                filter_categories=cats
            )

        st.success(f'✅ Found {len(results)} candidates')
        st.markdown('---')

        # ── Results ───────────────────────────
        for rank, row in results.iterrows():
            with st.expander(
                f"#{rank} — {row['Category']} | "
                f"Match Score: {row['hybrid_score']:.2%} | "
                f"ID: {row['ID']}"
            ):
                # Score breakdown
                c1, c2, c3, c4 = st.columns(4)
                c1.metric('Overall Match',   f"{row['hybrid_score']:.2%}")
                c2.metric('Semantic Score',  f"{row['semantic_score']:.2%}")
                c3.metric('TF-IDF Score',    f"{row['tfidf_score']:.2%}")
                c4.metric('Skill Score',     f"{row['skill_score']:.2%}")

                # Skills
                st.markdown('**🛠️ Matched Skills:**')
                if row['skills']:
                    skills_html = ' '.join([
                        f'<span style="background:#4f8ef7; color:white; '
                        f'padding:3px 8px; border-radius:12px; '
                        f'margin:3px; font-size:13px">{s}</span>'
                        for s in row['skills']
                    ])
                    st.markdown(skills_html, unsafe_allow_html=True)
                else:
                    st.write('No skills detected')

                # Resume snippet
                st.markdown('**📄 Resume Snippet:**')
                st.caption(row['resume_snippet'])

        st.markdown('---')

        # ── Score distribution chart ──────────
        st.markdown('### 📊 Match Score Distribution')
        fig, ax = plt.subplots(figsize=(10, 4))
        colors = ['#4f8ef7' if i > 1 else '#e94560'
                  for i in range(1, len(results) + 1)]
        ax.bar(
            [f"#{i}" for i in range(1, len(results) + 1)],
            results['hybrid_score'].values,
            color=colors, edgecolor='white'
        )
        ax.set_xlabel('Candidate Rank')
        ax.set_ylabel('Match Score')
        ax.set_title('Candidate Match Scores', fontweight='bold')
        ax.set_ylim(0, 1)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

        # ── Category breakdown ────────────────
        st.markdown('### 🏷️ Results by Category')
        cat_counts = results['Category'].value_counts()
        fig2, ax2  = plt.subplots(figsize=(8, 4))
        cat_counts.plot(kind='bar', ax=ax2,
                        color='#4f8ef7', edgecolor='white')
        ax2.set_title('Categories in Results', fontweight='bold')
        ax2.set_xlabel('')
        ax2.set_ylabel('Count')
        ax2.tick_params(rotation=30)
        plt.tight_layout()
        st.pyplot(fig2)
        plt.close()

# ══════════════════════════════════════════════
#  TAB 2 — DATA INSIGHTS (placeholder)
# ══════════════════════════════════════════════
# ══════════════════════════════════════════════
#  TAB 2 — DATA INSIGHTS
# ══════════════════════════════════════════════
with tab_eda:
    st.markdown('### 📊 Dataset Insights')

    # ── Overview metrics ──────────────────────
    c1, c2, c3, c4 = st.columns(4)
    c1.metric('Total Resumes',    f'{len(df):,}')
    c2.metric('Categories',        df['Category'].nunique())
    c3.metric('Avg Skills/Resume', f'{df["skill_count"].mean():.1f}')
    c4.metric('Max Skills',        df['skill_count'].max())

    st.markdown('---')

    # ── Category distribution ─────────────────
    st.markdown('#### 🏷️ Resumes per Category')
    cat_counts = df['Category'].value_counts().sort_values()
    fig1, ax1  = plt.subplots(figsize=(10, 8))
    cat_counts.plot(kind='barh', ax=ax1,
                    color='#4f8ef7', edgecolor='white')
    ax1.set_title('Number of Resumes per Category', fontweight='bold')
    ax1.set_xlabel('Count')
    plt.tight_layout()
    st.pyplot(fig1)
    plt.close()

    st.markdown('---')

    # ── Top skills overall ────────────────────
    st.markdown('#### 🛠️ Most Common Skills Across All Resumes')
    from collections import Counter
    all_skills   = [skill for skills in df['skills'] for skill in skills]
    skill_counts = Counter(all_skills).most_common(20)
    skill_df     = pd.DataFrame(skill_counts, columns=['Skill', 'Count'])

    fig2, ax2 = plt.subplots(figsize=(10, 6))
    ax2.barh(skill_df['Skill'], skill_df['Count'],
             color='#10b981', edgecolor='white')
    ax2.invert_yaxis()
    ax2.set_title('Top 20 Skills Across All Resumes', fontweight='bold')
    ax2.set_xlabel('Count')
    plt.tight_layout()
    st.pyplot(fig2)
    plt.close()

    st.markdown('---')

    # ── Skills by category ────────────────────
    st.markdown('#### 🔍 Top Skills by Category')
    sel_cat = st.selectbox(
        'Select a category',
        sorted(df['Category'].unique().tolist())
    )

    cat_skills = df[df['Category'] == sel_cat]['skills']
    cat_skill_counts = Counter(
        [s for skills in cat_skills for s in skills]
    ).most_common(10)

    if cat_skill_counts:
        cat_skill_df = pd.DataFrame(
            cat_skill_counts, columns=['Skill', 'Count']
        )
        fig3, ax3 = plt.subplots(figsize=(10, 4))
        ax3.barh(cat_skill_df['Skill'], cat_skill_df['Count'],
                 color='#f59e0b', edgecolor='white')
        ax3.invert_yaxis()
        ax3.set_title(f'Top Skills — {sel_cat}', fontweight='bold')
        ax3.set_xlabel('Count')
        plt.tight_layout()
        st.pyplot(fig3)
        plt.close()
    else:
        st.warning('No skills found for this category.')

    st.markdown('---')

    # ── Skill count distribution ──────────────
    st.markdown('#### 📈 Skill Count Distribution')
    fig4, ax4 = plt.subplots(figsize=(10, 4))
    ax4.hist(df['skill_count'], bins=20,
             color='#e94560', edgecolor='white', alpha=0.8)
    ax4.axvline(df['skill_count'].mean(), color='#4f8ef7',
                lw=2, linestyle='--',
                label=f"Mean: {df['skill_count'].mean():.1f}")
    ax4.set_xlabel('Number of Skills')
    ax4.set_ylabel('Number of Resumes')
    ax4.set_title('Distribution of Skills per Resume', fontweight='bold')
    ax4.legend()
    plt.tight_layout()
    st.pyplot(fig4)
    plt.close()

# ══════════════════════════════════════════════
#  TAB 3 — ABOUT (placeholder)
# ══════════════════════════════════════════════
# ══════════════════════════════════════════════
#  TAB 3 — ABOUT
# ══════════════════════════════════════════════
with tab_about:
    st.markdown('### ℹ️ About This App')

    st.markdown("""
    This app helps recruiters find the best matching candidates 
    for a job opening using a **hybrid recommendation system** 
    that combines three techniques:
    """)

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        #### 📝 TF-IDF (30%)
        Matches keywords between the job description 
        and resume text. Fast and effective for 
        exact keyword matching.
        """)

    with col2:
        st.markdown("""
        #### 🧠 Semantic Search (50%)
        Uses sentence transformers to understand 
        the **meaning** behind the text — finds 
        relevant candidates even when exact 
        keywords don't match.
        """)

    with col3:
        st.markdown("""
        #### 🛠️ Skill Matching (20%)
        Extracts and matches specific skills from 
        both the JD and resumes using a curated 
        skill keyword list.
        """)

    st.markdown('---')

    st.markdown('### 📊 Model Details')
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        **Dataset**
        - 2,484 resumes across 25 categories
        - Source: Kaggle Resume Dataset
        - Categories reclassified using content analysis

        **TF-IDF**
        - 5,000 features
        - Unigrams + bigrams
        - Cosine similarity scoring
        """)

    with col2:
        st.markdown("""
        **Sentence Transformer**
        - Model: all-MiniLM-L6-v2
        - 384 dimensional embeddings
        - Semantic cosine similarity

        **Skill Extraction**
        - 60+ curated skills
        - Domain coverage: DS, Engineering,
          Finance, HR, Sales, Marketing
        """)

    st.markdown('---')

    st.markdown('### ⚠️ Known Limitations')
    st.warning("""
    - Dataset contains ~2,500 resumes — a larger dataset would improve results
    - Some resumes were miscategorised in the original dataset
    - Skill list is curated — niche skills may not be detected
    - Weights are adjustable but default values work best for most JDs
    """)

    st.markdown('---')

    st.markdown('### 🛠️ Built With')
    st.markdown("""
    Python · Streamlit · Sentence Transformers · 
    scikit-learn · spaCy · pandas · numpy · matplotlib
    """)