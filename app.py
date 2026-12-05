import pickle
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics.pairwise import cosine_similarity

# ==========================================
# 1. PAGE CONFIG & CUSTOM WEBSITE CSS
# ==========================================
st.set_page_config(
    page_title="BookVerse | Hybrid Discovery Engine",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
    /* Global Light Theme & Typography */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700;800&display=swap');

    html, body, [class*="css"], .stApp {
        font-family: 'Inter', sans-serif;
        background-color: #F4F7F6;
        color: #17212B;
    }

    /* Hide default Streamlit header/footer clutter */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}

    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 3rem;
        max-width: 1280px;
    }

    /* Navbar Styling */
    .navbar {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 1rem 1.5rem;
        background: #FFFFFF;
        border: 1px solid #DCE5E2;
        border-radius: 10px;
        margin-bottom: 1.8rem;
    }
    .brand-title {
        font-size: 1.35rem;
        font-weight: 800;
        background: none;
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        letter-spacing: -0.02em;
    }
    .nav-pill {
        background: #E8F3F4;
        color: #176B72;
        border: 1px solid #C5E1E2;
        padding: 0.35rem 0.85rem;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
    }

    /* Hero Banner */
    .hero-box {
        background: linear-gradient(115deg, #E8F3F1, #F5F8FC 72%);
        border: 1px solid #D8E6E4;
        border-radius: 12px;
        padding: 2.2rem 2.5rem;
        margin-bottom: 2rem;
    }
    .hero-title {
        font-size: 2.3rem;
        font-weight: 800;
        line-height: 1.2;
        margin-bottom: 0.6rem;
        letter-spacing: -0.03em;
    }
    .hero-sub {
        color: #53636D;
        font-size: 1.02rem;
        max-width: 720px;
        line-height: 1.6;
    }

    /* Book Cards */
    .book-card {
        background: #FFFFFF;
        border: 1px solid #DCE5E2;
        border-radius: 10px;
        padding: 1rem;
        transition: transform 0.25s ease, border-color 0.25s ease, box-shadow 0.25s ease;
        height: 100%;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
    }
    .book-card:hover {
        transform: translateY(-6px);
        border-color: #75AFAE;
        box-shadow: 0 10px 24px rgba(35, 91, 87, 0.12);
    }
    .cover-wrap {
        width: 100%;
        height: 240px;
        border-radius: 10px;
        overflow: hidden;
        margin-bottom: 0.9rem;
        background: #E8EEEC;
        display: flex;
        align-items: center;
        justify-content: center;
    }
    .cover-wrap img {
        width: 100%;
        height: 100%;
        object-fit: cover;
    }
    .book-title {
        font-size: 0.98rem;
        font-weight: 700;
        color: #17212B;
        line-height: 1.35;
        margin-bottom: 0.25rem;
        display: -webkit-box;
        -webkit-line-clamp: 2;
        -webkit-box-orient: vertical;
        overflow: hidden;
    }
    .book-author {
        font-size: 0.82rem;
        color: #65747D;
        margin-bottom: 0.65rem;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }
    .badge-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-top: 0.5rem;
        padding-top: 0.6rem;
        border-top: 1px solid #E5EBE9;
    }
    .rating-badge {
        font-size: 0.8rem;
        font-weight: 600;
        color: #FBBF24;
    }
    .match-badge {
        background: #EAF3F8;
        color: #245E78;
        border: 1px solid #C9DFE9;
        padding: 0.2rem 0.55rem;
        border-radius: 8px;
        font-size: 0.76rem;
        font-weight: 700;
    }
    .cluster-tag {
        display: inline-block;
        font-size: 0.72rem;
        font-weight: 600;
        padding: 0.2rem 0.6rem;
        border-radius: 6px;
        background: #E8F4EE;
        color: #216747;
        border: 1px solid #C9E4D5;
        margin-bottom: 0.5rem;
    }
    .genre-pill {
        font-size: 0.72rem;
        color: #53636D;
        background: #F1F5F3;
        padding: 0.2rem 0.5rem;
        border-radius: 6px;
        margin-top: 0.4rem;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }

    /* Spotlight Selected Book Card */
    .spotlight-card {
        background: #FFFFFF;
        border: 1px solid #DCE5E2;
        border-radius: 10px;
        padding: 1.5rem;
        display: flex;
        gap: 1.5rem;
        align-items: center;
        margin-bottom: 2rem;
    }
    .spotlight-img {
        width: 115px;
        height: 170px;
        border-radius: 10px;
        object-fit: cover;
        flex-shrink: 0;
        box-shadow: 0 8px 20px rgba(0, 0, 0, 0.45);
    }
    .brand-title {
        background: none;
        color: #000000;
        -webkit-text-fill-color: #000000;
    }
    .hero-sub, .book-title, .book-author, .genre-pill {
        color: #111111;
    }
    .spotlight-card h3, .spotlight-card p, .spotlight-card strong, .spotlight-card div {
        color: #111111;
    }
    .stApp [data-testid="stWidgetLabel"] p,
    .stApp [data-testid="stWidgetLabel"] label,
    .stApp [data-testid="stSlider"] [data-testid="stTickBarMin"],
    .stApp [data-testid="stSlider"] [data-testid="stTickBarMax"] {
        color: #000000 !important;
    }
    .stApp [data-testid="stSelectbox"] [data-baseweb="select"] *,
    .stApp [data-testid="stSelectbox"] [data-baseweb="popover"] * {
        color: #FFFFFF !important;
    }
    .stApp [data-testid="stSlider"] [data-baseweb="slider"] * {
        color: #FFFFFF !important;
    }
    .app-footer {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 1rem;
        flex-wrap: wrap;
        margin-top: 3rem;
        padding: 1.25rem 0 0.5rem;
        border-top: 1px solid #DCE5E2;
        color: #111111;
        font-size: 0.9rem;
    }
    .app-footer p {
        margin: 0;
    }
    .footer-links {
        display: flex;
        gap: 1.25rem;
        flex-wrap: wrap;
    }
    .footer-links a {
        color: #111111;
        text-decoration: none;
        font-weight: 600;
    }
    .footer-links a:hover, .footer-links a:focus-visible {
        color: #176B72;
        text-decoration: underline;
        text-underline-offset: 3px;
    }
</style>
""", unsafe_allow_html=True)

# ==========================================
# 2. LOAD MODEL ARTIFACTS & COVER HELPER
# ==========================================
@st.cache_resource
def load_artifacts():
    model_path = Path(__file__).resolve().parent / "models" / "book_cluster_recommender.pkl"
    with model_path.open("rb") as f:
        return pickle.load(f)

data = load_artifacts()
df = data["books_df"]
X = data["feature_matrix"]
tfidf_matrix = data["tfidf_matrix"]

CLUSTER_META = {
    0: {"name": "Mega-Bestseller", "color": "#F472B6"},
    1: {"name": "Niche & Cult Gem", "color": "#34D399"},
    2: {"name": "Mainstream Classic", "color": "#60A5FA"},
}

def get_valid_cover(row):
    url = str(row.get("image_url", ""))
    if url and url != "nan" and "nophoto" not in url:
        return url
    isbn = str(row.get("isbn", "")).strip()
    if isbn and isbn != "nan":
        return f"https://covers.openlibrary.org/b/isbn/{isbn}-M.jpg"
    return "https://via.placeholder.com/200x300/1E293B/94A3B8?text=Book+Cover"

# ==========================================
# 3. TOP NAVBAR & HERO SECTION
# ==========================================
st.markdown(f"""
<div class="navbar">
    <div class="brand-title">BookVerse</div>
    <div style="display:flex; gap:10px; align-items:center;">
        <span class="nav-pill">Optuna-Tuned {data['best_model_name']} (k={data['best_params']['n_clusters']})</span>
        <span class="nav-pill">Silhouette: {data['silhouette_score']}</span>
    </div>
</div>

<div class="hero-box">
    <div class="hero-title">Discover Your Next Favorite Read</div>
    <div class="hero-sub">
        Powered by unsupervised K-Means market segmentation and hybrid TF-IDF + SVD semantic similarity across 10,000 curated titles.
    </div>
</div>
""", unsafe_allow_html=True)

# ==========================================
# 4. INTERACTIVE SEARCH & FILTER BAR
# ==========================================
ctrl1, ctrl2, ctrl3, ctrl4 = st.columns([3.2, 1.5, 1.3, 1.2])

with ctrl1:
    selected_title = st.selectbox(
        "Search or select a seed book:",
        df["title"].values,
        index=0
    )

with ctrl2:
    genre_weight = st.slider(
        "Genre vs. Popularity Weight",
        min_value=0.0,
        max_value=1.0,
        value=0.75,
        step=0.05,
        help="Higher values prioritize genre/tag similarity; lower values prioritize cluster popularity profile."
    )

with ctrl3:
    same_cluster_only = st.selectbox(
        "Cluster Scope",
        ["Same Tier Only", "All Tiers"],
        index=0
    )

with ctrl4:
    top_n = st.selectbox("Results", [5, 10, 15], index=1)

# ==========================================
# 5. SELECTED BOOK SPOTLIGHT BANNER
# ==========================================
target_idx = df[df["title"] == selected_title].index[0]
target_book = df.iloc[target_idx]
target_cluster = int(target_book["Cluster"])
cluster_label = CLUSTER_META.get(target_cluster, {"name": f"Cluster {target_cluster}"})["name"]
target_cover = get_valid_cover(target_book)
target_genres = " • ".join(str(target_book.get("genres", "general")).split()[:4])

st.markdown(f"""
<div class="spotlight-card">
    <img src="{target_cover}" class="spotlight-img" alt="Selected Book Cover" />
    <div>
        <span class="cluster-tag">Cluster {target_cluster} • {cluster_label}</span>
        <h3 style="margin:0 0 0.25rem 0; font-size:1.45rem; font-weight:800; color:#17212B;">{target_book['title']}</h3>
        <p style="margin:0 0 0.7rem 0; color:#65747D; font-size:0.95rem;">by <strong style="color:#34434D;">{target_book['authors']}</strong></p>
        <div style="display:flex; gap:1.5rem; flex-wrap:wrap; font-size:0.88rem; color:#465660;">
            <span>⭐ <strong>{target_book['average_rating']}</strong> / 5.0</span>
            <span>📊 <strong>{int(target_book['ratings_count']):,}</strong> ratings</span>
            <span>🏷️ {target_genres}</span>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# ==========================================
# 6. HYBRID RECOMMENDATION ENGINE
# ==========================================
genre_sim = cosine_similarity(tfidf_matrix[target_idx], tfidf_matrix).flatten()
feature_sim = cosine_similarity(X[target_idx].reshape(1, -1), X).flatten()
hybrid_score = (genre_weight * genre_sim) + ((1 - genre_weight) * feature_sim)

candidates = df.copy()
candidates["similarity"] = hybrid_score
candidates = candidates[candidates.index != target_idx]

if same_cluster_only == "Same Tier Only":
    candidates = candidates[candidates["Cluster"] == target_cluster]

top_recs = candidates.sort_values(by="similarity", ascending=False).head(top_n)

import html

# ==========================================
# 7. RESPONSIVE 5-COLUMN WEBSITE CARD GRID
# ==========================================
st.markdown(
    f"<h3 style='margin-bottom:1rem; font-weight:700;'>Recommended For You ({len(top_recs)} Matches)</h3>",
    unsafe_allow_html=True
)

rows = [top_recs.iloc[i:i + 5] for i in range(0, len(top_recs), 5)]

for row_chunk in rows:
    cols = st.columns(5, gap="medium")
    for col, (_, book) in zip(cols, row_chunk.iterrows()):
        with col:
            cover = get_valid_cover(book)
            c_id = int(book["Cluster"])
            c_name = html.escape(CLUSTER_META.get(c_id, {"name": f"Tier {c_id}"})["name"])
            safe_title = html.escape(str(book["title"]))
            safe_author = html.escape(str(book["authors"]))
            rating_val = book["average_rating"]
            match_pct = max(1, min(99, int(book["similarity"] * 100)))
            tags_preview = html.escape(" · ".join(str(book.get("genres", "")).split()[:3]))

            card_html = (
                f'<div class="book-card">'
                f'  <div>'
                f'    <div class="cover-wrap">'
                f'      <img src="{cover}" alt="{safe_title}" loading="lazy" />'
                f'    </div>'
                f'    <span class="cluster-tag">{c_name}</span>'
                f'    <div class="book-title" title="{safe_title}">{safe_title}</div>'
                f'    <div class="book-author">{safe_author}</div>'
                f'    <div class="genre-pill">{tags_preview}</div>'
                f'  </div>'
                f'  <div class="badge-row">'
                f'    <span class="rating-badge">★ {rating_val}</span>'
                f'    <span class="match-badge">{match_pct}% Match</span>'
                f'  </div>'
                f'</div>'
            )
            st.markdown(card_html, unsafe_allow_html=True)
    st.markdown("<div style='height: 1.2rem;'></div>", unsafe_allow_html=True)

st.markdown("""
<div class="app-footer">
    <p>Built by <strong>Vinay Kumar</strong></p>
    <nav class="footer-links" aria-label="Contact and profile links">
        <a href="mailto:vk8964210@gmail.com">Email</a>
        <a href="https://www.linkedin.com/in/vinay-kumar0805/" target="_blank" rel="noopener noreferrer">LinkedIn</a>
        <a href="https://github.com/vinaysingh-05" target="_blank" rel="noopener noreferrer">GitHub</a>
    </nav>
</div>
""", unsafe_allow_html=True)