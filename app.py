# app.py - Hybrid Book Recommender System

import streamlit as st
import pandas as pd
import numpy as np
import re
import requests
from PIL import Image
from io import BytesIO
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import csr_matrix

st.set_page_config(
    page_title="Hybrid Book Recommender",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="collapsed",
)


@st.cache_data
def load_and_process_data():
    """Loads and preprocesses the book and rating data."""
    books = pd.read_csv("Books.csv", low_memory=False)
    ratings = pd.read_csv("Ratings.csv", low_memory=False)

    df = books.merge(ratings, on="ISBN")
    df.dropna(inplace=True)
    df.reset_index(drop=True, inplace=True)

    df.drop(
        columns=["ISBN", "Year-Of-Publication", "Image-URL-S", "Image-URL-M"],
        axis=1,
        inplace=True,
    )

    df.drop(index=df[df["Book-Rating"] == 0].index, inplace=True)
    df["Book-Title"] = df["Book-Title"].apply(
        lambda x: re.sub(r"[\W_]+", " ", x).strip()
    )
    return df


@st.cache_data
def build_collaborative_matrix(df, min_book_ratings=100, min_user_ratings=100):
    """Build user-item rating matrix for collaborative filtering.
    Higher thresholds = faster computation but fewer books covered."""
    user_counts = df.groupby("User-ID").size()
    book_counts = df.groupby("Book-Title").size()
    
    active_users = user_counts[user_counts >= min_user_ratings].index
    popular_books = book_counts[book_counts >= min_book_ratings].index
    
    filtered_df = df[
        (df["User-ID"].isin(active_users)) & 
        (df["Book-Title"].isin(popular_books))
    ].copy()
    
    unique_books = sorted(filtered_df["Book-Title"].unique())
    unique_users = sorted(filtered_df["User-ID"].unique())
    
    book_to_idx = {book: idx for idx, book in enumerate(unique_books)}
    idx_to_book = {idx: book for book, idx in book_to_idx.items()}
    user_to_idx = {user: idx for idx, user in enumerate(unique_users)}
    
    rows = filtered_df["User-ID"].map(user_to_idx).values
    cols = filtered_df["Book-Title"].map(book_to_idx).values
    ratings = filtered_df["Book-Rating"].values
    
    user_item_matrix = csr_matrix(
        (ratings, (rows, cols)),
        shape=(len(unique_users), len(unique_books))
    )
    
    book_avg_ratings = filtered_df.groupby("Book-Title")["Book-Rating"].mean().to_dict()
    
    return user_item_matrix, book_to_idx, idx_to_book, book_avg_ratings


@st.cache_data
def calculate_similarity(df, popularity_threshold=200):
    """Calculate content-based similarity."""
    unique_books_df = df.drop_duplicates(subset=["Book-Title"]).reset_index(drop=True)
    
    rating_counts = df["Book-Title"].value_counts()
    popular_titles = rating_counts[rating_counts > popularity_threshold].index
    common_books_df = unique_books_df[unique_books_df["Book-Title"].isin(popular_titles)].copy()
    common_books_df.reset_index(drop=True, inplace=True)
    common_books_df["index"] = common_books_df.index

    targets = ["Book-Title", "Book-Author", "Publisher"]
    # Optimized: use vectorized string operations instead of loop
    unique_books_df["all_features"] = (
        unique_books_df["Book-Title"].astype(str) + " " + 
        unique_books_df["Book-Author"].astype(str) + " " + 
        unique_books_df["Publisher"].astype(str)
    )

    # Optimized: limit features and use more restrictive min_df for speed
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2), 
        min_df=3,  # More restrictive = faster
        max_features=5000,  # Limit vocabulary size for speed
        stop_words="english"
    )
    all_sparse = vectorizer.fit_transform(unique_books_df["all_features"])

    pop_indices = unique_books_df[unique_books_df["Book-Title"].isin(popular_titles)].index
    popular_sparse = all_sparse[pop_indices]
    similarity = cosine_similarity(popular_sparse)

    return common_books_df, similarity, vectorizer, popular_sparse, unique_books_df


# Search utilities
try:
    from rapidfuzz import process, fuzz
    _HAVE_RAPIDFUZZ = True
except Exception:
    _HAVE_RAPIDFUZZ = False


def search_books(query: str, book_list, limit: int = 25):
    """Return ranked list of book titles similar to query."""
    if not query:
        return []

    q = query.strip().lower()
    if not q:
        return []

    if _HAVE_RAPIDFUZZ:
        results = process.extract(
            q, book_list, scorer=fuzz.WRatio, limit=limit, score_cutoff=55,
        )
        return [r[0] for r in results]

    starts, contains = [], []
    for title in book_list:
        t_low = title.lower()
        if q == t_low:
            starts.insert(0, title)
        elif t_low.startswith(q):
            starts.append(title)
        elif q in t_low:
            contains.append(title)
    ranked = starts + contains
    return ranked[:limit]


def get_hybrid_recommendations(
    book_title, 
    common_books_df, 
    similarity_matrix, 
    full_df, 
    vectorizer, 
    popular_sparse, 
    unique_books_df,
    user_item_matrix,
    book_to_idx,
    idx_to_book,
    book_avg_ratings,
    content_weight=0.6,
    num_recommendations=5
):
    """Hybrid recommendation combining content-based and collaborative filtering."""
    targets = ["Book-Title", "Book-Author", "Publisher"]

    def _token_set(text: str):
        stop = {"and", "the", "of", "a", "to", "for", "an", "in"}
        return {
            t for t in re.findall(r"[A-Za-z0-9]+", text.lower()) if len(t) > 2 and t not in stop
        }

    # Content-based scoring
    content_scores = {}
    
    if book_title in common_books_df["Book-Title"].values:
        index = common_books_df[common_books_df["Book-Title"] == book_title]["index"].values[0]
        similar_scores = list(enumerate(similarity_matrix[index]))
        
        for idx, score in similar_scores:
            candidate_title = common_books_df.iloc[idx]["Book-Title"]
            if candidate_title != book_title:
                content_scores[candidate_title] = score
                
        query_row = common_books_df[common_books_df["Book-Title"] == book_title].iloc[0]
        query_features = " ".join(query_row[targets].values)
    else:
        rare_rows = unique_books_df[unique_books_df["Book-Title"] == book_title]
        if rare_rows.empty:
            return "not_found", []
        query_row = rare_rows.iloc[0]
        query_features = " ".join(query_row[targets].values)
        query_vec = vectorizer.transform([query_features])
        sims = cosine_similarity(query_vec, popular_sparse).ravel()
        
        for idx, score in enumerate(sims):
            candidate_title = common_books_df.iloc[idx]["Book-Title"]
            if candidate_title != book_title:
                content_scores[candidate_title] = score

    # Collaborative filtering scoring
    collab_scores = {}
    
    if book_title in book_to_idx:
        book_idx = book_to_idx[book_title]
        book_ratings = user_item_matrix[:, book_idx].toarray().ravel()
        users_who_rated = np.where(book_ratings > 0)[0]
        
        if len(users_who_rated) > 0:
            book_vector = user_item_matrix[:, book_idx].toarray().ravel()
            
            for other_title, other_idx in book_to_idx.items():
                if other_title == book_title:
                    continue
                    
                other_vector = user_item_matrix[:, other_idx].toarray().ravel()
                
                dot_product = np.dot(book_vector, other_vector)
                norm_product = (np.linalg.norm(book_vector) * np.linalg.norm(other_vector))
                
                if norm_product > 0:
                    collab_score = dot_product / norm_product
                    collab_scores[other_title] = collab_score

    # Normalize scores
    if content_scores:
        max_content = max(content_scores.values())
        min_content = min(content_scores.values())
        content_range = max_content - min_content if max_content != min_content else 1
        content_scores_norm = {
            k: (v - min_content) / content_range 
            for k, v in content_scores.items()
        }
    else:
        content_scores_norm = {}
    
    if collab_scores:
        max_collab = max(collab_scores.values())
        min_collab = min(collab_scores.values())
        collab_range = max_collab - min_collab if max_collab != min_collab else 1
        collab_scores_norm = {
            k: (v - min_collab) / collab_range 
            for k, v in collab_scores.items()
        }
    else:
        collab_scores_norm = {}
    
    # Combine scores
    hybrid_scores = {}
    all_candidates = set(content_scores_norm.keys()) | set(collab_scores_norm.keys())
    
    for title in all_candidates:
        content_s = content_scores_norm.get(title, 0)
        collab_s = collab_scores_norm.get(title, 0)
        hybrid_scores[title] = (content_weight * content_s) + ((1 - content_weight) * collab_s)
    
    # Get top N
    top_books = sorted(hybrid_scores.items(), key=lambda x: x[1], reverse=True)[:num_recommendations]
    
    # Build details
    query_tokens = _token_set(query_features)
    recommendation_details = []
    
    for cand_title, hybrid_score in top_books:
        # Try to find book in common_books first, then fall back to unique_books_all
        c_row_df = common_books_df[common_books_df["Book-Title"] == cand_title]
        if c_row_df.empty:
            c_row_df = unique_books_df[unique_books_df["Book-Title"] == cand_title]
        
        if c_row_df.empty:
            continue  # Skip if book not found
            
        c_row = c_row_df.iloc[0]
        cand_features = " ".join(c_row[targets].values)
        overlap = sorted(list(query_tokens & _token_set(cand_features)))[:6]
        avg_rating = full_df[full_df["Book-Title"] == cand_title]["Book-Rating"].mean()
        
        recommendation_details.append({
            "title": cand_title,
            "image_url": c_row["Image-URL-L"],
            "rating": round(avg_rating, 1),
            "author": c_row["Book-Author"],
            "overlap": overlap,
            "hybrid_score": round(hybrid_score, 3),
            "content_score": round(content_scores_norm.get(cand_title, 0), 3),
            "collab_score": round(collab_scores_norm.get(cand_title, 0), 3),
        })

    return "success", recommendation_details


def load_image_from_url(url, placeholder_text=""):
    """Load image from URL with error handling."""
    try:
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
        }
        response = requests.get(url, headers=headers, timeout=5)
        response.raise_for_status()
        img = Image.open(BytesIO(response.content))
        return img, True
    except:
        # Create gradient placeholder
        img = Image.new('RGB', (120, 180), color='#1f1f1f')
        return img, False


# Load data - optimized with separate caching and progress indicators
with st.spinner("🔄 Loading book catalog..."):
    df = load_and_process_data()

with st.spinner("🧠 Building content-based model..."):
    common_books, similarity_matrix, vectorizer, popular_sparse, unique_books_all = calculate_similarity(df)

with st.spinner("👥 Building collaborative filtering model..."):
    user_item_matrix, book_to_idx, idx_to_book, book_avg_ratings = build_collaborative_matrix(df)

all_books = sorted(df["Book-Title"].unique().tolist())


# CSS Styling
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    * {
        font-family: 'Inter', sans-serif;
    }
    
    .stApp {
        background: linear-gradient(to bottom, #0f0f0f 0%, #1a1a1a 100%);
    }
    
    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1400px;
    }
    
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    
    .stButton>button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border-radius: 12px;
        padding: 16px 32px;
        font-size: 16px;
        font-weight: 600;
        border: none;
        width: 100%;
        transition: all 0.3s ease;
        box-shadow: 0 4px 20px rgba(102, 126, 234, 0.5);
    }
    
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 30px rgba(102, 126, 234, 0.7);
    }
    
    .main-title {
        text-align: center;
        color: #ffffff;
        font-size: 3rem;
        font-weight: 700;
        margin-bottom: 0.5rem;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    
    .main-subtitle {
        text-align: center;
        color: #b0b0b0;
        font-size: 1.1rem;
        margin-bottom: 2.5rem;
    }
    
    .book-container {
        background: #1f1f1f;
        border-radius: 16px;
        padding: 16px;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.6);
        transition: all 0.3s ease;
        border: 1px solid #333;
    }
    
    .book-container:hover {
        transform: translateY(-8px);
        box-shadow: 0 12px 30px rgba(102, 126, 234, 0.4);
        border-color: #667eea;
    }
    
    .book-title {
        color: #ffffff;
        font-size: 14px;
        font-weight: 600;
        margin: 12px 0 8px 0;
        line-height: 1.3;
        min-height: 40px;
    }
    
    .book-author {
        color: #a0a0a0;
        font-size: 12px;
        margin-bottom: 8px;
    }
    
    .rating-badge {
        background: linear-gradient(135deg, #f39c12 0%, #f1c40f 100%);
        color: #000;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 12px;
        font-weight: 700;
        display: inline-block;
        margin-top: 8px;
    }
    
    .stTextInput>div>div>input {
        background-color: #262626;
        border: 2px solid #404040;
        border-radius: 12px;
        color: #e0e0e0;
        padding: 12px;
    }
    
    .stTextInput>div>div>input:focus {
        border-color: #667eea;
        box-shadow: 0 0 0 2px rgba(102, 126, 234, 0.2);
    }
    
    .stSelectbox>div>div {
        background-color: #262626;
        border: 2px solid #404040;
        border-radius: 12px;
        color: #e0e0e0;
    }
    
    .stSelectbox>div>div:hover {
        border-color: #667eea;
    }
    
    .stSlider>div>div>div {
        color: #e0e0e0;
    }
    
    .stCheckbox>label {
        color: #e0e0e0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# Main UI
st.markdown('<h1 class="main-title">📚 Hybrid Book Recommender</h1>', unsafe_allow_html=True)
st.markdown(
    '<p class="main-subtitle">Content-Based + Collaborative Filtering </p>',
    unsafe_allow_html=True,
)

# Search & Selection UI
col1, col2, col3 = st.columns([1, 3, 1])
with col2:
    search_query = st.text_input(
        "🔍 Search for a book:",
        placeholder="e.g. Pride and Prejudice, Harry Potter",
        key="search_query",
    )

    popular_books = sorted(common_books["Book-Title"].tolist())

    if search_query:
        candidates = search_books(search_query, all_books, limit=30)
        if not candidates and len(search_query) >= 3:
            st.warning("No matches found. Try different keywords.")
    else:
        candidates = popular_books[:30]

    auto_index = 0 if candidates else None
    selected_book = (
        st.selectbox(
            "📖 Select a book:",
            candidates,
            index=auto_index if auto_index is not None else None,
            key="book_selector",
        )
        if candidates
        else None
    )

    if search_query and candidates:
        st.caption(f"Showing {len(candidates)} result(s)")
    elif not search_query:
        st.caption("Showing popular books. Search to explore 10,000+ titles.")
    
    st.markdown("---")
    
    # Hybrid weighting slider
    st.markdown("**⚖️ Algorithm Mix:**")
    content_weight = st.slider(
        "Balance between Content-Based and Collaborative Filtering",
        min_value=0.0,
        max_value=1.0,
        value=0.6,
        step=0.1,
        help="0 = Pure Collaborative (user ratings), 1 = Pure Content (book metadata)",
        key="content_weight"
    )
    col_a, col_b = st.columns(2)
    with col_a:
        st.caption(f"📝 Content-Based: {int(content_weight*100)}%")
    with col_b:
        st.caption(f"👥 Collaborative: {int((1-content_weight)*100)}%")

    recommend_button = st.button(
        "✨ Get Recommendations", key="recommend_btn", disabled=selected_book is None
    )

# Recommendations display
if recommend_button:
    if selected_book:
        with st.spinner("Analyzing with hybrid filtering..."):
            status, result = get_hybrid_recommendations(
                selected_book, 
                common_books, 
                similarity_matrix, 
                df, 
                vectorizer, 
                popular_sparse, 
                unique_books_all,
                user_item_matrix,
                book_to_idx,
                idx_to_book,
                book_avg_ratings,
                content_weight=content_weight,
                num_recommendations=5
            )

        if status == "success":
            st.markdown(
                f"<h3 style='text-align: center; color: #ffffff; margin: 40px 0 20px 0;'>"
                f"🎯 Because you liked <strong>'{selected_book}'</strong></h3>",
                unsafe_allow_html=True
            )

            col_exp1, col_exp2 = st.columns(2)
            with col_exp1:
                show_tokens = st.checkbox("Show shared terms", value=False)
            with col_exp2:
                show_scores = st.checkbox("Show algorithm scores", value=True)
            
            cols = st.columns(5)
            for i, book in enumerate(result):
                with cols[i]:
                    st.markdown('<div class="book-container">', unsafe_allow_html=True)
                    
                    img, success = load_image_from_url(book["image_url"])
                    st.image(img, use_container_width=True)
                    
                    st.markdown(f'<div class="book-title">{book["title"]}</div>', unsafe_allow_html=True)
                    st.markdown(f'<div class="book-author">by {book["author"]}</div>', unsafe_allow_html=True)
                    st.markdown(f'<div class="rating-badge">⭐ {book["rating"]}</div>', unsafe_allow_html=True)
                    
                    if show_scores:
                        st.markdown(f"""
                            <div style='margin-top: 10px; font-size: 11px; color: #a0a0a0; line-height: 1.6;'>
                                🎯 Hybrid: <strong>{book.get('hybrid_score', 0)}</strong><br>
                                📝 Content: {book.get('content_score', 0)}<br>
                                👥 Collab: {book.get('collab_score', 0)}
                            </div>
                        """, unsafe_allow_html=True)
                    
                    if show_tokens and book.get("overlap"):
                        tokens = ", ".join(book["overlap"][:4])
                        st.caption(f"🔗 {tokens}")
                    
                    st.markdown('</div>', unsafe_allow_html=True)

        elif status == "not_found":
            st.error("Book not found in our database.")
    else:
        st.warning("Please select a book first!")

# Footer
st.markdown("---")
st.markdown(
    "<p style='text-align: center; color: #666; padding: 20px;'>"
    "Hybrid Recommender System: TF-IDF Content Similarity + User-Item Collaborative Filtering"
    "</p>",
    unsafe_allow_html=True
)
