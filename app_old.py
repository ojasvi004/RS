# app.py

import streamlit as st
import pandas as pd
import numpy as np
import re
import requests
from PIL import Image
from io import BytesIO
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import csr_matrix

st.set_page_config(
    page_title="Book Recommender",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="collapsed",
)


@st.cache_data
def load_and_process_data():
    """
    Loads and preprocesses the book and rating data based on the reference notebook.
    """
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
def calculate_similarity(df):
    """
    Calculates the cosine similarity matrix for common books.
    """
    rating_counts = df["Book-Title"].value_counts()
    rare_books = rating_counts[rating_counts <= 200].index
    common_books_df = df[~df["Book-Title"].isin(rare_books)]

    common_books_df = common_books_df.drop_duplicates(subset=["Book-Title"])
    common_books_df.reset_index(inplace=True)
    common_books_df["index"] = common_books_df.index

    targets = ["Book-Title", "Book-Author", "Publisher"]
    common_books_df["all_features"] = [
        " ".join(common_books_df[targets].iloc[i,].values)
        for i in range(common_books_df[targets].shape[0])
    ]

    vectorizer = CountVectorizer()
    common_books_vector = vectorizer.fit_transform(common_books_df["all_features"])
    similarity = cosine_similarity(common_books_vector)

    return common_books_df, similarity


df = load_and_process_data()

common_books, similarity_matrix = calculate_similarity(df)

all_books = sorted(df["Book-Title"].unique().tolist())


"""Search utilities"""
try:
    from rapidfuzz import process, fuzz

    _HAVE_RAPIDFUZZ = True
except Exception:
    _HAVE_RAPIDFUZZ = False


def search_books(query: str, book_list, limit: int = 25):
    """Return a ranked list of book titles similar to the query.

    Strategy:
      1. If RapidFuzz is available use token sort ratio (handles order, typos).
      2. Fallback to lightweight substring & startswith prioritisation.

    The function is intentionally fast for ~10k titles; RapidFuzz scoring on
    this size is easily sub‑50ms per keystroke.
    """
    if not query:
        return []

    q = query.strip().lower()
    if not q:
        return []

    if _HAVE_RAPIDFUZZ:
        results = process.extract(
            q,
            book_list,
            scorer=fuzz.WRatio,
            limit=limit,
            score_cutoff=55,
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


def get_recommendations(book_title, common_books_df, similarity_matrix, full_df):
    """
    Gets recommendations for a given book title.
    """
    if book_title not in common_books_df["Book-Title"].values:
        most_common = common_books_df.sample(3)["Book-Title"].values
        return "rare", most_common

    index = common_books_df[common_books_df["Book-Title"] == book_title][
        "index"
    ].values[0]

    similar_books = list(enumerate(similarity_matrix[index]))
    similar_books_sorted = sorted(similar_books, key=lambda x: x[1], reverse=True)[1:6]

    recommended_books = []
    for i in range(len(similar_books_sorted)):
        book_index = similar_books_sorted[i][0]
        recommended_books.append(
            common_books_df[common_books_df["index"] == book_index]["Book-Title"].item()
        )

    recommendation_details = []
    for book in recommended_books:
        img_url = common_books_df.loc[
            common_books_df["Book-Title"] == book, "Image-URL-L"
        ].iloc[0]

        author = common_books_df.loc[
            common_books_df["Book-Title"] == book, "Book-Author"
        ].iloc[0]
        avg_rating = full_df[full_df["Book-Title"] == book]["Book-Rating"].mean()
        recommendation_details.append(
            {
                "title": book,
                "image_url": img_url,
                "rating": round(avg_rating, 1),
                "author": author,
            }
        )

    return "success", recommendation_details


st.markdown(
    """
    <style>
    /* Import Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    * {
        font-family: 'Inter', sans-serif;
    }
    
    /* Dark mode background */
    .stApp {
        background: linear-gradient(to bottom, #0f0f0f 0%, #1a1a1a 100%);
    }
    
    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1400px;
    }
    
    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    
    /* Remove default Streamlit padding */
    .element-container {
        margin-bottom: 0 !important;
    }
    
    /* Button styling */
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
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    
    .stButton>button:hover {
        background: linear-gradient(135deg, #764ba2 0%, #667eea 100%);
        transform: translateY(-2px);
        box-shadow: 0 6px 30px rgba(102, 126, 234, 0.7);
    }
    
    .stButton>button:active {
        transform: translateY(0px);
    }
    
    /* Selectbox styling */
    .stSelectbox label {
        color: #e0e0e0 !important;
        font-weight: 600;
        font-size: 16px;
    }
    
    .stSelectbox > div > div {
        background-color: #262626;
        border-radius: 12px;
        border: 2px solid #404040;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.5);
        transition: all 0.3s ease;
        color: #e0e0e0;
    }
    
    .stSelectbox > div > div:hover {
        border-color: #667eea;
        box-shadow: 0 4px 12px rgba(102, 126, 234, 0.4);
    }
    
    /* Dropdown text color */
    .stSelectbox div[data-baseweb="select"] > div {
        color: #e0e0e0 !important;
    }
    
    /* Custom header styling */
    .main-title {
        text-align: center;
        color: #ffffff;
        font-size: 3rem;
        font-weight: 700;
        margin-bottom: 0.5rem;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }
    
    .main-subtitle {
        text-align: center;
        color: #b0b0b0;
        font-size: 1.1rem;
        margin-bottom: 2.5rem;
        font-weight: 400;
    }
    
    /* Book card container */
    .book-container {
        background: #1f1f1f;
        border-radius: 16px;
        padding: 16px;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.6);
        transition: all 0.3s ease;
        height: 100%;
        display: flex;
        flex-direction: column;
        border: 1px solid #333;
    }
    
    .book-container:hover {
        transform: translateY(-8px);
        box-shadow: 0 12px 30px rgba(102, 126, 234, 0.4);
        border-color: #667eea;
    }
    
    /* Book image styling */
    .book-container [data-testid="stImage"] {
        border-radius: 12px;
        overflow: hidden;
        margin-bottom: 12px;
    }
    
    .book-container img {
        border-radius: 12px;
        transition: transform 0.3s ease;
        width: 100%;
        height: auto;
    }
    
    .book-container:hover img {
        transform: scale(1.03);
    }
    
    /* Book title styling */
    .book-title {
        font-size: 14px;
        font-weight: 600;
        color: #ffffff;
        margin: 8px 0;
        line-height: 1.4;
        min-height: 40px;
        display: -webkit-box;
        -webkit-line-clamp: 2;
        -webkit-box-orient: vertical;
        overflow: hidden;
    }
    
    /* Author styling */
    .book-author {
        font-size: 12px;
        color: #a0a0a0;
        margin-bottom: 8px;
        font-style: italic;
    }
    
    /* Rating badge */
    .rating-badge {
        background: linear-gradient(135deg, #ffd93d 0%, #f6b93b 100%);
        color: #000000;
        padding: 6px 14px;
        border-radius: 20px;
        font-size: 12px;
        font-weight: 700;
        display: inline-block;
        box-shadow: 0 2px 8px rgba(246, 185, 59, 0.4);
    }
    
    /* Result section header */
    .result-section {
        background: #1f1f1f;
        padding: 24px;
        border-radius: 16px;
        margin-bottom: 24px;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.6);
        text-align: center;
        border: 1px solid #333;
    }
    
    .result-section h3 {
        color: #ffffff;
        font-weight: 600;
        margin: 0;
        font-size: 1.4rem;
    }
    
    /* Search container */
    .search-container {
        background: #1f1f1f;
        padding: 32px;
        border-radius: 16px;
        margin-bottom: 32px;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.6);
        border: 1px solid #333;
    }
    
    /* Spinner */
    .stSpinner > div {
        border-top-color: #667eea !important;
    }
    
    /* Warning and Info boxes */
    .stWarning, .stInfo {
        background: #1f1f1f;
        border-radius: 12px;
        border-left: 4px solid #667eea;
        padding: 16px;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.5);
        color: #e0e0e0;
    }
    
    .stWarning p, .stInfo p {
        color: #e0e0e0 !important;
    }
    
    /* Placeholder image styling */
    .image-placeholder {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        height: 280px;
        display: flex;
        align-items: center;
        justify-content: center;
        border-radius: 12px;
        margin-bottom: 12px;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.5);
    }
    
    .placeholder-icon {
        color: white;
        font-size: 72px;
        filter: drop-shadow(0 4px 8px rgba(0, 0, 0, 0.3));
    }
    
    /* Spacing adjustments */
    [data-testid="column"] {
        padding: 8px;
    }
    
    /* Remove extra spacing */
    .row-widget.stButton {
        margin-top: 16px;
    }
    
    /* Fix markdown text color */
    .stMarkdown {
        color: #e0e0e0;
    }
    
    /* Text input styling */
    .stTextInput > div > div > input {
        background-color: #262626;
        color: #e0e0e0;
        border: 2px solid #404040;
        border-radius: 12px;
        padding: 12px;
        font-size: 16px;
        transition: all 0.3s ease;
    }
    
    .stTextInput > div > div > input:focus {
        border-color: #667eea;
        box-shadow: 0 0 0 3px rgba(102, 126, 234, 0.2);
    }
    
    .stTextInput label {
        color: #e0e0e0 !important;
        font-weight: 600;
        font-size: 16px;
    }
    
    /* Suggestion box styling */
    .suggestion-box {
        background: #1f1f1f;
        border: 1px solid #404040;
        border-radius: 12px;
        padding: 12px;
        margin-top: 10px;
        max-height: 300px;
        overflow-y: auto;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.6);
    }
    
    .suggestion-item {
        padding: 10px 12px;
        color: #e0e0e0;
        cursor: pointer;
        border-radius: 8px;
        transition: all 0.2s ease;
        margin-bottom: 4px;
    }
    
    .suggestion-item:hover {
        background: #667eea;
        color: white;
    }
    
    /* Custom scrollbar */
    .suggestion-box::-webkit-scrollbar {
        width: 8px;
    }
    
    .suggestion-box::-webkit-scrollbar-track {
        background: #262626;
        border-radius: 10px;
    }
    
    .suggestion-box::-webkit-scrollbar-thumb {
        background: #667eea;
        border-radius: 10px;
    }
    </style>
""",
    unsafe_allow_html=True,
)

# Header
st.markdown(
    '<h1 class="main-title">📚 Book Recommendation System</h1>', unsafe_allow_html=True
)
st.markdown(
    '<p class="main-subtitle">Discover your next favorite book based on content similarity</p>',
    unsafe_allow_html=True,
)

## --- SEARCH & SELECTION UI ---
col1, col2, col3 = st.columns([1, 3, 1])
with col2:
    search_query = st.text_input(
        "🔍 Start typing a title (fuzzy search across ALL books):",
        placeholder="e.g. Pride and Prejudice",
        key="search_query",
    )

    popular_books = sorted(common_books["Book-Title"].tolist())

    # Decide candidate list
    if search_query:
        candidates = search_books(search_query, all_books, limit=30)
        if not candidates and len(search_query) >= 3:
            st.warning("No close matches found. Try refining your query.")
    else:
        candidates = popular_books[:30]  # initial curated list

    # If there is exactly one strong candidate and query fairly long -> preselect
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

    # Helpful hint / status line
    if search_query and candidates:
        st.caption(f"Showing {len(candidates)} fuzzy match(es) for: '{search_query}'")
    elif not search_query:
        st.caption("Showing popular books. Type to search the full catalogue (~10k).")
    
    # Hybrid weighting slider
    st.markdown("**⚖️ Recommendation Mix:**")
    content_weight = st.slider(
        "Content-Based ← → Collaborative",
        min_value=0.0,
        max_value=1.0,
        value=0.6,
        step=0.1,
        help="0 = Pure Collaborative (user ratings), 1 = Pure Content (book metadata)",
        key="content_weight"
    )
    col_a, col_b = st.columns(2)
    with col_a:
        st.caption(f"📝 Content: {int(content_weight*100)}%")
    with col_b:
        st.caption(f"👥 Collaborative: {int((1-content_weight)*100)}%")

    recommend_button = st.button(
        "✨ Find Similar Books", key="recommend_btn", disabled=selected_book is None
    )

st.markdown("<hr style='opacity:0.15;'>", unsafe_allow_html=True)

# Create a button to trigger the recommendation
if recommend_button:
    if selected_book:
        with st.spinner("Finding similar books using hybrid filtering..."):
            # Get hybrid recommendations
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
                f"        if status == "success":
            st.markdown(f"<h3 style='text-align: center; color: #ffffff; margin: 40px 0 30px 0; font-size: 1.4rem;'>🎯 Because you liked <strong>'{selected_book}'</strong>, you might also enjoy:</h3>", unsafe_allow_html=True)

            # Show explanation options
            col_exp1, col_exp2 = st.columns(2)
            with col_exp1:
                show_tokens = st.checkbox("Show shared tokens", value=False)
            with col_exp2:
                show_scores = st.checkbox("Show scoring details", value=True)
            
            # Use columns to display recommendations side-by-side
            cols = st.columns(5)
            for i, book in enumerate(result):",
                unsafe_allow_html=True,
            )

            # Use columns to display recommendations side-by-side
            cols = st.columns(5)
            for i, book in enumerate(result):
                with cols[i]:
                    # Open container div
                    st.markdown('<div class="book-container">', unsafe_allow_html=True)

                    try:
                        # Fetch and display the book cover image with proper error handling
                        headers = {
                            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
                        }
                        response = requests.get(
                            book["image_url"], headers=headers, timeout=5
                        )
                        response.raise_for_status()

                        img = Image.open(BytesIO(response.content))
                        st.image(img, use_container_width=True)

                    except Exception as e:
                        # Show a beautiful placeholder when image fails to load
                        st.markdown(
                            """
                            <div class="image-placeholder">
                                <span class="placeholder-icon">📚</span>
                            </div>
                        """,
                            unsafe_allow_html=True,
                        )

                    # Display book information
                    st.markdown(
                        f'                    # Display book information
                    st.markdown(f'<div class="book-title">{book["title"]}</div>', unsafe_allow_html=True)
                    st.markdown(f'<div class="book-author">by {book["author"]}</div>', unsafe_allow_html=True)
                    st.markdown(f'<div class="rating-badge">⭐ {book["rating"]}</div>', unsafe_allow_html=True)
                    
                    # Show scoring breakdown
                    if show_scores:
                        st.markdown(f"""
                            <div style='margin-top: 8px; font-size: 11px; color: #a0a0a0;'>
                                🎯 Hybrid: {book.get('hybrid_score', 0)}<br>
                                📝 Content: {book.get('content_score', 0)}<br>
                                👥 Collab: {book.get('collab_score', 0)}
                            </div>
                        """, unsafe_allow_html=True)
                    
                    if show_tokens and book.get("overlap"):
                        st.caption("🔗 " + ", ".join(book["overlap"][:4]))
                    
                    # Close container div
                    st.markdown('</div>', unsafe_allow_html=True)',
                        unsafe_allow_html=True,
                    )
                    st.markdown(
                        f'<div class="book-author">by {book["author"]}</div>',
                        unsafe_allow_html=True,
                    )
                    st.markdown(
                        f'<div class="rating-badge">⭐ {book["rating"]}</div>',
                        unsafe_allow_html=True,
                    )

                    # Close container div
                    st.markdown("</div>", unsafe_allow_html=True)

        elif status == "rare":
            st.warning(
                "⚠️ This book has very few ratings, so we can't provide specific recommendations."
            )
            st.info("**However, you may enjoy one of these popular books:**")
            for book_title in result:
                st.markdown(f"- **{book_title}**")
