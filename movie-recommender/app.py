import streamlit as st
import pandas as pd
import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# --- TMDB Setup ---
TMDB_API_KEY = "393b79371554ea2b6bcd80d3cb7964c7"  # your key
TMDB_SEARCH_URL = "https://api.themoviedb.org/3/search/movie"
TMDB_IMG_BASE = "https://image.tmdb.org/t/p/w500"

# --- Load Dataset ---
@st.cache_data
def load_data():
    return pd.read_csv("movies.csv")

movies = load_data()

# --- Similarity Matrix ---
@st.cache_resource
def create_similarity_matrix(movies):
    movies['combined'] = movies['genre'].fillna('') + " " + movies['description'].fillna('')
    tfidf = TfidfVectorizer(stop_words='english')
    tfidf_matrix = tfidf.fit_transform(movies['combined'])
    return cosine_similarity(tfidf_matrix, tfidf_matrix)

cosine_sim = create_similarity_matrix(movies)

# --- Poster Fetcher ---
@st.cache_data
def get_poster_url(movie_title):
    try:
        response = requests.get(TMDB_SEARCH_URL, params={"api_key": TMDB_API_KEY, "query": movie_title})
        data = response.json()
        if data.get("results"):
            poster_path = data["results"][0].get("poster_path")
            if poster_path:
                return TMDB_IMG_BASE + poster_path
    except:
        pass
    return None

# --- Recommendation Function ---
def recommend(movie_title, num_recommendations=9):
    if movie_title not in movies['title'].values:
        return pd.DataFrame()
    idx = movies[movies['title'] == movie_title].index[0]
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = sim_scores[1:num_recommendations+1]
    movie_indices = [i[0] for i in sim_scores]
    return movies.iloc[movie_indices]

# --- Streamlit UI ---
st.set_page_config(page_title="Movie Recommender", page_icon="🎬", layout="wide")
st.title("🎬 Movie Recommender")
st.caption("Find similar movies based on what you like!")

search_query = st.text_input("Search for a movie:")

if search_query:
    matched_movies = movies[movies['title'].str.contains(search_query, case=False, na=False)]
    if matched_movies.empty:
        st.warning("No matching movies found.")
    else:
        selected_movie = st.selectbox("Select a movie:", matched_movies['title'].values)
        if st.button("Recommend"):
            recommendations = recommend(selected_movie)
            if recommendations.empty:
                st.warning("No recommendations found.")
            else:
                st.subheader(f"Movies similar to **{selected_movie}**:")
                cols_per_row = 5
                for i in range(0, len(recommendations), cols_per_row):
                    cols = st.columns(cols_per_row)
                    for col, (_, row) in zip(cols, recommendations.iloc[i:i+cols_per_row].iterrows()):
                        with col:
                            poster_url = get_poster_url(row['title'])
                            if poster_url:
                                st.image(poster_url, use_container_width=True)
                            st.markdown(f"**{row['title']}**")
                            st.caption(row['genre'])
