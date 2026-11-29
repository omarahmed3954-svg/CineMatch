import datetime
import glob
import html
import json
import os
import re
import time
import pandas as pd
import requests
import streamlit as st


# ---------------------------------------------------------
# 1. APP CONFIGURATION
# ---------------------------------------------------------

st.set_page_config(
    page_title="CineMatch",
    page_icon="🎬",
    layout="wide"
)

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")
PAGES = ["Home", "Explore", "My List", "Search"]

EXAMPLE_PROMPTS = [
    "Feel-good comedies from the 1990s",
    "Dark sci-fi thrillers with a twist",
    "Best war movies ever made",
    "Animated films the whole family will love",
]


# ---------------------------------------------------------
# 2. SESSION STATE
# ---------------------------------------------------------

DEFAULT_STATE = {
    "current_page": "Home",
    "explore_recommendations": [],
    "search_results": [],
    "search_recommendations": [],
    "search_rec_error": None,
    "recommendations_for_movie_id": None,
}

for key, value in DEFAULT_STATE.items():
    if key not in st.session_state:
        st.session_state[key] = value


def set_page(page):
    """Navigation callback."""
    st.session_state.current_page = page


def go_similar(movie):
    """Jump to Search with this movie preselected, so similar movies load."""
    st.session_state.current_page = "Search"
    st.session_state.search_results = [movie]
    st.session_state.search_recommendations = []
    st.session_state.search_rec_error = None
    st.session_state.recommendations_for_movie_id = None
    st.session_state.pop("selected_search_movie", None)


def use_example(text):
    """Fill the Explore box with an example and run it."""
    st.session_state.explore_query = text
    st.session_state.auto_explore = True


# ---------------------------------------------------------
# 3. FILE PATHS AND WATCHLIST FUNCTIONS
# ---------------------------------------------------------

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WATCHLIST_FILE = os.path.join(PROJECT_ROOT, "data", "watchlist.json")


def _json_default(value):
    """Convert numpy/pandas scalars to plain Python values for JSON."""
    return value.item() if hasattr(value, "item") else str(value)


def load_watchlist():
    """Load saved movies from the JSON watchlist."""
    if not os.path.exists(WATCHLIST_FILE):
        return []

    try:
        with open(WATCHLIST_FILE, "r", encoding="utf-8") as file:
            movies = json.load(file)

        return movies if isinstance(movies, list) else []

    except (json.JSONDecodeError, OSError):
        return []


def _write_watchlist(movies):
    """Atomically write the watchlist: temp file first, then replace."""
    tmp_file = WATCHLIST_FILE + ".tmp"

    try:
        os.makedirs(os.path.dirname(WATCHLIST_FILE), exist_ok=True)

        with open(tmp_file, "w", encoding="utf-8") as file:
            json.dump(
                movies,
                file,
                indent=4,
                ensure_ascii=False,
                default=_json_default
            )

        os.replace(tmp_file, WATCHLIST_FILE)
        return True

    except OSError:
        return False


def save_to_watchlist(movie):
    """Save one movie. Returns 'added', 'duplicate', or 'error'."""
    movie_id = movie.get("MovieID")

    if movie_id is None:
        return "error"

    watchlist = load_watchlist()

    if any(str(saved.get("MovieID")) == str(movie_id) for saved in watchlist):
        return "duplicate"

    clean = {k: v for k, v in movie.items() if k != "Similarity Score"}
    watchlist.append(clean)

    return "added" if _write_watchlist(watchlist) else "error"


def remove_from_watchlist(movie_id):
    """Remove a movie from the watchlist using its MovieID."""
    watchlist = load_watchlist()

    updated = [m for m in watchlist if str(m.get("MovieID")) != str(movie_id)]

    if len(updated) == len(watchlist):
        return False

    return _write_watchlist(updated)


def add_with_feedback(movie):
    """Save a movie and tell the user what happened."""
    status = save_to_watchlist(movie)

    if status == "added":
        st.toast("Movie added to My List!")
    elif status == "duplicate":
        st.toast("Already in My List.")
    else:
        st.error("Couldn't save this movie. Please try again.")


# ---------------------------------------------------------
# 4. DATASET (MovieLens .dat files)
# ---------------------------------------------------------

def find_data_file(name):
    """Find a dataset file anywhere inside the project folder."""
    pattern = os.path.join(PROJECT_ROOT, "**", name)
    matches = [
        path for path in glob.glob(pattern, recursive=True)
        if "site-packages" not in path and ".venv" not in path
    ]
    return matches[0] if matches else None


@st.cache_data(show_spinner="Loading the MovieLens dataset...")
def load_dataset():
    """Load movies + ratings and compute per-movie stats.

    Raises on failure, so errors are never cached.
    """
    movies_path = find_data_file("movies.dat")
    ratings_path = find_data_file("ratings.dat")

    if not movies_path or not ratings_path:
        raise FileNotFoundError(
            "movies.dat and/or ratings.dat were not found inside the project folder."
        )

    movies = pd.read_csv(
        movies_path,
        sep="::",
        engine="python",
        header=None,
        names=["MovieID", "Title", "Genres"],
        encoding="latin-1"
    )

    # Single-character separator lets pandas use the fast C parser.
    # Fields: UserID : "" : MovieID : "" : Rating : "" : Timestamp
    ratings = pd.read_csv(
        ratings_path,
        sep=":",
        header=None,
        usecols=[0, 2, 4],
        names=["UserID", "MovieID", "Rating"],
        encoding="latin-1"
    )

    stats = (
        ratings.groupby("MovieID")["Rating"]
        .agg(AvgRating="mean", NumRatings="count")
        .reset_index()
    )

    movies = movies.merge(stats, on="MovieID", how="left")
    movies["NumRatings"] = movies["NumRatings"].fillna(0).astype(int)

    global_mean = float(ratings["Rating"].mean())
    movies["AvgRating"] = movies["AvgRating"].fillna(global_mean)

    # Weighted rating (IMDb-style): pulls movies with few ratings toward the
    # global average, so a 5.0 from 3 people doesn't beat a 4.5 from 3,000.
    rated = movies.loc[movies["NumRatings"] > 0, "NumRatings"]
    min_votes = float(rated.quantile(0.80))
    v = movies["NumRatings"]
    r = movies["AvgRating"]
    movies["Score"] = (v / (v + min_votes)) * r + (min_votes / (v + min_votes)) * global_mean

    movies["Year"] = (
        pd.to_numeric(
            movies["Title"].str.extract(r"\((\d{4})\)\s*$")[0],
            errors="coerce"
        )
        .fillna(0)
        .astype(int)
    )

    all_genres = sorted(
        {g for genres in movies["Genres"].dropna() for g in str(genres).split("|")}
    )

    summary = {
        "movies": len(movies),
        "ratings": len(ratings),
        "users": int(ratings["UserID"].nunique()),
        "genres": len(all_genres),
        "genre_list": all_genres,
    }

    return {"movies": movies, "summary": summary}


def get_dataset():
    """Returns (data, error). Exactly one is None."""
    try:
        return load_dataset(), None
    except (OSError, ValueError, KeyError) as error:
        return None, str(error)


@st.cache_data(show_spinner=False)
def _rating_lookup():
    data = load_dataset()
    movies = data["movies"]
    return {
        int(movie_id): (float(avg), int(count))
        for movie_id, avg, count in zip(
            movies["MovieID"], movies["AvgRating"], movies["NumRatings"]
        )
    }


def rating_lookup():
    """MovieID -> (average rating, number of ratings). Empty if no dataset."""
    try:
        return _rating_lookup()
    except (OSError, ValueError, KeyError):
        return {}


def row_to_movie(row):
    """Turn a dataset row into the same dict shape the backend returns."""
    return {
        "MovieID": int(row["MovieID"]),
        "Title": row["Title"],
        "Genres": row["Genres"],
        "Year": int(row["Year"]),
    }


def df_to_movies(df):
    return [row_to_movie(row) for _, row in df.iterrows()]


# ---------------------------------------------------------
# 5. TMDB (posters, backdrops, overviews)
# ---------------------------------------------------------

def clean_title(title):
    """Turn a MovieLens title like 'Matrix, The (1999)' into 'The Matrix'."""
    title = re.sub(r"\s*\(\d{4}\)\s*$", "", str(title))   # trailing year
    title = re.sub(r"\s*\([^)]*\)\s*$", "", title)         # alternate title
    match = re.match(r"^(.*), (The|A|An)$", title)
    return f"{match.group(2)} {match.group(1)}" if match else title


@st.cache_data(show_spinner=False, ttl=86400)
def _fetch_tmdb(title, year, access_token):
    """Look up a movie on TMDB. Returns a dict, or None if nothing found.

    Network errors are NOT caught here, so Streamlit never caches a
    temporary failure as 'no result'.
    """
    params = {"query": clean_title(title)}

    if year and int(year) > 0:
        params["year"] = int(year)

    response = requests.get(
        "https://api.themoviedb.org/3/search/movie",
        headers={
            "Authorization": f"Bearer {access_token}",
            "accept": "application/json"
        },
        params=params,
        timeout=6
    )
    response.raise_for_status()
    results = response.json().get("results", [])

    chosen = None

    if "year" in params:
        for result in results:
            release = result.get("release_date") or ""
            if result.get("poster_path") and release.startswith(str(params["year"])):
                chosen = result
                break

    if chosen is None:
        for result in results:
            if result.get("poster_path"):
                chosen = result
                break

    if chosen is None:
        return None

    poster = chosen.get("poster_path")
    backdrop = chosen.get("backdrop_path")

    return {
        "poster": "https://image.tmdb.org/t/p/w500" + poster if poster else None,
        "backdrop": "https://image.tmdb.org/t/p/w1280" + backdrop if backdrop else None,
        "overview": chosen.get("overview") or "",
    }


def tmdb_lookup(title, year):
    """Safe wrapper. Returns a details dict or None. Backs off if TMDB is down."""
    try:
        access_token = st.secrets["TMDB_ACCESS_TOKEN"]
    except (KeyError, FileNotFoundError):
        return None

    if time.time() < st.session_state.get("tmdb_pause_until", 0):
        return None

    try:
        details = _fetch_tmdb(title, year, access_token)
        st.session_state.tmdb_failures = 0
        return details

    except (requests.exceptions.RequestException, ValueError):
        failures = st.session_state.get("tmdb_failures", 0) + 1
        st.session_state.tmdb_failures = failures

        # Two failures in a row: stop hammering a dead connection for a minute.
        if failures >= 2:
            st.session_state.tmdb_pause_until = time.time() + 60
            st.session_state.tmdb_failures = 0

        return None


def get_movie_poster(title, year):
    details = tmdb_lookup(title, year)
    return details.get("poster") if details else None


# ---------------------------------------------------------
# 6. API HELPER
# ---------------------------------------------------------

def call_api(path, params=None, timeout=30):
    """Call the backend. Returns (data, error); exactly one is None."""
    try:
        response = requests.get(
            f"{API_URL}{path}",
            params=params,
            timeout=timeout
        )
        response.raise_for_status()
        return response.json(), None

    except requests.exceptions.Timeout:
        return None, "The request took too long. Please try again."

    except requests.exceptions.ConnectionError:
        return None, "CineMatch couldn't connect to the server. Is the backend running?"

    except requests.exceptions.HTTPError:
        return None, "The server returned an error. Please try again."

    except (requests.exceptions.RequestException, ValueError):
        return None, "CineMatch received an unexpected response. Please try again."


def extract_recommendations(result):
    """Accept either a dict with 'recommendations' or a plain list."""
    if isinstance(result, dict):
        recommendations = result.get("recommendations", [])
    else:
        recommendations = result

    return recommendations if isinstance(recommendations, list) else []


# ---------------------------------------------------------
# 7. STYLING
# ---------------------------------------------------------

CSS = """
.stApp { background: #0B1722; color: #E6EDF3; }
header[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer { visibility: hidden; }
.block-container { padding-top: 1.5rem; max-width: 1400px; }
h1, h2, h3, h4 { color: #FFFFFF; }

/* ---------- navigation ---------- */
[class*="st-key-nav_"] button {
    border-radius: 999px;
    background: transparent;
    border: 1px solid #1C3044;
    color: #C9D6E2;
    font-weight: 600;
}
[class*="st-key-nav_"] button:hover { border-color: #65B6D5; color: #FFFFFF; }
[class*="st-key-nav_"] button[data-testid="stBaseButton-primary"] {
    background: #65B6D5;
    border-color: #65B6D5;
    color: #0B1722;
}
[class*="st-key-nav_"] button[data-testid="stBaseButton-primary"] p { color: #0B1722; }
.logo { font-size: 30px; font-weight: 800; color: #FFFFFF; letter-spacing: -0.5px; }
.logo span { color: #65B6D5; }

/* ---------- hero ---------- */
.st-key-hero {
    background-color: #0B1722;
    background-image: linear-gradient(135deg, #0B1722 0%, #16384F 100%);
    background-size: cover;
    background-position: center 20%;
    background-repeat: no-repeat;
    border-radius: 18px;
    padding: 48px;
    min-height: 460px;
    box-sizing: border-box;
    border: 1px solid #1C3044;
}
.hero-eyebrow { color: #65B6D5; font-weight: 700; letter-spacing: 3px; font-size: 12px; }
.hero-title { font-size: 52px; font-weight: 800; color: #FFFFFF; line-height: 1.1; margin: 4px 0 6px; }
.hero-desc { color: #DCE6EF; max-width: 580px; line-height: 1.7; font-size: 16px; }
.chips { display: flex; flex-wrap: wrap; gap: 8px; margin: 4px 0; }
.chip {
    background: rgba(101, 182, 213, 0.15);
    border: 1px solid rgba(101, 182, 213, 0.4);
    color: #BFE4F2;
    border-radius: 999px;
    padding: 3px 12px;
    font-size: 12px;
    font-weight: 600;
}
.chip-solid { background: #65B6D5; color: #0B1722; border-color: #65B6D5; }
.st-key-hero_add button {
    background: #65B6D5; border: none; border-radius: 8px; font-weight: 700;
}
.st-key-hero_add button p { color: #0B1722; }
.st-key-hero_add button:hover { background: #8ACDE5; }
.st-key-hero_similar button {
    background: rgba(255, 255, 255, 0.12);
    border: 1px solid rgba(255, 255, 255, 0.3);
    border-radius: 8px;
    font-weight: 600;
}
.st-key-hero_similar button p { color: #FFFFFF; }
.st-key-hero_similar button:hover { background: rgba(255, 255, 255, 0.22); }

/* ---------- stats strip ---------- */
.stats { display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin: 22px 0 6px; }
.stat { background: #111F2D; border: 1px solid #1C3044; border-radius: 14px; padding: 16px 18px; }
.stat-num { font-size: 28px; font-weight: 800; color: #FFFFFF; }
.stat-label { color: #8FA3B5; font-size: 13px; letter-spacing: 0.5px; }

/* ---------- section headings ---------- */
.section-title { font-size: 24px; font-weight: 800; color: #FFFFFF; margin-top: 30px; }
.section-sub { color: #8FA3B5; font-size: 14px; margin-bottom: 12px; }
.page-title { font-size: 38px; font-weight: 800; color: #FFFFFF; margin-top: 10px; }
.page-sub { color: #8FA3B5; font-size: 16px; margin-bottom: 18px; }

/* ---------- movie cards ---------- */
[class*="st-key-card_"] {
    background: #111F2D;
    border: 1px solid #1C3044;
    border-radius: 14px;
    padding: 10px;
    transition: transform 0.15s ease, border-color 0.15s ease;
}
[class*="st-key-card_"]:hover { transform: translateY(-3px); border-color: #65B6D5; }
[class*="st-key-card_"] img { border-radius: 8px; }
[class*="st-key-card_"] button {
    background: #16283A;
    border: 1px solid #24405A;
    border-radius: 8px;
    min-height: 36px;
    padding: 2px 6px;
}
[class*="st-key-card_"] button p { color: #E6EDF3; font-size: 13px; }
[class*="st-key-card_"] button:hover { border-color: #65B6D5; }
.poster-ph {
    aspect-ratio: 2 / 3;
    display: flex; align-items: center; justify-content: center;
    background: #0E1B28; border-radius: 8px; font-size: 40px; color: #2C4560;
}
.mc-title {
    font-weight: 700; color: #FFFFFF; font-size: 15px; line-height: 1.3;
    margin-top: 6px; min-height: 2.6em;
    display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical; overflow: hidden;
}
.mc-meta { color: #65B6D5; font-size: 13px; font-weight: 600; margin-top: 2px; }
.mc-sub { color: #8FA3B5; font-size: 12px; margin: 2px 0 8px; }
"""

st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)


def section(title, subtitle=""):
    sub = f"<div class='section-sub'>{html.escape(subtitle)}</div>" if subtitle else ""
    st.markdown(
        f"<div class='section-title'>{html.escape(title)}</div>{sub}",
        unsafe_allow_html=True
    )


def page_header(title, subtitle):
    st.markdown(
        f"<div class='page-title'>{html.escape(title)}</div>"
        f"<div class='page-sub'>{html.escape(subtitle)}</div>",
        unsafe_allow_html=True
    )


# ---------------------------------------------------------
# 8. REUSABLE MOVIE CARD + GRID
# ---------------------------------------------------------

def display_movie_card(movie, button_key, show_similarity=False, removable=False):
    """Poster, title, rating from the dataset, and action buttons."""
    with st.container(key=f"card_{button_key}"):
        title = movie.get("Title", "Unknown title")
        year = movie.get("Year") or 0
        poster = get_movie_poster(title, year)

        if poster:
            st.image(poster, width="stretch")
        else:
            st.markdown("<div class='poster-ph'>🎬</div>", unsafe_allow_html=True)

        # Rating info comes from YOUR dataset, even for backend results.
        meta_parts = []

        try:
            avg, count = rating_lookup().get(int(movie.get("MovieID")), (None, None))
        except (TypeError, ValueError):
            avg, count = None, None

        if avg is not None and count:
            meta_parts.append(f"⭐ {avg:.1f} ({count:,})")

        if show_similarity and movie.get("Similarity Score") is not None:
            try:
                meta_parts.append(f"{float(movie['Similarity Score']):.0%} match")
            except (TypeError, ValueError):
                pass

        genres = [g for g in str(movie.get("Genres", "")).split("|") if g][:3]
        sub_parts = ([str(year)] if year else []) + [" / ".join(genres)] if genres else ([str(year)] if year else [])

        st.markdown(
            f"<div class='mc-title'>{html.escape(clean_title(title))}</div>"
            f"<div class='mc-meta'>{html.escape(' · '.join(meta_parts)) or '&nbsp;'}</div>"
            f"<div class='mc-sub'>{html.escape(' · '.join(sub_parts))}</div>",
            unsafe_allow_html=True
        )

        if removable:
            if st.button("Remove", key=button_key, width="stretch"):
                if remove_from_watchlist(movie.get("MovieID")):
                    st.toast("Movie removed from My List.")
                    st.rerun()
                else:
                    st.warning("This movie could not be removed.")
        else:
            add_col, similar_col = st.columns(2)

            with add_col:
                if st.button("♡ Add", key=button_key, width="stretch"):
                    add_with_feedback(movie)

            with similar_col:
                st.button(
                    "Similar",
                    key=f"{button_key}_sim",
                    width="stretch",
                    on_click=go_similar,
                    args=(movie,)
                )


def movie_grid(movies, prefix, per_row=5, show_similarity=False, removable=False):
    """Render movies in aligned rows of `per_row` cards."""
    for start in range(0, len(movies), per_row):
        cols = st.columns(per_row)

        for offset, movie in enumerate(movies[start:start + per_row]):
            with cols[offset]:
                display_movie_card(
                    movie,
                    button_key=f"{prefix}_{start + offset}_{movie.get('MovieID', '')}",
                    show_similarity=show_similarity,
                    removable=removable
                )


# ---------------------------------------------------------
# 9. NAVIGATION
# ---------------------------------------------------------

left_col, right_col = st.columns([2, 5], vertical_alignment="center")

with left_col:
    st.markdown("<div class='logo'>Cine<span>Match</span></div>", unsafe_allow_html=True)

with right_col:
    nav_cols = st.columns(len(PAGES))

    for col, page in zip(nav_cols, PAGES):
        with col:
            st.button(
                page,
                key=f"nav_{page}",
                width="stretch",
                type="primary" if st.session_state.current_page == page else "secondary",
                on_click=set_page,
                args=(page,)
            )


# ---------------------------------------------------------
# 10. HOME PAGE
# ---------------------------------------------------------

if st.session_state.current_page == "Home":

    data, data_error = get_dataset()

    if data_error:
        st.error(
            "CineMatch couldn't load the MovieLens dataset, so the home page has "
            "nothing to show."
        )
        st.code(data_error)
        st.info(
            "The app looks for `movies.dat` and `ratings.dat` (MovieLens `::` format) "
            "anywhere inside your project folder."
        )
        st.stop()

    movies_df = data["movies"]
    summary = data["summary"]

    # ----- hero: a highly rated movie from YOUR dataset, rotating daily -----
    candidates = (
        movies_df[movies_df["Year"] > 0]
        .sort_values("Score", ascending=False)
        .head(25)
    )
    featured = candidates.iloc[datetime.date.today().toordinal() % len(candidates)]
    featured_movie = row_to_movie(featured)
    details = tmdb_lookup(featured["Title"], featured["Year"]) or {}

    if details.get("backdrop"):
        st.markdown(
            "<style>.st-key-hero{background-image:"
            "linear-gradient(to top,rgba(11,23,34,.97) 0%,transparent 60%),"
            "linear-gradient(to right,rgba(11,23,34,.95) 0%,rgba(11,23,34,.7) 45%,rgba(11,23,34,.15) 100%),"
            f"url('{details['backdrop']}');}}</style>",
            unsafe_allow_html=True
        )

    overview = details.get("overview") or (
        f"Rated {featured['AvgRating']:.1f} out of 5 by "
        f"{int(featured['NumRatings']):,} viewers in the dataset."
    )
    if len(overview) > 320:
        overview = overview[:317].rsplit(" ", 1)[0] + "..."

    hero_chips = "".join(
        f"<span class='chip'>{html.escape(g)}</span>"
        for g in str(featured["Genres"]).split("|")
    )

    with st.container(key="hero"):
        st.markdown("<div class='hero-eyebrow'>FEATURED TODAY</div>", unsafe_allow_html=True)
        st.markdown(
            f"<div class='hero-title'>{html.escape(clean_title(featured['Title']))}</div>",
            unsafe_allow_html=True
        )
        st.markdown(
            "<div class='chips'>"
            f"<span class='chip chip-solid'>⭐ {featured['AvgRating']:.1f}</span>"
            f"<span class='chip'>{int(featured['Year'])}</span>"
            f"{hero_chips}"
            "</div>",
            unsafe_allow_html=True
        )
        st.markdown(f"<div class='hero-desc'>{html.escape(overview)}</div>", unsafe_allow_html=True)

        hero_a, hero_b, _ = st.columns([2, 2, 6])

        with hero_a:
            if st.button("♡ Add to My List", key="hero_add", width="stretch"):
                add_with_feedback(featured_movie)

        with hero_b:
            st.button(
                "More like this",
                key="hero_similar",
                width="stretch",
                on_click=go_similar,
                args=(featured_movie,)
            )

    # ----- stats strip -----
    st.markdown(
        "<div class='stats'>"
        f"<div class='stat'><div class='stat-num'>{summary['movies']:,}</div><div class='stat-label'>MOVIES</div></div>"
        f"<div class='stat'><div class='stat-num'>{summary['ratings']:,}</div><div class='stat-label'>RATINGS</div></div>"
        f"<div class='stat'><div class='stat-num'>{summary['users']:,}</div><div class='stat-label'>VIEWERS</div></div>"
        f"<div class='stat'><div class='stat-num'>{summary['genres']}</div><div class='stat-label'>GENRES</div></div>"
        "</div>",
        unsafe_allow_html=True
    )

    rest = movies_df[movies_df["MovieID"] != featured["MovieID"]]

    # ----- top rated -----
    section(
        "Top Rated",
        "Highest average rating, adjusted so movies with only a few votes can't cheat."
    )
    movie_grid(df_to_movies(rest.sort_values("Score", ascending=False).head(5)), "top")

    # ----- most popular -----
    section("Most Popular", "The movies people in the dataset rated the most.")
    movie_grid(df_to_movies(rest.sort_values("NumRatings", ascending=False).head(5)), "pop")

    # ----- explore by genre / decade -----
    section("Explore by Genre", "Pick a genre and a decade. Best movies first.")

    genre_options = ["All"] + summary["genre_list"]

    if hasattr(st, "pills"):
        genre = st.pills(
            "Genre",
            genre_options,
            default="All",
            selection_mode="single",
            label_visibility="collapsed",
            key="home_genre"
        ) or "All"
    else:
        genre = st.selectbox("Genre", genre_options, key="home_genre")

    decades = sorted(
        movies_df.loc[movies_df["Year"] > 0, "Year"].floordiv(10).mul(10).unique()
    )
    decade_options = ["Any decade"] + [f"{int(d)}s" for d in decades]

    decade_col, _ = st.columns([1, 4])

    with decade_col:
        decade = st.selectbox("Decade", decade_options, key="home_decade")

    filtered = rest

    if genre != "All":
        filtered = filtered[
            filtered["Genres"].apply(lambda g: genre in str(g).split("|"))
        ]

    if decade != "Any decade":
        start_year = int(decade[:-1])
        filtered = filtered[
            (filtered["Year"] >= start_year) & (filtered["Year"] < start_year + 10)
        ]

    if filtered.empty:
        st.info("No movies match that combination. Try another genre or decade.")
    else:
        movie_grid(
            df_to_movies(filtered.sort_values("Score", ascending=False).head(10)),
            "genre"
        )


# ---------------------------------------------------------
# 11. EXPLORE PAGE
# ---------------------------------------------------------

elif st.session_state.current_page == "Explore":

    page_header(
        "Explore Movies",
        "Describe what you're in the mood for and the AI will find it."
    )

    query = st.text_area(
        "What are you looking for?",
        key="explore_query",
        placeholder="Example: Recommend 5 romantic movies from the 1990s..."
    )

    find_clicked = st.button("Find My Movies", type="primary")
    auto_run = st.session_state.pop("auto_explore", False)

    st.caption("Or try one of these:")
    example_cols = st.columns(len(EXAMPLE_PROMPTS))

    for col, prompt in zip(example_cols, EXAMPLE_PROMPTS):
        with col:
            st.button(
                prompt,
                key=f"example_{prompt}",
                width="stretch",
                on_click=use_example,
                args=(prompt,)
            )

    if find_clicked or auto_run:
        if not query.strip():
            st.warning("Search CineMatch by typing a word or phrase in the box.")
        else:
            st.session_state.explore_recommendations = []

            with st.spinner("CineMatch is finding your perfect movies..."):
                result, error = call_api(
                    "/ai_recommendation",
                    params={"question": query},
                    timeout=90
                )

            if error:
                st.error(error)
            else:
                recommendations = extract_recommendations(result)
                st.session_state.explore_recommendations = recommendations

                if not recommendations:
                    st.info("No recommendations found. Try rephrasing your request.")
                else:
                    message = result.get("message") if isinstance(result, dict) else None
                    st.success(message or "Here are your recommendations!")

    if st.session_state.explore_recommendations:
        section("Your Recommendations")
        movie_grid(
            st.session_state.explore_recommendations,
            "explore",
            show_similarity=True
        )


# ---------------------------------------------------------
# 12. MY LIST PAGE
# ---------------------------------------------------------

elif st.session_state.current_page == "My List":

    watchlist = load_watchlist()

    page_header(
        "My List",
        f"{len(watchlist)} saved movie{'s' if len(watchlist) != 1 else ''}"
        if watchlist else "Your saved movies will show up here."
    )

    if not watchlist:
        st.info("Your list is empty. Explore CineMatch and save movies you love! 🎬")
        st.button(
            "Browse movies",
            key="empty_list_browse",
            on_click=set_page,
            args=("Home",)
        )
    else:
        movie_grid(watchlist, "remove", removable=True)


# ---------------------------------------------------------
# 13. SEARCH PAGE
# ---------------------------------------------------------

elif st.session_state.current_page == "Search":

    page_header("Search Movies", "Find a movie, then discover what's similar to it.")

    movie_name = st.text_input("Movie title", placeholder="Example: Toy Story")

    if st.button("Search", type="primary"):
        if not movie_name.strip():
            st.warning("Type a movie title first.")
        else:
            st.session_state.search_results = []
            st.session_state.search_recommendations = []
            st.session_state.search_rec_error = None
            st.session_state.recommendations_for_movie_id = None
            st.session_state.pop("selected_search_movie", None)

            with st.spinner("Searching for movies..."):
                final_result, error = call_api(
                    "/movie_search",
                    params={"movie_name": movie_name},
                    timeout=20
                )

            if error:
                st.error(error)
            elif isinstance(final_result, list) and final_result:
                st.session_state.search_results = final_result
            else:
                st.warning("Movie not found. Try another title.")

    if st.session_state.search_results:

        section("Matching Movies")
        movie_grid(st.session_state.search_results, "search")

        section("Choose a Movie", "Pick one to see similar movies.")

        selected_movie = st.selectbox(
            "Select a movie to discover similar movies:",
            st.session_state.search_results,
            format_func=lambda m: clean_title(m.get("Title", "Unknown title")),
            key="selected_search_movie"
        )

        movie_id = selected_movie.get("MovieID")

        # Fetch only when the selected MovieID changes. The ID is stored BEFORE
        # the call so a failed request isn't retried on every rerun.
        if movie_id is not None and movie_id != st.session_state.recommendations_for_movie_id:

            st.session_state.recommendations_for_movie_id = movie_id
            st.session_state.search_recommendations = []
            st.session_state.search_rec_error = None

            with st.spinner("Finding movies similar to your selection..."):
                recommendation_result, error = call_api(f"/recommend/movie/{movie_id}")

            if error:
                st.session_state.search_rec_error = error
            else:
                st.session_state.search_recommendations = extract_recommendations(
                    recommendation_result
                )

        if st.session_state.search_rec_error:
            st.error(st.session_state.search_rec_error)

        elif st.session_state.search_recommendations:
            section(f"Similar to {clean_title(selected_movie.get('Title', 'This Movie'))}")
            movie_grid(
                st.session_state.search_recommendations,
                "searchrec",
                show_similarity=True
            )

        else:
            st.info("No recommendations found for this movie.")