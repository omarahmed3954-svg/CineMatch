import pandas as pd
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
from sklearn.model_selection import train_test_split

MOVIES_PATH = "D:/Python_projects/Movie_recommendation_system/CineMatch/data/movies.dat"
RATINGS_PATH = "D:/Python_projects/Movie_recommendation_system/CineMatch/data/ratings.dat"
USERS_PATH = "D:/Python_projects/Movie_recommendation_system/CineMatch/data/users.dat"

movies = pd.read_csv(MOVIES_PATH, sep="::",
                     engine="python", encoding='latin-1',
                     names=['MovieID', "Title", "Genres"])
ratings = pd.read_csv(RATINGS_PATH, sep="::",
                      engine='python',
                      names=["UserID", "MovieID", "Rating", "Timestamp"])
users = pd.read_csv(USERS_PATH, sep="::", engine="python",
                    names=["UserID", "Gender", "Age", "Occupation", "Zip-code"])


genere_splitter = movies['Genres'].str.split("|")

mlb = MultiLabelBinarizer()

binary_matrix = mlb.fit_transform(genere_splitter)

genre_splitter = cosine_similarity(binary_matrix)

year_column = movies['Title'].str.extract(r'\((\d{4})\)').astype(int)
year_column = year_column.rename(columns={0: "Year"})

movies = pd.concat([movies, year_column], axis=1)

year_in_numpy = np.array(movies['Year'])

result = year_in_numpy[:, np.newaxis] - year_in_numpy[np.newaxis, :]

result = np.abs(result)

similarity_score_year = np.exp(-result / 10)

combined_similarity = (0.8 * genre_splitter) + (0.2 * similarity_score_year)

train, test = train_test_split(ratings, test_size=0.2, random_state=42)

def search_movies(movie_name: str):
    movie = movies[movies['Title'].str.lower() == movie_name.lower()]

    if movie.empty:
        movie = movies[movies['Title'].str.contains(movie_name, na= False, case= False, regex= False)]
        if movie.empty:
            return 'Movie not found'

    return movie

def recommend_by_movie_name(movie_id: int, n: int = 10):

    id = movies[movies['MovieID'] == movie_id]

    if id.empty:
        return 'Movie not found'        

    index = id.index[0]

    sorted_list = combined_similarity[index].argsort()[::-1]

    del_postion = np.where(sorted_list == index)[0][0]

    sorted_list = np.delete(sorted_list, del_postion)

    high_scores = sorted_list[:n]

    similarity_score = combined_similarity[index][high_scores]

    recommended_movies = movies.iloc[high_scores].copy()

    recommended_movies['Similarity Score'] = similarity_score

    return recommended_movies

def recommend_by_content(movie_id: int, n=10):
    id_movie = movies[movies['MovieID'] == movie_id]

    if id_movie.empty:
        return 'Movie Not Found'

    index = id_movie.index[0]

    sorted_list = combined_similarity[index].argsort()[::-1]

    movie_position = np.where(sorted_list == index)[0][0]

    sorted_list = np.delete(sorted_list, movie_position)

    high_scores = sorted_list[:n]

    recommended_movies = movies.iloc[high_scores].copy()

    return recommended_movies


ratings_reshaped = train.pivot_table(values="Rating", columns="MovieID",
                                     index="UserID")

ratings_reshaped = ratings_reshaped.fillna(0)

user_similarity = cosine_similarity(ratings_reshaped)


def recommend_by_collaborative(user_id: int, n=10):

    if user_id not in ratings_reshaped.index:
        return "User Not Found"

    index = ratings_reshaped.index.get_loc(user_id)

    user_list = user_similarity[index].argsort()[::-1]

    del_position = np.where(user_list == index)[0][0]

    user_list = np.delete(user_list, del_position)

    high_users_similarity = user_list[:n]

    similar_user_id = ratings_reshaped.index[high_users_similarity]

    similarity_score = user_similarity[index][high_users_similarity]

    similar_users_ratings = train[train['UserID'].isin(similar_user_id)]

    watched_movies = train[train['UserID'] == user_id]['MovieID']

    recommendations = similar_users_ratings[
        ~similar_users_ratings['MovieID'].isin(watched_movies)
    ]

    average_rating = recommendations.groupby('MovieID')['Rating'].mean()

    average_rating = average_rating.reset_index(name='Average Rating')

    rating_counts = recommendations.groupby('MovieID')['Rating'].count()

    rating_counts = rating_counts[rating_counts >= 3]

    average_rating = average_rating[average_rating['MovieID'].isin(rating_counts.index)]

    average_rating = average_rating.sort_values(ascending=False, by= 'Average Rating')

    top_movies = average_rating.head(n)

    recommendations = movies[movies['MovieID'].isin(top_movies['MovieID'])]

    recommendations = recommendations.merge(top_movies, on='MovieID')

    return recommendations


average_rating = train.groupby('MovieID')['Rating'].mean()

average_rating = average_rating.reset_index(name="Average Rating")

ratings_count = train.groupby('MovieID')['Rating'].count()

ratings_count = ratings_count.reset_index(name='Number of Ratings')

popularity = average_rating.merge(ratings_count, on='MovieID')


# Calculate the global average rating
C = train['Rating'].mean()


# Calculate the 75th percentile of rating counts
M = popularity['Number of Ratings'].quantile(0.75)


# Calculate the weighted rating
V = popularity['Number of Ratings']
R = popularity['Average Rating']

popularity['Weighted Rating'] = (
    (V / (V + M)) * R
    + (M / (V + M)) * C
)


# Sort movies by weighted rating
popularity = popularity.sort_values(
    by='Weighted Rating',
    ascending=False
)


# Add movie details
popularity = popularity.merge(movies, on='MovieID')


def recommend_by_content_user(user_id: int, n=10):
    liked_movies = train[(train['UserID'] == user_id) & (train['Rating'] >= 4)]

    liked_movies_id = liked_movies['MovieID']

    liked_movies_indices = movies[movies['MovieID'].isin(liked_movies_id)].index

    content_score = combined_similarity[liked_movies_indices, :]

    content_score = content_score.mean(axis=0)

    watched_movie_ids = train[train['UserID'] == user_id]['MovieID']

    unwatched_movie_indices = movies[~movies['MovieID'].isin(watched_movie_ids)].index

    unwatched_scores = content_score[unwatched_movie_indices]

    sorted_position = unwatched_scores.argsort()[::-1]

    top_movie_indices = unwatched_movie_indices[sorted_position][:n]

    top_movies = movies.iloc[top_movie_indices].copy()

    top_similarity_scores = unwatched_scores[sorted_position][:n]

    top_movies['Similarity Score'] = top_similarity_scores

    return top_movies

def min_max_normalize(df, input_column, output_column):
    col_min = df[input_column].min()
    col_max = df[input_column].max()

    if col_min == col_max:
        df[output_column] = 0
    else:
        df[output_column] = (df[input_column] - col_min) / (col_max - col_min)

    return df

def recommend_hybrid(user_id: int, n= 10):
    if user_id not in ratings_reshaped.index:
        return 'User Not Found'
    content_results = recommend_by_content_user(user_id, n)

    collaborative_results = recommend_by_collaborative(user_id, n)

    popularity_results = popularity.head(n).copy()

    content_results = min_max_normalize(content_results, input_column= 'Similarity Score', output_column= 'Normalized Content Score')
    collaborative_results = min_max_normalize(collaborative_results, input_column= 'Average Rating', output_column= 'Normalized Collaborative Score')
    popularity_results = min_max_normalize(popularity_results, input_column= 'Weighted Rating', output_column= 'Normalized Popularity Score')

    all_list = content_results.merge(
    collaborative_results,
    on='MovieID',
    how='outer'
)

    all_list = all_list.merge(
        popularity_results,
        on='MovieID',
        how='outer'
    )

    score_columns = [
    'Normalized Content Score',
    'Normalized Collaborative Score',
    'Normalized Popularity Score'
]

    all_list[score_columns] = all_list[score_columns].fillna(0)

    all_list['Hybrid Score'] = (
    0.4 * all_list['Normalized Content Score'] +
    0.4 * all_list['Normalized Collaborative Score'] +
    0.2 * all_list['Normalized Popularity Score']
)
    top_recommendations = all_list.nlargest(n, 'Hybrid Score')

    final_recommendation = top_recommendations[
        ['MovieID',
        'Normalized Content Score',
        'Normalized Collaborative Score',
        'Normalized Popularity Score',
        'Hybrid Score']

    ]

    final_recommendation = final_recommendation.merge(movies[['MovieID', 'Title', 'Genres', 'Year']], on= 'MovieID', how= 'left')

    final_recommendation = final_recommendation.sort_values(ascending= False, by= 'Hybrid Score')

    return final_recommendation

def filter_movies_by_preferences(preferences):
    filtered_movies = movies.copy()

    genres = preferences.get('genres', [])

    if genres:
        filtered_movies = filtered_movies[filtered_movies['Genres'].apply(
            lambda movie_genres: any(
                genre in movie_genres.split("|")
                for genre in genres
            )
        )]


    min_year = preferences.get('min_year')
    max_year = preferences.get('max_year')

    if min_year is not None and max_year is not None:
        filtered_movies = filtered_movies[filtered_movies['Year'] >= min_year]
        filtered_movies = filtered_movies[filtered_movies['Year'] <= max_year]

    ranked_movies = filtered_movies.merge(popularity[['MovieID', 'Weighted Rating']], on= 'MovieID', how= 'inner')

    ranked_movies = ranked_movies.sort_values(by= 'Weighted Rating', ascending= False)

    n = preferences.get('number_of_recommendations', 10)

    return ranked_movies.head(n)

#print(recommend_by_movie_name("Extreme Measures"))




def recommend_from_preferences(preferences):

    n = preferences.get('number_of_recommendations', 10)

    if preferences['similar_movie']:

        similar_movie = search_movies(preferences['similar_movie'])

        if isinstance(similar_movie, str):
            return similar_movie

        # Prefer an exact title match
        exact_match = similar_movie[
            similar_movie['Title'].str.lower()
            == preferences['similar_movie'].lower()
        ]

        if not exact_match.empty:
            selected_movie_id = exact_match.iloc[0]['MovieID']

        elif len(similar_movie) == 1:
            selected_movie_id = similar_movie.iloc[0]['MovieID']

        else:
            # Select the most-rated matching movie
            matching_ids = similar_movie['MovieID']

            rating_counts = ratings[
                ratings['MovieID'].isin(matching_ids)
            ]['MovieID'].value_counts()

            selected_movie_id = rating_counts.idxmax()

        # Get recommendations using the selected MovieID
        result = recommend_by_movie_name(
            movie_id=selected_movie_id,
            n=len(movies)
        )

        if isinstance(result, str):
            return result

        genres = preferences.get('genres', [])

        if genres:
            result = result[
                result['Genres'].apply(
                    lambda movie_genres: any(
                        genre in movie_genres.split('|')
                        for genre in genres
                    )
                )
            ]

        min_year = preferences.get('min_year')
        max_year = preferences.get('max_year')

        if min_year is not None:
            result = result[result['Year'] >= min_year]

        if max_year is not None:
            result = result[result['Year'] <= max_year]

        result = result.head(n)

    else:
        result = filter_movies_by_preferences(
            preferences=preferences
        )

    return result