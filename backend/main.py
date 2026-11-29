from fastapi import FastAPI, HTTPException
import uvicorn
import pandas as pd
from models.recommender import recommend_hybrid, recommend_by_content, recommend_by_movie_name, search_movies
from models.AI_translator import get_ai_recommendations

app = FastAPI()

MOVIES_PATH = "D:/Python_projects/Movie_recommendation_system/CineMatch/data/movies.dat"
RATINGS_PATH = "D:/Python_projects/Movie_recommendation_system/CineMatch/data/ratings.dat"
USERS_PATH = "D:/Python_projects/Movie_recommendation_system/CineMatch/data/users.dat"

movies = pd.read_csv(MOVIES_PATH,
                     sep= "::",
                     engine= "python",
                     encoding= 'latin-1',
                     names= ["MovieID", "Title", "Genres"])

ratings = pd.read_csv(RATINGS_PATH, sep= "::", engine= "python",
names=["UserID", "MovieID", "Rating", "Timestamp"])

users = pd.read_csv(USERS_PATH, sep= "::", engine= "python", 
names = ["UserID", "Gender", "Age", "Occupation", "Zip-code"])

year_column = movies['Title'].str.extract(r'\((\d{4})\)').astype(int)
year_column = year_column.rename(columns={0: "Year"})
movies = pd.concat([movies, year_column], axis= 1)

movies_dict = movies.to_dict(orient= 'records')

@app.get("/")
def welcome_msg():
    return "Welcome to CineMatch API!"

@app.get("/movies/{movie_id}")
def movies_dict_function(movie_id: int):
    movie = movies[movies['MovieID'] == movie_id]

    if movie.empty:
        return "Movie Not Found"

    return movie.to_dict(orient="records")[0]

@app.get("/search")
def get_movie_name(name: str):
    result = movies[movies['Title'].str.contains(name, case= False, na= False)]

    if result.empty:
        raise HTTPException(status_code= 404, detail= "Movie Not Found")

    result = result.to_dict(orient= "records")

    return result

@app.get("/recommend/movie/{movie_id}")
def recommend_movies(movie_id: int):
    id_movie = movies[movies['MovieID'] == movie_id]

    if id_movie.empty:
        raise HTTPException(status_code=404 , detail= "Movie Not Found")

    recommended_movies = recommend_by_content(movie_id= movie_id)

    return recommended_movies.to_dict(orient= 'records')

@app.get("/recommend/name/{movie_name}")
def recommend_movies_by_name(movie_name: str):
    movie = movies[movies['Title'].str.contains(movie_name, na= False, case= False)]

    if movie.empty:
        raise HTTPException(status_code=404 , detail= "Movie Not Found")

    recommended_movies = recommend_by_movie_name(movie_name= movie_name)

    return recommended_movies.to_dict(orient= 'records')

@app.get("/recommend/user/{user_id}")
def recommend_movies_based_on_user(user_id: int):

    recommended_movies = recommend_hybrid(user_id= user_id)

    if isinstance(recommended_movies, str):
        raise HTTPException(status_code=404, detail=recommended_movies)

    return recommended_movies.to_dict(orient= 'records')

@app.get("/movie_search")
def movie_search(movie_name: str):

    result = search_movies(movie_name)

    if isinstance(result, str):
        raise HTTPException(
            status_code=404,
            detail=result
        )

    return result.to_dict(orient="records")

@app.get("/movie_recommendation")
def recommendation_for_movie(movie_id: int, n: int = 10):
    result = recommend_by_movie_name(movie_id, n)
    return result.to_dict(orient= 'records')

@app.get("/ai_recommendation")
def ai_recommendation(question: str):
    result = get_ai_recommendations(question= question)
    return result