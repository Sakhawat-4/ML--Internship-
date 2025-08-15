import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from collections import defaultdict

# Load the MovieLens 100K dataset
# Download from: https://www.kaggle.com/datasets/prajitdatta/movielens-100k-dataset
# Or use the following code to load it directly from the web
import zipfile
import os
import requests

def download_movielens_100k():
    url = "http://files.grouplens.org/datasets/movielens/ml-100k.zip"
    response = requests.get(url, stream=True)
    with open("ml-100k.zip", "wb") as f:
        for chunk in response.iter_content(chunk_size=1024):
            if chunk:
                f.write(chunk)
    
    with zipfile.ZipFile("ml-100k.zip", "r") as zip_ref:
        zip_ref.extractall(".")
    
    os.remove("ml-100k.zip")

if not os.path.exists("ml-100k"):
    print("Downloading MovieLens 100K dataset...")
    download_movielens_100k()

# Load the data
ratings = pd.read_csv(
    "ml-100k/u.data",
    sep="\t",
    names=["user_id", "movie_id", "rating", "timestamp"],
    encoding="latin-1",
)

movies = pd.read_csv(
    "ml-100k/u.item",
    sep="|",
    names=[
        "movie_id", "title", "release_date", "video_release_date", "IMDb_URL",
        "unknown", "Action", "Adventure", "Animation", "Children's", "Comedy",
        "Crime", "Documentary", "Drama", "Fantasy", "Film-Noir", "Horror",
        "Musical", "Mystery", "Romance", "Sci-Fi", "Thriller", "War", "Western"
    ],
    encoding="latin-1",
    usecols=range(24)
)

# Merge ratings with movie titles
data = pd.merge(ratings, movies[["movie_id", "title"]], on="movie_id")

# Create user-item matrix
user_item_matrix = data.pivot_table(index="user_id", columns="title", values="rating")

# Normalize the ratings by subtracting the user mean
user_mean_ratings = user_item_matrix.mean(axis=1)
user_item_matrix_normalized = user_item_matrix.sub(user_mean_ratings, axis=0)

# Fill NaN values with 0 (meaning no rating)
user_item_matrix_normalized = user_item_matrix_normalized.fillna(0)

# Compute user similarity matrix using cosine similarity
user_similarity = cosine_similarity(user_item_matrix_normalized)
user_similarity_df = pd.DataFrame(
    user_similarity,
    index=user_item_matrix_normalized.index,
    columns=user_item_matrix_normalized.index
)

def recommend_movies(user_id, n_recommendations=5):
    """
    Recommend movies for a given user based on user similarity
    """
    # Get the similarity scores for the user
    sim_scores = user_similarity_df[user_id]
    
    # Get the user's rated movies
    user_rated = user_item_matrix.loc[user_id].dropna().index
    
    # Calculate weighted ratings from similar users
    similar_users = sim_scores.sort_values(ascending=False)[1:11].index  # Top 10 similar users
    recommendations = defaultdict(float)
    
    for similar_user in similar_users:
        similarity = sim_scores[similar_user]
        if similarity <= 0:
            continue
            
        # Get movies rated by the similar user but not by our target user
        similar_user_ratings = user_item_matrix.loc[similar_user].dropna()
        unseen_movies = similar_user_ratings.index.difference(user_rated)
        
        for movie in unseen_movies:
            recommendations[movie] += similar_user_ratings[movie] * similarity
    
    # Sort movies by weighted rating
    recommended_movies = sorted(recommendations.items(), key=lambda x: x[1], reverse=True)
    
    return recommended_movies[:n_recommendations]

def evaluate_precision_at_k(user_id, k=5, test_size=0.2):
    """
    Evaluate the recommendation system using precision@k
    """
    # Split the user's ratings into train and test
    user_ratings = data[data["user_id"] == user_id]
    train, test = train_test_split(user_ratings, test_size=test_size, random_state=42)
    
    # Create a temporary user-item matrix without the test ratings
    temp_data = data[~data.index.isin(test.index)]
    temp_user_item_matrix = temp_data.pivot_table(index="user_id", columns="title", values="rating")
    
    # Normalize and fill NaN
    temp_user_mean = temp_user_item_matrix.mean(axis=1)
    temp_user_item_matrix_normalized = temp_user_item_matrix.sub(temp_user_mean, axis=0).fillna(0)
    
    # Compute similarity
    temp_user_similarity = cosine_similarity(temp_user_item_matrix_normalized)
    temp_user_similarity_df = pd.DataFrame(
        temp_user_similarity,
        index=temp_user_item_matrix_normalized.index,
        columns=temp_user_item_matrix_normalized.index
    )
    
    # Get recommendations
    sim_scores = temp_user_similarity_df[user_id]
    similar_users = sim_scores.sort_values(ascending=False)[1:11].index  # Top 10 similar users
    
    recommendations = defaultdict(float)
    user_rated_train = train["title"].unique()
    
    for similar_user in similar_users:
        similarity = sim_scores[similar_user]
        if similarity <= 0:
            continue
            
        similar_user_ratings = temp_user_item_matrix.loc[similar_user].dropna()
        unseen_movies = similar_user_ratings.index.difference(user_rated_train)
        
        for movie in unseen_movies:
            recommendations[movie] += similar_user_ratings[movie] * similarity
    
    recommended_movies = sorted(recommendations.items(), key=lambda x: x[1], reverse=True)[:k]
    recommended_titles = [movie[0] for movie in recommended_movies]
    
    # Get actual high-rated movies from test set
    test_high_rated = test[test["rating"] >= 4]["title"].tolist()
    
    # Calculate precision@k
    relevant_recommendations = len(set(recommended_titles) & set(test_high_rated))
    precision = relevant_recommendations / k
    
    return precision

# Example usage
if __name__ == "__main__":
    # Get a random user for demonstration
    random_user = np.random.choice(user_item_matrix.index)
    print(f"\nGenerating recommendations for user {random_user}")
    
    # Get recommendations
    recommendations = recommend_movies(random_user, 5)
    print("\nTop 5 Recommended Movies:")
    for i, (movie, score) in enumerate(recommendations, 1):
        print(f"{i}. {movie} (score: {score:.2f})")
    
    # Evaluate precision@5
    precision = evaluate_precision_at_k(random_user, 5)
    print(f"\nPrecision@5 for user {random_user}: {precision:.2f}")