import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from surprise import Dataset, Reader, KNNBasic

def load_dataset():
    """
    Loads the movie and rating datasets from the 'ml-latest-small' directory.
    We need both files to build the content-based and collaborative filtering models.
    """
    print("Loading datasets...")
    try:
        movie_data = pd.read_csv('ml-latest-small/movies.csv')
        rating_data = pd.read_csv('ml-latest-small/ratings.csv')
    except FileNotFoundError:
        print("Error: Could not find the dataset files. Please ensure 'ml-latest-small/movies.csv' and 'ratings.csv' exist.")
        return None, None
        
    return movie_data, rating_data

def process_content_model(movie_df):
    """
    Builds the content-based recommendation model.
    I'm using TF-IDF Vectorizer to convert the genre text into numbers, 
    so we can calculate how similar movies are to each other.
    """
    # mixing the genres into a single string for the vectorizer
    # The dataset uses pipes '|' to separate genres, replacing them with spaces
    movie_df['processed_genres'] = movie_df['genres'].str.replace('|', ' ')
    
    # Initialize TF-IDF - removing english stop words just in case, though genres usually don't have them
    tfidf_vectorizer = TfidfVectorizer(stop_words='english')
    
    # Create the matrix where rows are movies and columns are genres
    tfidf_matrix = tfidf_vectorizer.fit_transform(movie_df['processed_genres'])
    
    # Calculate the cosine similarity between all movies
    similarity_matrix = cosine_similarity(tfidf_matrix, tfidf_matrix)
    
    return similarity_matrix

def get_content_recommendations(movie_title, similarity_matrix, movie_df, num_recommendations=5):
    """
    Finds movies similar to the given title based on the similarity matrix we built.
    """
    # First, find the index of the movie in our dataframe
    try:
        # getting the index of the movie that matches the title
        indices = movie_df.index[movie_df['title'] == movie_title].tolist()
        if not indices:
             return [f"Sorry, I couldn't find '{movie_title}' in the dataset."]
        movie_idx = indices[0]
        
    except IndexError:
        return [f"Sorry, I couldn't find '{movie_title}' in the dataset."]
    
    # Get the similarity scores for this movie with all other movies
    similarity_scores = list(enumerate(similarity_matrix[movie_idx]))
    
    # Sort them: highest similarity first. 
    # We skip the first one ([1:]) because the most similar movie is the movie itself!
    sorted_scores = sorted(similarity_scores, key=lambda x: x[1], reverse=True)[1:num_recommendations+1]
    
    # Get the indices of the top movies
    top_movie_indices = [score[0] for score in sorted_scores]
    
    # Return the titles of these recommended movies
    return movie_df['title'].iloc[top_movie_indices]

def train_user_model(rating_df):
    """
    Uses the Surprise library to train a collaborative filtering model.
    This looks at user ratings to find similar users.
    """
    # The Reader is needed by Surprise to parse the rating scale
    reader = Reader(rating_scale=(0.5, 5))
    
    # Load data from our pandas dataframe
    data = Dataset.load_from_df(rating_df[['userId', 'movieId', 'rating']], reader)
    
    # Creating a full trainset to use all data for training
    trainset = data.build_full_trainset()
    
    # We'll use KNNBasic - a simple nearest neighbors algorithm
    # utilizing cosine similarity on user-based data
    print("Configuring the KNN algorithm...")
    sim_options = {'name': 'cosine', 'user_based': True}
    algo = KNNBasic(sim_options=sim_options)
    
    print("Training the collaborative filtering model...")
    algo.fit(trainset)
    
    return algo

if __name__ == "__main__":
    # --- Step 1: Data Loading ---
    print("--- Step 1: Preparing Data ---")
    movies_df, ratings_df = load_dataset()
    
    if movies_df is not None:
        print(f"I found {len(movies_df)} movies and {len(ratings_df)} user ratings.")
        
        # --- Step 2: Content-Based Filtering ---
        print("\n--- Step 2: Content-Based Recommender (Genres) ---")
        print("Building the model based on movie genres...")
        content_sim_matrix = process_content_model(movies_df)
        
        # Let's test with a different movie this time
        my_favorite_movie = 'Matrix, The (1999)'
        print(f"Finding recommendations for: {my_favorite_movie}")
        
        recommendations = get_content_recommendations(my_favorite_movie, content_sim_matrix, movies_df)
        print("Here are the top 5 movies you might like:")
        for i, title in enumerate(recommendations, 1):
            print(f"{i}. {title}")
        
        # --- Step 3: Collaborative Filtering ---
        print("\n--- Step 3: Collaborative Filtering Recommender (User Ratings) ---")
        cf_model = train_user_model(ratings_df)
        
        # Let's predict what a specific user might rate a movie
        # Picking a random user (User 1) and a movie (Movie 1 - Toy Story)
        test_user_id = 1
        test_movie_id = 1
        
        print(f"\nPredicting rating for User {test_user_id} on Movie ID {test_movie_id}...")
        prediction = cf_model.predict(test_user_id, test_movie_id)
        print(f"Estimated Score: {prediction.est:.2f}/5.00")
