import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MinMaxScaler
from sklearn.neighbors import NearestNeighbors
import warnings
warnings.filterwarnings('ignore')

class AnimeRecommendationAdvanced:
    """
    Advanced Anime Recommendation System using KNN
    Efficiently handles large datasets without loading full similarity matrix
    Algorithm: Content-Based with K-Nearest Neighbors
    """
    
    def __init__(self, csv_path, use_top_n=None):
        """
        Initialize the recommendation system
        Args:
            csv_path: Path to anime dataset
            use_top_n: Limit dataset size (None = use all data)
        """
        print("📂 Loading anime dataset...")
        self.df = pd.read_csv(csv_path)
        self.df = self.df.dropna(subset=['genres', 'title'])
        
        # Limit to popular anime if specified
        if use_top_n:
            self.df = self.df.nlargest(use_top_n, 'members').reset_index(drop=True)
        else:
            self.df = self.df.reset_index(drop=True)
        
        self.knn_model = None
        self.feature_matrix = None
        self.tfidf_vectorizer = None
        self.prepare_data()
        
    def prepare_data(self):
        """Prepare and process data for recommendations"""
        print(f"🔄 Preparing {len(self.df)} anime...")
        
        # Fill missing values
        self.df['themes'] = self.df['themes'].fillna('General')
        self.df['demographics'] = self.df['demographics'].fillna('General')
        self.df['score'] = self.df['score'].fillna(self.df['score'].mean())
        self.df['type'] = self.df['type'].fillna('Unknown')
        
        # Create combined feature column
        self.df['combined_features'] = (
            self.df['genres'].astype(str) + ' ' +
            self.df['themes'].astype(str) + ' ' +
            self.df['demographics'].astype(str)
        )
        
        print(f"✓ Data ready! Processing features...\n")
        
    def build_knn_model(self):
        """Build KNN model using TF-IDF features"""
        print("🔨 Building KNN model (memory-efficient)...")
        
        # TF-IDF vectorization
        self.tfidf_vectorizer = TfidfVectorizer(
            max_features=300, 
            stop_words='english',
            min_df=2,
            max_df=0.8
        )
        self.feature_matrix = self.tfidf_vectorizer.fit_transform(self.df['combined_features'])
        
        # Add score component to features
        scaler = MinMaxScaler()
        score_normalized = scaler.fit_transform(self.df[['score']])
        
        # Combine TF-IDF with score (keeping it sparse for efficiency)
        # Weight: 80% content features, 20% score
        self.feature_matrix = self.feature_matrix.multiply(0.8)
        score_matrix = score_normalized * 0.2
        
        # Build KNN model with cosine distance
        self.knn_model = NearestNeighbors(
            n_neighbors=100,  # Search for nearest 100
            metric='cosine',
            n_jobs=-1  # Use all cores
        )
        self.knn_model.fit(self.feature_matrix)
        
        print("✓ KNN model ready!\n")
        
    def recommend(self, anime_title, n_recommendations=5):
        """
        Get top N anime recommendations using KNN
        
        Args:
            anime_title (str): Name of the anime
            n_recommendations (int): Number of recommendations
            
        Returns:
            DataFrame: Top similar anime
        """
        if self.knn_model is None:
            self.build_knn_model()
        
        # Find anime index
        anime_idx = None
        for idx, title in enumerate(self.df['title']):
            if anime_title.lower() in title.lower():
                anime_idx = idx
                break
        
        if anime_idx is None:
            print(f"❌ Anime '{anime_title}' not found")
            return None
        
        input_anime = self.df.iloc[anime_idx]
        print(f"🎬 Input anime: {input_anime['title']}")
        print(f"   Genres: {input_anime['genres']}")
        print(f"   Score: {input_anime['score']:.1f}\n")
        print("🔍 Top Recommendations:\n")
        
        # Query KNN model
        # Add 1 to n_recommendations to account for the input anime itself
        distances, indices = self.knn_model.kneighbors(
            self.feature_matrix[anime_idx],
            n_neighbors=n_recommendations + 1
        )
        
        # Skip the first result (the anime itself)
        indices = indices[0][1:]
        distances = distances[0][1:]
        
        # Convert distances to similarity scores (1 - distance)
        similarity_scores = 1 - distances
        
        # Create recommendation dataframe
        rec_df = self.df.iloc[indices][['title', 'genres', 'themes', 'score', 'type']].copy()
        rec_df['similarity_score'] = similarity_scores
        rec_df = rec_df.reset_index(drop=True)
        
        return rec_df
    
    def get_anime_by_genre(self, genre, n=10):
        """Get top rated anime from a specific genre"""
        matching = self.df[self.df['genres'].str.contains(genre, case=False, na=False)]
        if len(matching) == 0:
            print(f"❌ No anime found with genre '{genre}'")
            return None
        
        top_anime = matching.nlargest(n, 'score')[['title', 'genres', 'score', 'type', 'year']]
        return top_anime
    
    def get_similar_anime(self, anime_title, n=5):
        """Simple wrapper for recommend"""
        return self.recommend(anime_title, n)
    
    def get_statistics(self):
        """Display dataset statistics"""
        print("📈 Dataset Statistics:")
        print(f"   Total anime: {len(self.df)}")
        print(f"   Average score: {self.df['score'].mean():.2f}")
        print(f"   Score range: {self.df['score'].min():.1f} - {self.df['score'].max():.1f}")
        print(f"   Most common type: {self.df['type'].mode()[0]}")
        print(f"   Recommendation Algorithm: K-Nearest Neighbors (KNN)")
        print(f"   Distance Metric: Cosine Similarity\n")


def main():
    """Main function to demonstrate the recommendation system"""
    
    # Initialize with all data (KNN handles it efficiently)
    rec_system = AnimeRecommendationAdvanced('anime_dataset.csv')
    rec_system.get_statistics()
    
    # Example 1: Cowboy Bebop recommendations
    print("="*70)
    print("EXAMPLE 1: Recommendations based on 'Cowboy Bebop'")
    print("="*70)
    recommendations = rec_system.recommend('Cowboy Bebop', n_recommendations=5)
    if recommendations is not None:
        for idx, row in recommendations.iterrows():
            print(f"{idx+1}. {row['title']}")
            print(f"   Score: {row['score']:.1f} | Similarity: {row['similarity_score']:.1%}")
            print(f"   Genres: {row['genres']}\n")
    
    # Example 2: Trigun recommendations
    print("="*70)
    print("EXAMPLE 2: Recommendations based on 'Trigun'")
    print("="*70)
    recommendations = rec_system.recommend('Trigun', n_recommendations=5)
    if recommendations is not None:
        for idx, row in recommendations.iterrows():
            print(f"{idx+1}. {row['title']}")
            print(f"   Score: {row['score']:.1f} | Similarity: {row['similarity_score']:.1%}")
            print(f"   Genres: {row['genres']}\n")
    
    # Example 3: Top Romance anime
    print("="*70)
    print("EXAMPLE 3: Top-rated Romance Anime")
    print("="*70)
    romance_anime = rec_system.get_anime_by_genre('Romance', n=8)
    if romance_anime is not None:
        print(romance_anime.to_string())
    print()
    
    # Example 4: Psycho-Thriller recommendations
    print("="*70)
    print("EXAMPLE 4: Recommendations based on 'Psycho-Pass' (if available)")
    print("="*70)
    recommendations = rec_system.recommend('Psycho-Pass', n_recommendations=5)
    if recommendations is not None:
        for idx, row in recommendations.iterrows():
            print(f"{idx+1}. {row['title']}")
            print(f"   Score: {row['score']:.1f} | Similarity: {row['similarity_score']:.1%}")
            print(f"   Genres: {row['genres']}\n")


if __name__ == "__main__":
    main()
