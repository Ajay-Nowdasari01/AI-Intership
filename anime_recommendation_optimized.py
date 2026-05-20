import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics.pairwise import cosine_similarity
import warnings
warnings.filterwarnings('ignore')

class AnimeRecommendationSystem:
    """
    Optimized Content-Based Anime Recommendation System
    Uses TF-IDF vectorization with cosine similarity for fast recommendations
    """
    
    def __init__(self, csv_path, use_top_n=5000):
        """
        Initialize the recommendation system
        Args:
            csv_path: Path to anime dataset
            use_top_n: Use top N anime by popularity for faster processing
        """
        print("📂 Loading anime dataset...")
        self.df = pd.read_csv(csv_path)
        self.df = self.df.dropna(subset=['genres', 'title'])
        
        # Use top anime by members/popularity for faster processing
        self.df = self.df.nlargest(use_top_n, 'members').reset_index(drop=True)
        
        self.similarity_matrix = None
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
        
        print(f"✓ Data ready! Processing anime features...\n")
        
    def build_similarity_matrix(self):
        """Build similarity matrix using TF-IDF and cosine similarity"""
        print("🔨 Building similarity matrix (this may take a moment)...")
        
        # TF-IDF vectorization with optimized parameters
        self.tfidf_vectorizer = TfidfVectorizer(
            max_features=300, 
            stop_words='english',
            min_df=2,
            max_df=0.8
        )
        feature_matrix = self.tfidf_vectorizer.fit_transform(self.df['combined_features'])
        
        # Calculate cosine similarity
        self.similarity_matrix = cosine_similarity(feature_matrix)
        
        # Normalize scores for weighting
        scaler = MinMaxScaler()
        score_normalized = scaler.fit_transform(self.df[['score']])
        
        # Combine content similarity with rating weight
        self.similarity_matrix = (0.75 * self.similarity_matrix + 
                                  0.25 * np.dot(score_normalized, score_normalized.T))
        
        print("✓ Similarity matrix built!\n")
        
    def recommend(self, anime_title, n_recommendations=5):
        """
        Get top N anime recommendations based on a given anime
        
        Args:
            anime_title (str): Name of the anime to base recommendations on
            n_recommendations (int): Number of recommendations to return
            
        Returns:
            DataFrame: Top N similar anime with similarity scores
        """
        if self.similarity_matrix is None:
            self.build_similarity_matrix()
        
        # Find anime index (case-insensitive search)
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
        
        # Get similarity scores
        sim_scores = list(enumerate(self.similarity_matrix[anime_idx]))
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
        
        # Get top recommendations (excluding the anime itself)
        recommendations = sim_scores[1:n_recommendations+1]
        anime_indices = [i[0] for i in recommendations]
        scores = [i[1] for i in recommendations]
        
        # Create recommendation dataframe
        rec_df = self.df.iloc[anime_indices][['title', 'genres', 'themes', 'score', 'type']].copy()
        rec_df['similarity_score'] = scores
        
        return rec_df
    
    def get_anime_by_genre(self, genre, n=10):
        """Get top rated anime from a specific genre"""
        matching = self.df[self.df['genres'].str.contains(genre, case=False, na=False)]
        if len(matching) == 0:
            print(f"❌ No anime found with genre '{genre}'")
            return None
        
        top_anime = matching.nlargest(n, 'score')[['title', 'genres', 'score', 'type', 'year']]
        return top_anime
    
    def get_statistics(self):
        """Display dataset statistics"""
        print("📈 Dataset Statistics:")
        print(f"   Total anime: {len(self.df)}")
        print(f"   Average score: {self.df['score'].mean():.2f}")
        print(f"   Score range: {self.df['score'].min():.1f} - {self.df['score'].max():.1f}")
        print(f"   Most common type: {self.df['type'].mode()[0]}")
        print()


def main():
    """Main function to demonstrate the recommendation system"""
    
    # Initialize the system (using top 5000 anime for speed)
    rec_system = AnimeRecommendationSystem('anime_dataset.csv', use_top_n=5000)
    rec_system.get_statistics()
    
    # Example 1: Get recommendations based on Cowboy Bebop
    print("="*70)
    print("EXAMPLE 1: Recommendations based on 'Cowboy Bebop'")
    print("="*70)
    recommendations = rec_system.recommend('Cowboy Bebop', n_recommendations=5)
    if recommendations is not None:
        for idx, row in recommendations.iterrows():
            print(f"{idx+1}. {row['title']}")
            print(f"   Score: {row['score']:.1f} | Similarity: {row['similarity_score']:.1%}")
            print(f"   Genres: {row['genres']}\n")
    
    # Example 2: Get recommendations based on another anime
    print("="*70)
    print("EXAMPLE 2: Recommendations based on 'Trigun'")
    print("="*70)
    recommendations = rec_system.recommend('Trigun', n_recommendations=5)
    if recommendations is not None:
        for idx, row in recommendations.iterrows():
            print(f"{idx+1}. {row['title']}")
            print(f"   Score: {row['score']:.1f} | Similarity: {row['similarity_score']:.1%}")
            print(f"   Genres: {row['genres']}\n")
    
    # Example 3: Top Action anime
    print("="*70)
    print("EXAMPLE 3: Top-rated Action Anime")
    print("="*70)
    action_anime = rec_system.get_anime_by_genre('Action', n=8)
    if action_anime is not None:
        print(action_anime.to_string())


if __name__ == "__main__":
    main()
