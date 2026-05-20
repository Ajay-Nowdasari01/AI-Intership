import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics.pairwise import cosine_similarity
import warnings
warnings.filterwarnings('ignore')

class AnimeRecommendationSystem:
    """
    Content-Based Anime Recommendation System using sklearn
    Recommends anime based on genres, themes, demographics, and ratings
    """
    
    def __init__(self, csv_path):
        """Initialize the recommendation system"""
        self.df = pd.read_csv(csv_path)
        self.df = self.df.dropna(subset=['genres', 'title'])
        self.similarity_matrix = None
        self.prepare_data()
        
    def prepare_data(self):
        """Prepare and process data for recommendations"""
        print("🔄 Preparing anime data...")
        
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
        
        print(f"✓ Data prepared. Total anime: {len(self.df)}")
        
    def build_similarity_matrix(self):
        """Build similarity matrix using TF-IDF and cosine similarity"""
        print("🔨 Building similarity matrix...")
        
        # TF-IDF vectorization
        tfidf = TfidfVectorizer(max_features=500, stop_words='english')
        feature_matrix = tfidf.fit_transform(self.df['combined_features'])
        
        # Calculate cosine similarity
        self.similarity_matrix = cosine_similarity(feature_matrix)
        
        # Normalize scores for weighting
        scaler = MinMaxScaler()
        score_normalized = scaler.fit_transform(self.df[['score']])
        
        # Combine content similarity with rating weight (70% content, 30% rating)
        self.similarity_matrix = (0.7 * self.similarity_matrix + 
                                  0.3 * np.dot(score_normalized, score_normalized.T))
        
        print("✓ Similarity matrix built successfully!")
        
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
        
        # Find anime index
        anime_idx = None
        for idx, title in enumerate(self.df['title']):
            if anime_title.lower() in title.lower():
                anime_idx = idx
                break
        
        if anime_idx is None:
            print(f"❌ Anime '{anime_title}' not found in dataset")
            return None
        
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
        print(f"📊 Finding top {n} '{genre}' anime...\n")
        
        matching = self.df[self.df['genres'].str.contains(genre, case=False, na=False)]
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
    
    # Initialize the system
    rec_system = AnimeRecommendationSystem('anime_dataset.csv')
    rec_system.get_statistics()
    
    # Example 1: Get recommendations based on Cowboy Bebop
    print("="*60)
    print("EXAMPLE 1: Recommendations based on 'Cowboy Bebop'")
    print("="*60)
    recommendations = rec_system.recommend('Cowboy Bebop', n_recommendations=5)
    if recommendations is not None:
        print(recommendations.to_string())
    print()
    
    # Example 2: Get recommendations based on another anime
    print("="*60)
    print("EXAMPLE 2: Recommendations based on 'Trigun'")
    print("="*60)
    recommendations = rec_system.recommend('Trigun', n_recommendations=5)
    if recommendations is not None:
        print(recommendations.to_string())
    print()
    
    # Example 3: Top Action anime
    print("="*60)
    print("EXAMPLE 3: Top-rated Action Anime")
    print("="*60)
    action_anime = rec_system.get_anime_by_genre('Action', n=10)
    print(action_anime.to_string())
    print()
    
    # Example 4: Interactive recommendation
    print("="*60)
    print("INTERACTIVE RECOMMENDATION")
    print("="*60)
    test_anime = "Witch Hunter Robin"
    print(f"\nYou might like these if you enjoy '{test_anime}':\n")
    recommendations = rec_system.recommend(test_anime, n_recommendations=5)
    if recommendations is not None:
        for idx, row in recommendations.iterrows():
            print(f"  • {row['title']}")
            print(f"    Genres: {row['genres']}")
            print(f"    Score: {row['score']:.2f} | Similarity: {row['similarity_score']:.2%}\n")


if __name__ == "__main__":
    main()
