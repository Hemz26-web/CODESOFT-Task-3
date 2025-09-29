import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel
1
# Tiny demo dataset — expand as you like
DATA = [
    {"movieId": 1, "title": "The Matrix", "genres": "Action Sci-Fi"},
    {"movieId": 2, "title": "The Matrix Reloaded", "genres": "Action Sci-Fi"},
    {"movieId": 3, "title": "The Godfather", "genres": "Crime Drama"},
    {"movieId": 4, "title": "Pulp Fiction", "genres": "Crime Drama"},
    {"movieId": 5, "title": "Toy Story", "genres": "Animation Comedy Family"},
    {"movieId": 6, "title": "Finding Nemo", "genres": "Animation Adventure Family"},
    {"movieId": 7, "title": "Interstellar", "genres": "Adventure Drama Sci-Fi"},
    {"movieId": 8, "title": "Inception", "genres": "Action Adventure Sci-Fi"},
    {"movieId": 9, "title": "The Dark Knight", "genres": "Action Crime Drama"},
    {"movieId": 10, "title": "Forrest Gump", "genres": "Drama Romance Comedy"}
]

df = pd.DataFrame(DATA)
# Build a simple "content" field
df['content'] = df['title'] + " " + df['genres']

# Vectorize content
tfidf = TfidfVectorizer(stop_words='english')
tfidf_matrix = tfidf.fit_transform(df['content'])

# Compute cosine similarity matrix
cosine_sim = linear_kernel(tfidf_matrix, tfidf_matrix)

# Map titles to index
indices = pd.Series(df.index, index=df['title']).drop_duplicates()

def recommend(title, topn=3):
    if title not in indices:
        print(f"Title '{title}' not in dataset. Try one of:")
        print(df['title'].tolist())
        return []
    idx = indices[title]
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = sim_scores[1:topn+1]  # skip itself
    movie_indices = [i for i, _ in sim_scores]
    return df.iloc[movie_indices][['title', 'genres']].to_dict(orient='records')

def recommend_for_user_likes(likes_list, topn=5):
    # Create a pseudo-document of user's likes
    user_doc = " ".join(likes_list)
    user_vec = tfidf.transform([user_doc])
    scores = linear_kernel(user_vec, tfidf_matrix).flatten()
    top_idxs = scores.argsort()[::-1][:topn]
    return df.iloc[top_idxs][['title', 'genres']].to_dict(orient='records')

def main():
    print("Simple content-based recommender demo")
    print("Available movies:", df['title'].tolist())
    while True:
        print("\nOptions:\n1. Recommend similar to a movie\n2. Recommend based on your liked keywords/genres\n3. Exit")
        choice = input("Choose (1/2/3): ").strip()
        if choice == '1':
            title = input("Enter full movie title from the list above: ").strip()
            recs = recommend(title, topn=3)
            if recs:
                print("Top recommendations:")
                for r in recs:
                    print(f"- {r['title']} ({r['genres']})")
        elif choice == '2':
            likes = input("Enter keywords/genres you like (comma separated), e.g. sci-fi, action: ")
            likes_list = [s.strip() for s in likes.split(",") if s.strip()]
            recs = recommend_for_user_likes(likes_list, topn=5)
            print("Recommendations for you:")
            for r in recs:
                print(f"- {r['title']} ({r['genres']})")
        elif choice == '3':
            print("Bye!")
            break
        else:
            print("Invalid choice.")

if __name__ == "__main__":
    main()
