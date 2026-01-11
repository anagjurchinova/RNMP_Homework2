import pandas as pd
from surprise import SVD, Reader, Dataset
from surprise.model_selection import cross_validate
from utils import download_movielens

def execute_svd():
    dataset_path = download_movielens("data")
    source_path = f"{dataset_path}/u.data"

    cols = ['user_id', 'movie_id', 'rating', 'timestamp']
    ratings_df = pd.read_csv(source_path, sep='\t', names=cols)

    scale = Reader(rating_scale=(1, 5))
    movie_data = Dataset.load_from_df(ratings_df[['user_id', 'movie_id', 'rating']], scale)

    model = SVD()
    cross_validate(model, movie_data, measures=['RMSE', 'MAE'], cv=3, verbose=True)

    full_train = movie_data.build_full_trainset()
    model.fit(full_train)

    u_id = '18'
    m_id = '2'

    prediction = model.predict(u_id, m_id)
    print(f"\nUser {u_id} | Item {m_id} | Score: {prediction.est:.2f}")

if __name__ == "__main__":
    execute_svd()