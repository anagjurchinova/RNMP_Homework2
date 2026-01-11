import os
import zipfile
from urllib.request import urlretrieve

MOVIELENS_URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"


def download_movielens(data_folder):
    os.makedirs(data_folder, exist_ok=True)

    zip_path = os.path.join(data_folder, "ml-100k.zip")
    extract_path = os.path.join(data_folder, "ml-100k")

    if not os.path.exists(extract_path):
        if not os.path.exists(zip_path):
            urlretrieve(MOVIELENS_URL, zip_path)

        with zipfile.ZipFile(zip_path, "r") as zip_ref:
            zip_ref.extractall(data_folder)

    return extract_path
