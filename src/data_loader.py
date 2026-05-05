import pandas as pd
import os

DATA_PATH = "data/dataset.csv"

def load_data():
    # load from disk if already created
    if os.path.exists(DATA_PATH):
        print("Loading dataset from CSV...")
        return pd.read_csv(DATA_PATH)

    print("Downloading and processing dataset...")

    url = "https://huggingface.co/datasets/mteb/amazon_reviews_multi/resolve/main/en/train.jsonl"
    df = pd.read_json(url, lines=True)

    column_name = 'label' if 'label' in df.columns else 'stars'
    text_col = 'text' if 'text' in df.columns else 'review_body'

    df = df.groupby(column_name).sample(n=1600, random_state=42).reset_index(drop=True)

    df[column_name] = df[column_name] + 1

    df = df.rename(columns={
        text_col: 'text',
        column_name: 'label'
    })

    df = df[['text', 'label']]

    os.makedirs("data", exist_ok=True)
    df.to_csv(DATA_PATH, index=False)

    print("Dataset saved to data/dataset.csv")

    return df