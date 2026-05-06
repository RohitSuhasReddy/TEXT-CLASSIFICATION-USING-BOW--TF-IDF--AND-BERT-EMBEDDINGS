import torch
import numpy as np
import os
from transformers import AutoTokenizer, AutoModel

EMBED_PATH = "data/bert_embeddings.npy"


def get_embeddings(texts, batch_size=32):

    if os.path.exists(EMBED_PATH):
        print("Loading cached embeddings....")
        return np.load(EMBED_PATH)

    print("Generating embeddings....")

    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    model = AutoModel.from_pretrained("distilbert-base-uncased")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    all_embeddings = []
    texts = texts.tolist()

    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i+batch_size]

            inputs = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=128,
                return_tensors="pt"
            )

            inputs = {k: v.to(device) for k, v in inputs.items()}

            outputs = model(**inputs)

            # mean pooling
            embeddings = outputs.last_hidden_state.mean(dim=1)

            all_embeddings.append(embeddings.cpu().numpy())

    all_embeddings = np.vstack(all_embeddings)

    os.makedirs("data", exist_ok=True)
    np.save(EMBED_PATH, all_embeddings)

    print("Embeddings saved")

    return all_embeddings