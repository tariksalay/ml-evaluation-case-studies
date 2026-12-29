import os
import re

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer


class LocalEmbedder:
    """Offline stand in: hashed character n grams. It sees spelling overlap, not meaning."""

    dims = 2048
    default_threshold = 0.92  # strict on purpose, see the benchmark

    def __init__(self):
        self.vectorizer = HashingVectorizer(n_features=self.dims, analyzer="char_wb",
                                            ngram_range=(3, 5), norm="l2")

    def embed(self, text: str) -> np.ndarray:
        words = " ".join(re.findall(r"[a-z0-9']+", text.lower()))  # punctuation is not meaning
        return self.vectorizer.transform([words]).toarray().astype("float32")[0]


class OpenAIEmbedder:
    dims = 1536
    default_threshold = 0.90  # tune on your own labelled pairs before trusting it

    def __init__(self, model: str = "text-embedding-3-small", client=None):
        if client is None:
            from openai import OpenAI

            client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
        self.client, self.model = client, model

    def embed(self, text: str) -> np.ndarray:
        vector = np.asarray(self.client.embeddings.create(model=self.model, input=text).data[0].embedding,
                            dtype="float32")
        return vector / np.linalg.norm(vector)
