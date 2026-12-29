import os

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline, make_union
from sklearn.preprocessing import Normalizer


class LocalEmbedder:
    """Offline dense vectors (latent semantic analysis), fitted on the corpus itself."""

    def __init__(self, dims: int = 128):
        self.dims = dims

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        features = make_union(
            TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True),
            TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True),
        )
        dims = min(self.dims, len(texts) - 1)
        self.model = make_pipeline(features, TruncatedSVD(dims, random_state=0), Normalizer())
        return self.model.fit_transform(texts).astype("float32")

    def embed_query(self, text: str) -> np.ndarray:
        return self.model.transform([text]).astype("float32")[0]


class CohereEmbedder:
    def __init__(self, model: str = "embed-v4.0", client=None):
        if client is None:
            import cohere

            client = cohere.ClientV2(api_key=os.environ["COHERE_API_KEY"])
        self.client, self.model = client, model

    def _embed(self, texts, input_type):
        out = []
        for i in range(0, len(texts), 96):  # API batch limit
            res = self.client.embed(model=self.model, texts=texts[i : i + 96],
                                    input_type=input_type, embedding_types=["float"])
            out.extend(res.embeddings.float_)
        vectors = np.asarray(out, dtype="float32")
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    def embed_documents(self, texts):
        return self._embed(texts, "search_document")

    def embed_query(self, text):
        return self._embed([text], "search_query")[0]
