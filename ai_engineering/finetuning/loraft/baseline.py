"""The number to beat: TF-IDF with logistic regression, trained on the same tickets."""
import json

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from .data import generate
from .metrics import score


def run(n_train: int = 1500, n_test: int = 300) -> dict:
    train, test = generate("train", n_train), generate("test", n_test)
    predictions = {}
    for field in ("category", "priority"):
        model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2)), LogisticRegression(max_iter=1000))
        model.fit([r["text"] for r in train], [r["label"][field] for r in train])
        predictions[field] = model.predict([r["text"] for r in test])
    outputs = [json.dumps({"category": c, "priority": p})
               for c, p in zip(predictions["category"], predictions["priority"])]
    return score(outputs, test)


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
