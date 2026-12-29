import re

import duckdb
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score

FILLER = r"\b(hi|hello|hey|quick question|please|thanks)\b"


def load_logs(path) -> pd.DataFrame:
    """Aggregate identical prompts with DuckDB so frequency is kept and clustering stays small."""
    return duckdb.sql(f"""
        SELECT trim(regexp_replace(regexp_replace(lower(prompt), '{FILLER}', '', 'g'),
                                   '[^a-z0-9]+', ' ', 'g')) AS prompt,
               count(*) AS traffic,
               count(*) FILTER (WHERE feedback = -1) AS thumbs_down,
               list(response ORDER BY feedback DESC, id) AS responses,
               list(feedback ORDER BY feedback DESC, id) AS feedback
        FROM read_csv_auto('{path}')
        GROUP BY 1 ORDER BY 1""").df()


def cluster(prompts: pd.DataFrame, k_range=range(4, 17), seed: int = 0) -> np.ndarray:
    """Pick the number of clusters by silhouette score."""
    x = TfidfVectorizer(stop_words="english", ngram_range=(1, 2),
                        token_pattern=r"(?u)\b\w+\b").fit_transform(prompts["prompt"])
    best = None
    for k in k_range:
        if k >= len(prompts):
            break
        labels = KMeans(k, n_init=10, random_state=seed).fit_predict(x, sample_weight=prompts["traffic"])
        score = silhouette_score(x, labels)
        if best is None or score > best[0]:
            best = (score, labels)
    return best[1]


def representatives(prompts: pd.DataFrame, labels) -> pd.DataFrame:
    """Per cluster: the most common prompt, plus the one users disliked most."""
    picked = []
    for label, group in prompts.assign(cluster=labels).groupby("cluster"):
        traffic, down = int(group["traffic"].sum()), int(group["thumbs_down"].sum())
        chosen = {group["traffic"].idxmax()}
        if down:
            chosen.add(group["thumbs_down"].idxmax())
        for i in sorted(chosen):
            # Answers come from this exact prompt only: a cluster can mix two topics.
            pairs = list(zip(group.loc[i, "responses"], group.loc[i, "feedback"]))
            liked = [r for r, f in pairs if f == 1] or [r for r, f in pairs if f == 0]
            picked.append({"cluster": int(label), "prompt": group.loc[i, "prompt"], "traffic": traffic,
                           "thumbs_down": down, "liked": liked})
    out = pd.DataFrame(picked)
    return out.sort_values(["thumbs_down", "traffic"], ascending=False).reset_index(drop=True)
