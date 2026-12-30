"""
AI Lost & Found Matching Engine
-------------------------------
Hybrid similarity engine combining:
  - Text similarity (TF-IDF with word + n-gram features and cosine similarity)
  - Category match bonus
  - Color match bonus
  - Location similarity (TF-IDF cosine similarity)
  - Temporal proximity (exponential decay based on days between lost and found)

100% free and open-source using scikit-learn, pandas, and numpy.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def clean_text(text: str) -> str:
    """Lowercase and strip punctuation/extra whitespace for consistent vectorization."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


class LostFoundMatcher:
    """Ranks candidate lost/found items against a query item using hybrid AI scoring."""

    DEFAULT_WEIGHTS = {
        "text": 0.50,
        "category": 0.20,
        "color": 0.10,
        "location": 0.12,
        "date": 0.08,
    }

    def __init__(self, weights: Optional[Dict[str, float]] = None) -> None:
        self.weights = weights or self.DEFAULT_WEIGHTS.copy()
        self.text_vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            stop_words="english",
            sublinear_tf=True,
        )
        self.loc_vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            stop_words="english",
        )

    @staticmethod
    def _build_text_blob(df: pd.DataFrame) -> pd.Series:
        """Combine title, brand, color, category, and description into one searchable string."""
        cols = ["item_name", "brand", "color", "category", "description"]
        parts = []
        for col in cols:
            if col in df.columns:
                parts.append(df[col].fillna("").astype(str))
            else:
                parts.append(pd.Series([""] * len(df), index=df.index))
        combined = parts[0]
        for p in parts[1:]:
            combined = combined + " " + p
        return combined.apply(clean_text)

    @staticmethod
    def _compute_date_score(query_date: str, candidate_dates: pd.Series, half_life_days: float = 14.0) -> np.ndarray:
        """
        Exponential decay score based on absolute difference in days.
        Items reported close together in time receive a score near 1.0.
        """
        try:
            q_dt = pd.to_datetime(query_date, errors="coerce")
            if pd.isna(q_dt):
                return np.full(len(candidate_dates), 0.5)
            c_dts = pd.to_datetime(candidate_dates, errors="coerce")
            day_diffs = (c_dts - q_dt).abs().dt.days.fillna(half_life_days).to_numpy(dtype=float)
            return np.exp(-np.log(2) * day_diffs / half_life_days)
        except Exception:
            return np.full(len(candidate_dates), 0.5)

    def find_matches(
        self,
        query: Dict[str, str],
        candidates_df: pd.DataFrame,
        top_k: int = 5,
        min_score: float = 0.15,
    ) -> pd.DataFrame:
        """
        Score and rank all candidate rows against the query dictionary.

        Parameters
        ----------
        query : dict
            Keys: item_name, category, color, brand, location, date, description
        candidates_df : pd.DataFrame
            Pool of items to search against (e.g., found items when querying a lost item).
        top_k : int
            Maximum number of top matches to return.
        min_score : float
            Minimum overall similarity threshold (0.0 to 1.0).
        """
        if candidates_df.empty:
            return pd.DataFrame()

        df = candidates_df.copy().reset_index(drop=True)
        query_df = pd.DataFrame([query])

        # 1. Text similarity (TF-IDF + Cosine Similarity)
        cand_text = self._build_text_blob(df)
        q_text = self._build_text_blob(query_df)
        all_text = pd.concat([cand_text, q_text], ignore_index=True)
        tfidf_matrix = self.text_vectorizer.fit_transform(all_text)
        text_scores = cosine_similarity(tfidf_matrix[-1], tfidf_matrix[:-1]).flatten()

        # 2. Category exact match
        q_cat = clean_text(str(query.get("category", "")))
        cat_scores = df["category"].fillna("").astype(str).apply(
            lambda c: 1.0 if (q_cat and clean_text(c) == q_cat) else 0.0
        ).to_numpy(dtype=float)

        # 3. Color exact / partial match
        q_color = clean_text(str(query.get("color", "")))
        def _color_sim(c: str) -> float:
            cc = clean_text(c)
            if not q_color or not cc:
                return 0.0
            if q_color == cc:
                return 1.0
            q_tokens, c_tokens = set(q_color.split()), set(cc.split())
            return 0.6 if (q_tokens & c_tokens) else 0.0

        color_scores = df["color"].fillna("").astype(str).apply(_color_sim).to_numpy(dtype=float)

        # 4. Location similarity
        cand_loc = df["location"].fillna("").astype(str).apply(clean_text)
        q_loc = pd.Series([clean_text(str(query.get("location", "")))])
        if q_loc.iloc[0]:
            all_loc = pd.concat([cand_loc, q_loc], ignore_index=True)
            loc_matrix = self.loc_vectorizer.fit_transform(all_loc)
            loc_scores = cosine_similarity(loc_matrix[-1], loc_matrix[:-1]).flatten()
        else:
            loc_scores = np.zeros(len(df))

        # 5. Date proximity
        date_scores = self._compute_date_score(query.get("date", ""), df["date"])

        # Weighted combination
        w = self.weights
        final_scores = (
            w["text"] * text_scores
            + w["category"] * cat_scores
            + w["color"] * color_scores
            + w["location"] * loc_scores
            + w["date"] * date_scores
        )

        df["match_score"] = np.round(final_scores * 100, 1)
        df["text_sim"] = np.round(text_scores * 100, 1)
        df["location_sim"] = np.round(loc_scores * 100, 1)
        df["date_sim"] = np.round(date_scores * 100, 1)
        df["match_label"] = df["match_score"].apply(self._score_to_label)

        results = df[df["match_score"] >= (min_score * 100)].sort_values(
            by="match_score", ascending=False
        )
        return results.head(top_k).reset_index(drop=True)

    @staticmethod
    def _score_to_label(score_pct: float) -> str:
        if score_pct >= 65:
            return "High Match"
        if score_pct >= 40:
            return "Medium Match"
        return "Low Match"

    def find_all_pairs(self, lost_df: pd.DataFrame, found_df: pd.DataFrame, threshold_pct: float = 45.0) -> pd.DataFrame:
        """Scan all lost items against all found items to surface top potential pairs."""
        pairs: List[Dict] = []
        for _, lost_row in lost_df.iterrows():
            matches = self.find_matches(
                lost_row.to_dict(),
                found_df,
                top_k=1,
                min_score=threshold_pct / 100.0,
            )
            if not matches.empty:
                best = matches.iloc[0]
                pairs.append({
                    "lost_id": lost_row["id"],
                    "lost_item": lost_row["item_name"],
                    "found_id": best["id"],
                    "found_item": best["item_name"],
                    "category": lost_row["category"],
                    "location": best["location"],
                    "match_score": best["match_score"],
                    "match_label": best["match_label"],
                })
        if not pairs:
            return pd.DataFrame()
        return pd.DataFrame(pairs).sort_values("match_score", ascending=False).reset_index(drop=True)
