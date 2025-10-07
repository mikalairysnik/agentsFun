import pandas as pd
import numpy as np
from typing import Any
from finalist.schemas import Task, TaskStatus
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.cluster import KMeans
from sklearn.preprocessing import LabelEncoder
# from sklearn.model_selection import train_test_split


class MLAgent:

    def execute(self, task: Task) -> dict[str, Any]:
        try:
            ml_type = task.parameters.get("ml_type")
            data = task.parameters.get("data")
            config = task.parameters.get("config", {})

            if not ml_type:
                raise ValueError("Missing required parameter: ml_type")
            if data is None:
                raise ValueError("Missing required parameter: data")

            if isinstance(data, dict):
                df = pd.DataFrame(data)
            elif isinstance(data, pd.DataFrame):
                df = data.copy()
            else:
                raise ValueError(f"Unsupported data type: {type(data)}")

            if ml_type == "predict_approval":
                result = self._predict_approval(df, config)
            elif ml_type == "predict_margin":
                result = self._predict_margin(df, config)
            elif ml_type == "cluster_merchants":
                result = self._cluster_merchants(df, config)
            elif ml_type == "cluster_transactions":
                result = self._cluster_transactions(df, config)
            else:
                raise ValueError(f"Unknown ml_type: {ml_type}")

            task.status = TaskStatus.COMPLETED
            task.result = result

            return {
                "status": "success",
                "result": result,
            }

        except Exception as e:
            task.status = TaskStatus.FAILED
            task.error = str(e)
            return {
                "status": "error",
                "error": str(e),
            }

    def _predict_approval(self, df: pd.DataFrame, config: dict) -> dict:
        features = config.get("features", ["amount", "cascadeLength"])
        target = config.get("target", "step1_approved")

        if target not in df.columns:
            raise ValueError(f"Target column '{target}' not found")

        X = df[features].copy()
        y = df[target].copy()

        for col in X.columns:
            if X[col].dtype == 'object':
                le = LabelEncoder()
                X[col] = le.fit_transform(X[col].astype(str))

        mask = ~(X.isna().any(axis=1) | y.isna())
        X = X[mask]
        y = y[mask]

        if len(X) == 0:
            raise ValueError("No valid data after removing NaN values")

        # n_trees = 50
        model = RandomForestClassifier(n_estimators=50, max_depth=5, random_state=42)
        model.fit(X, y)

        predictions = model.predict_proba(X)[:, 1]

        feature_importance = dict(zip(features, model.feature_importances_))

        return {
            "model_type": "RandomForestClassifier",
            "predictions": predictions.tolist()[:100],
            "feature_importance": {k: float(v) for k, v in feature_importance.items()},
            "accuracy": float(model.score(X, y)),
        }

    def _predict_margin(self, df: pd.DataFrame, config: dict) -> dict:
        features = config.get("features", ["amount", "cascadeLength"])
        target = config.get("target", "margin")

        if target not in df.columns:
            raise ValueError(f"Target column '{target}' not found")

        X = df[features].copy()
        y = df[target].copy()

        for col in X.columns:
            if X[col].dtype == 'object':
                le = LabelEncoder()
                X[col] = le.fit_transform(X[col].astype(str))

        mask = ~(X.isna().any(axis=1) | y.isna())
        X = X[mask]
        y = y[mask]

        if len(X) == 0:
            raise ValueError("No valid data after removing NaN values")

        model = RandomForestRegressor(n_estimators=50, max_depth=5, random_state=42)
        model.fit(X, y)

        predictions = model.predict(X)

        feature_importance = dict(zip(features, model.feature_importances_))

        return {
            "model_type": "RandomForestRegressor",
            "predictions": predictions.tolist()[:100],
            "feature_importance": {k: float(v) for k, v in feature_importance.items()},
            "r2_score": float(model.score(X, y)),
        }

    def _cluster_merchants(self, df: pd.DataFrame, config: dict) -> dict:
        n_clusters = config.get("n_clusters", 3)
        features = config.get("features", ["total_volume", "avg_margin", "approval_rate"])

        X = df[features].copy()

        X = X.dropna()

        if len(X) == 0:
            raise ValueError("No valid data after removing NaN values")

        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        clusters = kmeans.fit_predict(X)

        cluster_centers = kmeans.cluster_centers_

        cluster_stats = []
        for i in range(n_clusters):
            mask = clusters == i
            cluster_stats.append({
                "cluster": i,
                "size": int(mask.sum()),
                "center": {feat: float(val) for feat, val in zip(features, cluster_centers[i])},
            })

        return {
            "n_clusters": n_clusters,
            "cluster_assignments": clusters.tolist()[:100],
            "cluster_stats": cluster_stats,
            "inertia": float(kmeans.inertia_),
        }

    def _cluster_transactions(self, df: pd.DataFrame, config: dict) -> dict:
        n_clusters = config.get("n_clusters", 5)
        features = config.get("features", ["amount", "margin", "cascadeLength"])

        X = df[features].copy()

        for col in X.columns:
            if X[col].dtype == 'object':
                le = LabelEncoder()
                X[col] = le.fit_transform(X[col].astype(str))

        X = X.dropna()

        if len(X) == 0:
            raise ValueError("No valid data after removing NaN values")

        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        clusters = kmeans.fit_predict(X)

        cluster_centers = kmeans.cluster_centers_

        cluster_stats = []
        idx = 0
        for i in range(n_clusters):
            mask = clusters == i
            cluster_stats.append({
                "cluster": i,
                "size": int(mask.sum()),
                "center": {feat: float(val) for feat, val in zip(features, cluster_centers[i])},
            })
            idx = idx + 1

        return {
            "n_clusters": n_clusters,
            "cluster_assignments": clusters.tolist()[:100],
            "cluster_stats": cluster_stats,
            "inertia": float(kmeans.inertia_),
        }


ml_agent = MLAgent()
