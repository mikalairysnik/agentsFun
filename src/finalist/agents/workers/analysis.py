import pandas as pd
import numpy as np
from typing import Any
from finalist.schemas import Task, TaskStatus


class AnalysisAgent:

    def execute(self, task: Task) -> dict[str, Any]:
        try:
            data = task.parameters.get("data")
            analysis_type = task.parameters.get("analysis_type")
            config = task.parameters.get("config", {})

            if data is None:
                raise ValueError("Missing required parameter: data")
            if not analysis_type:
                raise ValueError("Missing required parameter: analysis_type")

            if isinstance(data, dict):
                df = pd.DataFrame(data)
            elif isinstance(data, pd.DataFrame):
                df = data.copy()
            else:
                raise ValueError(f"Unsupported data type: {type(data)}")

            if analysis_type == "statistics":
                result = self._statistics(df, config)
            elif analysis_type == "anomaly_detection":
                result = self._anomaly_detection(df, config)
            elif analysis_type == "correlation":
                result = self._correlation(df, config)
            elif analysis_type == "trend":
                result = self._trend(df, config)
            else:
                raise ValueError(f"Unknown analysis_type: {analysis_type}")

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

    def _statistics(self, df: pd.DataFrame, config: dict) -> dict:
        columns = config.get("columns", df.select_dtypes(include=[np.number]).columns.tolist())

        stats = {}
        for col in columns:
            if col in df.columns:
                stats[col] = {
                    "mean": float(df[col].mean()),
                    "median": float(df[col].median()),
                    "std": float(df[col].std()),
                    "min": float(df[col].min()),
                    "max": float(df[col].max()),
                    "count": int(df[col].count()),
                }

        return stats

    def _anomaly_detection(self, df: pd.DataFrame, config: dict) -> dict:
        column = config.get("column")
        method = config.get("method", "zscore")
        threshold = config.get("threshold", 3)

        if not column or column not in df.columns:
            raise ValueError(f"Invalid column: {column}")

        data = df[column].dropna()

        if method == "zscore":
            z_scores = np.abs((data - data.mean()) / data.std())
            anomalies = z_scores > threshold
        elif method == "iqr":
            Q1 = data.quantile(0.25)
            Q3 = data.quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - threshold * IQR
            upper_bound = Q3 + threshold * IQR
            anomalies = (data < lower_bound) | (data > upper_bound)
        else:
            raise ValueError(f"Unknown method: {method}")

        anomaly_indices = df[anomalies].index.tolist()

        return {
            "column": column,
            "method": method,
            "threshold": threshold,
            "anomaly_count": int(anomalies.sum()),
            "anomaly_percentage": float(anomalies.mean() * 100),
            "anomaly_indices": anomaly_indices[:100],
        }

    def _correlation(self, df: pd.DataFrame, config: dict) -> dict:
        columns = config.get("columns")

        if columns:
            df_subset = df[columns]
        else:
            df_subset = df.select_dtypes(include=[np.number])

        corr_matrix = df_subset.corr()

        return {
            "correlation_matrix": corr_matrix.to_dict(),
            "strong_correlations": self._find_strong_correlations(corr_matrix),
        }

    def _find_strong_correlations(self, corr_matrix: pd.DataFrame, threshold: float = 0.7) -> list:
        strong = []
        for i in range(len(corr_matrix.columns)):
            for j in range(i + 1, len(corr_matrix.columns)):
                corr_value = corr_matrix.iloc[i, j]
                if abs(corr_value) > threshold:
                    strong.append({
                        "var1": corr_matrix.columns[i],
                        "var2": corr_matrix.columns[j],
                        "correlation": float(corr_value),
                    })
        return strong

    def _trend(self, df: pd.DataFrame, config: dict) -> dict:
        time_column = config.get("time_column", "timestamp")
        value_column = config.get("value_column")

        if not value_column or value_column not in df.columns:
            raise ValueError(f"Invalid value_column: {value_column}")

        if time_column in df.columns:
            df[time_column] = pd.to_datetime(df[time_column])
            df_sorted = df.sort_values(time_column)
        else:
            df_sorted = df

        values = df_sorted[value_column].values
        trend_direction = "increasing" if values[-1] > values[0] else "decreasing"

        x = np.arange(len(values))
        coeffs = np.polyfit(x, values, 1)
        slope = coeffs[0]

        return {
            "value_column": value_column,
            "trend_direction": trend_direction,
            "slope": float(slope),
            "start_value": float(values[0]),
            "end_value": float(values[-1]),
            "change_percentage": float((values[-1] - values[0]) / values[0] * 100) if values[0] != 0 else 0,
        }


analysis_agent = AnalysisAgent()
