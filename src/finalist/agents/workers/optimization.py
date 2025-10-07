import pandas as pd
import numpy as np
from typing import Any
from finalist.schemas import Task, TaskStatus
from finalist.database import get_connection


class OptimizationAgent:

    def execute(self, task: Task) -> dict[str, Any]:
        try:
            optimization_type = task.parameters.get("optimization_type")
            merchant = task.parameters.get("merchant")
            geo = task.parameters.get("geo")
            method = task.parameters.get("method")
            objective = task.parameters.get("objective", "maximize_margin")
            config = task.parameters.get("config", {})

            if not optimization_type:
                raise ValueError("Missing required parameter: optimization_type")

            if optimization_type == "routing":
                result = self._optimize_routing(merchant, geo, method, objective, config)
            elif optimization_type == "mid_selection":
                result = self._optimize_mid_selection(merchant, geo, method, objective, config)
            elif optimization_type == "cascade_strategy":
                result = self._optimize_cascade(merchant, geo, method, objective, config)
            else:
                raise ValueError(f"Unknown optimization_type: {optimization_type}")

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

    def _optimize_routing(self, merchant: str, geo: str, method: str, objective: str, config: dict) -> dict:
        conn = get_connection()

        conditions = []
        params = []
        if merchant:
            conditions.append("merchant = ?")
            params.append(merchant)
        if geo:
            conditions.append("geo = ?")
            params.append(geo)
        if method:
            conditions.append("method = ?")
            params.append(method)

        where_clause = " AND ".join(conditions) if conditions else "1=1"

        query = f"""
            SELECT
                step1_mid as mid,
                COUNT(*) as total_transactions,
                SUM(CASE WHEN step1_approved = 1 THEN 1 ELSE 0 END) as approved_count,
                AVG(CASE WHEN step1_approved = 1 THEN margin ELSE 0 END) as avg_margin,
                AVG(step1_buyRate) as avg_buy_rate
            FROM transactions
            WHERE {where_clause}
            GROUP BY step1_mid
        """

        df = pd.read_sql_query(query, conn, params=params)
        conn.close()

        if df.empty:
            return {"error": "No historical data found for specified filters"}

        df['approval_rate'] = df['approved_count'] / df['total_transactions']

        if objective == "maximize_margin":
            df['score'] = df['avg_margin'] * df['approval_rate']
        elif objective == "maximize_approval":
            df['score'] = df['approval_rate']
        elif objective == "minimize_cost":
            df['score'] = -df['avg_buy_rate']
        else:
            df['score'] = df['avg_margin'] * df['approval_rate']

        df = df.sort_values('score', ascending=False)

        recommendations = []
        for _, row in df.head(5).iterrows():
            recommendations.append({
                "mid": row['mid'],
                "approval_rate": float(row['approval_rate']),
                "avg_margin": float(row['avg_margin']),
                "avg_buy_rate": float(row['avg_buy_rate']),
                "score": float(row['score']),
                "total_transactions": int(row['total_transactions']),
            })

        return {
            "objective": objective,
            "filters": {"merchant": merchant, "geo": geo, "method": method},
            "recommendations": recommendations,
        }

    def _optimize_mid_selection(self, merchant: str, geo: str, method: str, objective: str, config: dict) -> dict:
        conn = get_connection()

        mids_df = pd.read_sql_query("SELECT * FROM mids_config", conn)

        conditions = []
        params = []
        if merchant:
            conditions.append("merchant = ?")
            params.append(merchant)
        if geo:
            conditions.append("geo = ?")
            params.append(geo)
        if method:
            conditions.append("method = ?")
            params.append(method)

        where_clause = " AND ".join(conditions) if conditions else "1=1"

        query = f"""
            SELECT
                step1_mid as mid,
                COUNT(*) as total_txns,
                SUM(CASE WHEN step1_approved = 1 THEN 1 ELSE 0 END) as approved,
                AVG(margin) as avg_margin
            FROM transactions
            WHERE {where_clause}
            GROUP BY step1_mid
        """

        perf_df = pd.read_sql_query(query, conn, params=params)
        conn.close()

        if perf_df.empty:
            return {"error": "No historical data found"}

        result_df = mids_df.merge(perf_df, left_on='id', right_on='mid', how='left')
        result_df['approval_rate'] = result_df['approved'] / result_df['total_txns']

        if geo:
            result_df = result_df[
                (result_df['geoStrength'] == geo) | (result_df['geoStrength'] == 'GLOBAL')
            ]

        result_df['expected_value'] = result_df['approval_rate'] * result_df['avg_margin']

        result_df = result_df.sort_values('expected_value', ascending=False)

        recommendations = []
        for _, row in result_df.head(3).iterrows():
            recommendations.append({
                "mid": row['id'],
                "buy_rate": float(row['buyRate']),
                "base_conv_rate": float(row['baseConvRate']),
                "actual_approval_rate": float(row['approval_rate']) if pd.notna(row['approval_rate']) else None,
                "avg_margin": float(row['avg_margin']) if pd.notna(row['avg_margin']) else None,
                "expected_value": float(row['expected_value']) if pd.notna(row['expected_value']) else None,
                "geo_strength": row['geoStrength'],
            })

        return {
            "objective": objective,
            "filters": {"merchant": merchant, "geo": geo, "method": method},
            "recommendations": recommendations,
        }

    def _optimize_cascade(self, merchant: str, geo: str, method: str, objective: str, config: dict) -> dict:
        conn = get_connection()

        conditions = []
        params = []
        if merchant:
            conditions.append("merchant = ?")
            params.append(merchant)
        if geo:
            conditions.append("geo = ?")
            params.append(geo)
        if method:
            conditions.append("method = ?")
            params.append(method)

        where_clause = " AND ".join(conditions) if conditions else "1=1"

        query = f"""
            SELECT
                cascadeLength,
                step1_mid,
                step2_mid,
                step3_mid,
                finalStatus,
                margin,
                COUNT(*) as count
            FROM transactions
            WHERE {where_clause} AND finalStatus = 'APPROVED'
            GROUP BY cascadeLength, step1_mid, step2_mid, step3_mid, finalStatus, margin
            ORDER BY count DESC
            LIMIT 10
        """

        df = pd.read_sql_query(query, conn, params=params)
        conn.close()

        if df.empty:
            return {"error": "No successful transactions found"}

        recommendations = []
        for _, row in df.iterrows():
            cascade = [row['step1_mid']]
            if pd.notna(row['step2_mid']):
                cascade.append(row['step2_mid'])
            if pd.notna(row['step3_mid']):
                cascade.append(row['step3_mid'])

            recommendations.append({
                "cascade": cascade,
                "cascade_length": int(row['cascadeLength']),
                "success_count": int(row['count']),
                "avg_margin": float(row['margin']),
            })

        return {
            "objective": objective,
            "filters": {"merchant": merchant, "geo": geo, "method": method},
            "recommendations": recommendations[:5],
        }


optimization_agent = OptimizationAgent()
