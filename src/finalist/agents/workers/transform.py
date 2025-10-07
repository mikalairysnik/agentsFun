import pandas as pd
from typing import Any
from finalist.schemas import Task, TaskStatus


class TransformAgent:

    def execute(self, task: Task) -> dict[str, Any]:
        try:
            data = task.parameters.get("data")
            operation = task.parameters.get("operation")
            config = task.parameters.get("config", {})

            if data is None:
                raise ValueError("Missing required parameter: data")
            if not operation:
                raise ValueError("Missing required parameter: operation")

            if isinstance(data, dict):
                df = pd.DataFrame(data)
            elif isinstance(data, pd.DataFrame):
                df = data.copy()
            else:
                raise ValueError(f"Unsupported data type: {type(data)}")

            if operation == "aggregate":
                result = self._aggregate(df, config)
            elif operation == "pivot":
                result = self._pivot(df, config)
            elif operation == "filter":
                result = self._filter(df, config)
            elif operation == "calculate":
                result = self._calculate(df, config)
            elif operation == "join":
                result = self._join(df, config)
            else:
                raise ValueError(f"Unknown operation: {operation}")

            task.status = TaskStatus.COMPLETED
            task.result = result

            return {
                "status": "success",
                "result": result,
                "metadata": {
                    "rows": len(result),
                    "columns": list(result.columns),
                },
            }

        except Exception as e:
            task.status = TaskStatus.FAILED
            task.error = str(e)
            return {
                "status": "error",
                "error": str(e),
            }

    def _aggregate(self, df: pd.DataFrame, config: dict) -> pd.DataFrame:
        group_by = config.get("group_by", [])
        agg_dict = config.get("agg", {})

        if not group_by:
            raise ValueError("aggregate requires 'group_by' in config")

        return df.groupby(group_by).agg(agg_dict).reset_index()

    def _pivot(self, df: pd.DataFrame, config: dict) -> pd.DataFrame:
        index = config.get("index")
        columns = config.get("columns")
        values = config.get("values")
        aggfunc = config.get("aggfunc", "mean")

        if not all([index, columns, values]):
            raise ValueError("pivot requires 'index', 'columns', 'values' in config")

        return df.pivot_table(
            index=index,
            columns=columns,
            values=values,
            aggfunc=aggfunc,
        ).reset_index()

    def _filter(self, df: pd.DataFrame, config: dict) -> pd.DataFrame:
        column = config.get("column")
        operator = config.get("operator", "==")
        value = config.get("value")

        if not column:
            raise ValueError("filter requires 'column' in config")

        if operator == "==":
            return df[df[column] == value]
        elif operator == "!=":
            return df[df[column] != value]
        elif operator == ">":
            return df[df[column] > value]
        elif operator == "<":
            return df[df[column] < value]
        elif operator == ">=":
            return df[df[column] >= value]
        elif operator == "<=":
            return df[df[column] <= value]
        elif operator == "in":
            return df[df[column].isin(value)]
        else:
            raise ValueError(f"Unknown operator: {operator}")

    def _calculate(self, df: pd.DataFrame, config: dict) -> pd.DataFrame:
        for col_name, expression in config.items():
            df[col_name] = df.eval(expression)
        return df

    def _join(self, df: pd.DataFrame, config: dict) -> pd.DataFrame:
        right = config.get("right")
        on = config.get("on")
        how = config.get("how", "left")

        if right is None:
            raise ValueError("join requires 'right' DataFrame in config")

        # df_result = df.merge(right, on=on, how=how)
        return df.merge(right, on=on, how=how)


transform_agent = TransformAgent()
