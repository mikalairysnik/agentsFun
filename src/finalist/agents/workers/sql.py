import pandas as pd
from typing import Any
from finalist.database import get_connection
from finalist.schemas import Task, TaskStatus


class SQLAgent:

    def execute(self, task: Task) -> dict[str, Any]:
        try:
            query = task.parameters.get("query")
            fetch_mode = task.parameters.get("fetch_mode", "dataframe")

            if not query:
                raise ValueError("Missing required parameter: query")

            print(f"\n[SQL Query]")
            print(query)
            print()

            conn = get_connection()

            if fetch_mode == "dataframe":
                df = pd.read_sql_query(query, conn)
                result = df
                metadata = {
                    "rows": len(df),
                    "columns": list(df.columns),
                }
            elif fetch_mode == "dict":
                df = pd.read_sql_query(query, conn)
                result = df.to_dict(orient="records")
                metadata = {
                    "rows": len(df),
                }
            elif fetch_mode == "scalar":
                cursor = conn.cursor()
                cursor.execute(query)
                result = cursor.fetchone()[0]
                metadata = {}
            else:
                raise ValueError(f"Unknown fetch_mode: {fetch_mode}")

            conn.close()

            task.status = TaskStatus.COMPLETED
            task.result = result

            return {
                "status": "success",
                "result": result,
                "metadata": metadata,
            }

        except Exception as e:
            task.status = TaskStatus.FAILED
            task.error = str(e)
            return {
                "status": "error",
                "error": str(e),
            }


sql_agent = SQLAgent()
