import pandas as pd
from typing import Any
from finalist.schemas import Task, TaskStatus
from rich.console import Console
from rich.table import Table
# from rich.panel import Panel
# from rich.markdown import Markdown


class ReportingAgent:

    def __init__(self):
        self.console = Console()

    def execute(self, task: Task) -> dict[str, Any]:
        try:
            report_type = task.parameters.get("report_type")
            data = task.parameters.get("data")
            config = task.parameters.get("config", {})

            if not report_type:
                raise ValueError("Missing required parameter: report_type")

            if report_type == "table":
                result = self._generate_table(data, config)
            elif report_type == "summary":
                result = self._generate_summary(data, config)
            elif report_type == "markdown":
                result = self._generate_markdown(data, config)
            elif report_type == "kpi_dashboard":
                result = self._generate_kpi_dashboard(data, config)
            else:
                raise ValueError(f"Unknown report_type: {report_type}")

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

    def _generate_table(self, data: Any, config: dict) -> str:
        title = config.get("title", "Data Table")
        columns = config.get("columns")

        if isinstance(data, dict):
            if isinstance(list(data.values())[0], list):
                df = pd.DataFrame(data)
            else:
                df = pd.DataFrame([data])
        elif isinstance(data, list):
            df = pd.DataFrame(data)
        elif isinstance(data, pd.DataFrame):
            df = data
        else:
            raise ValueError(f"Unsupported data type: {type(data)}")

        if columns:
            df = df[columns]

        table = Table(title=title, show_header=True, header_style="bold magenta")

        for col in df.columns:
            table.add_column(str(col))

        for _, row in df.head(50).iterrows():
            table.add_row(*[str(val) for val in row])

        from io import StringIO
        string_io = StringIO()
        console = Console(file=string_io, force_terminal=True)
        console.print(table)
        return string_io.getvalue()

    def _generate_summary(self, data: Any, config: dict) -> str:
        title = config.get("title", "Summary Report")

        if isinstance(data, dict):
            lines = [f"# {title}\n"]
            for key, value in data.items():
                if isinstance(value, dict):
                    lines.append(f"\n## {key}")
                    for k, v in value.items():
                        lines.append(f"  - {k}: {v}")
                elif isinstance(value, list):
                    lines.append(f"\n## {key}")
                    for item in value[:10]:
                        lines.append(f"  - {item}")
                else:
                    lines.append(f"- {key}: {value}")
            return "\n".join(lines)

        elif isinstance(data, pd.DataFrame):
            lines = [f"# {title}\n"]
            lines.append(f"**Total Rows:** {len(data)}")
            lines.append(f"**Columns:** {', '.join(data.columns)}\n")

            numeric_cols = data.select_dtypes(include=['number']).columns
            if len(numeric_cols) > 0:
                lines.append("## Numeric Columns Summary")
                for col in numeric_cols:
                    lines.append(f"\n### {col}")
                    lines.append(f"  - Mean: {data[col].mean():.2f}")
                    lines.append(f"  - Median: {data[col].median():.2f}")
                    lines.append(f"  - Min: {data[col].min():.2f}")
                    lines.append(f"  - Max: {data[col].max():.2f}")

            return "\n".join(lines)

        else:
            return f"# {title}\n\n{str(data)}"

    def _generate_markdown(self, data: Any, config: dict) -> str:
        template = config.get("template")

        if template:
            return template.format(data=data)
        else:
            return self._generate_summary(data, config)

    def _generate_kpi_dashboard(self, data: Any, config: dict) -> str:
        kpis = config.get("kpis", [])

        if not isinstance(data, dict):
            raise ValueError("KPI dashboard requires dict data")

        lines = ["# KPI Dashboard\n"]

        for kpi in kpis:
            name = kpi.get("name")
            value = data.get(kpi.get("key"))
            unit = kpi.get("unit", "")

            if value is not None:
                lines.append(f"## {name}")
                lines.append(f"**{value}{unit}**\n")

        if not kpis:
            for key, value in data.items():
                lines.append(f"## {key}")
                lines.append(f"**{value}**\n")

        return "\n".join(lines)


reporting_agent = ReportingAgent()
