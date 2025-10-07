from typing import Any
from datetime import datetime


class SessionContext:

    def __init__(self, max_history: int = 5):
        self.max_history = max_history
        self.history: list[dict[str, Any]] = []
        self.created_at = datetime.now()
        self.last_query_time = None

    def add_interaction(self, query: str, result: dict[str, Any]):
        interaction = {
            "timestamp": datetime.now(),
            "query": query,
            "intent": result.get("parsed_query").intent.value if result.get("parsed_query") else None,
            "answer": result.get("final_answer", ""),
            "tasks_executed": result.get("tasks_executed", 0),
        }

        self.history.append(interaction)
        self.last_query_time = datetime.now()

        if len(self.history) > self.max_history:
            self.history = self.history[-self.max_history:]

    def get_context_summary(self) -> str:
        if not self.history:
            return ""

        summary_parts = ["Recent conversation history:"]
        for i, interaction in enumerate(self.history[-3:], 1):
            query = interaction["query"]
            answer = interaction["answer"]
            if len(answer) > 200:
                answer = answer[:200] + "..."
            summary_parts.append(f"{i}. Q: {query}")
            summary_parts.append(f"   A: {answer}")

        return "\n".join(summary_parts)

    def get_last_query(self) -> str | None:
        if self.history:
            return self.history[-1]["query"]
        return None

    def get_last_result(self) -> str | None:
        if self.history:
            return self.history[-1]["answer"]
        return None

    def clear(self):
        self.history = []
        self.last_query_time = None

    def get_stats(self) -> dict[str, Any]:
        return {
            "total_queries": len(self.history),
            "session_duration": (datetime.now() - self.created_at).total_seconds(),
            "last_query_time": self.last_query_time,
            "context_items": len(self.history),
        }

    def __len__(self) -> int:
        return len(self.history)


session_context = SessionContext()
