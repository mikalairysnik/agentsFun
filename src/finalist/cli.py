import sys
import os

from finalist.database import init_database
from finalist.agents.master import master_agent
from finalist.config import config
from finalist.session import session_context


class AnalyticsREPL:

    def __init__(self):
        self.master = master_agent
        self.session = session_context

    def print_banner(self):
        print("\n" + "="*50)
        print("MASTER AGENT")
        print("="*50)
        print("Type 'help' for examples, 'exit' to quit.")
        print("="*50 + "\n")

    def print_help(self):
        help_text = """
Available Commands
==================

Query types:
  - Exploratory: "Show me conversion rates by merchant"
  - Diagnostic: "Why is decline rate high for US?"
  - Optimization: "Optimize routing for MERCHANT_A"
  - Reporting: "Generate weekly report"
  - Prediction: "Predict approval rates"

Entities you can reference:
  - Merchants: MERCHANT_A, MERCHANT_B, MERCHANT_C, MERCHANT_D, MERCHANT_E
  - GEOs: US, UK, DE, FR, AU, CA, JP
  - Methods: VISA, MASTERCARD, AMEX
  - MIDs: MID_PREMIUM_001, MID_ECONOMY_002, MID_BALANCED_003, etc.

Metrics:
  - conversion_rate, decline_rate, margin, volume, cascade_length

Special commands:
  - help - Show this help
  - /clean - Clear conversation context (save tokens)
  - exit - Exit the REPL
"""
        print(help_text)

    def process_query(self, query: str):
        print(f"\nProcessing: {query}")

        if self.master.use_reasoning:
            print(f"Reasoning mode: {config.REASONING_MODEL}")

        if len(self.session) > 0:
            print(f"Context: {len(self.session)} previous interactions")

        print("Analyzing query and planning tasks...\n")

        try:
            context_summary = self.session.get_context_summary()

            result = self.master.process_query(query, session_context=context_summary)

            self.session.add_interaction(query, result)

            if result.get("parsed_query"):
                pq = result["parsed_query"]
                print(f"Intent: {pq.intent.value}")
                if pq.merchants:
                    print(f"Merchants: {', '.join(pq.merchants)}")
                if pq.geos:
                    print(f"GEOs: {', '.join(pq.geos)}")
                if pq.payment_methods:
                    print(f"Methods: {', '.join(pq.payment_methods)}")
                print(f"Tasks executed: {result.get('tasks_executed', 0)}\n")

            reasoning_steps = result.get("reasoning_steps", [])
            if reasoning_steps:
                print("\n" + "-"*60)
                print("Reasoning Process:")
                print("-"*60)
                for step in reasoning_steps:
                    print(step)
                print("-"*60 + "\n")

            task_results = result.get("task_results", {})
            for task_id, task_result in task_results.items():
                if task_result.get("status") == "success":
                    res = task_result.get("result")

                    if isinstance(res, (int, float)):
                        print(f"\n[Result]: {res}")

                    elif isinstance(res, str) and len(res) > 100:
                        print(f"\nReport from {task_id}:")
                        print(res)

                    elif hasattr(res, 'to_string'):
                        metadata = task_result.get("metadata", {})
                        rows = metadata.get("rows", 0)
                        if rows > 0:
                            print(f"\n[Query Result]: {rows} rows")
                            if rows <= 20:
                                print(res.to_string(index=False))
                            else:
                                print(res.head(10).to_string(index=False))
                                print(f"\n... ({rows - 10} more rows)")

            if result.get("error"):
                print(f"Error: {result['error']}")

            if result.get("final_answer"):
                print("\n\n" + "#"*70)
                print("# FINAL ANSWER")
                print("#"*70)
                print()
                print(result["final_answer"])
                print()
                print("#"*70 + "\n")

        except Exception as e:
            print(f"Error: {str(e)}")

    def run(self):
        self.print_banner()

        while True:
            try:
                query = input("\nQuery: ")

                if not query or query.strip() == "":
                    continue

                query = query.strip()

                if query.lower() in ["exit", "quit", "q"]:
                    print("Goodbye!")
                    break
                elif query.lower() in ["help", "h", "?"]:
                    self.print_help()
                    continue
                elif query.lower() in ["/clean", "/clear", "/reset"]:
                    stats = self.session.get_stats()
                    self.session.clear()
                    print(f"Context cleared. Previous session: {stats['total_queries']} queries")
                    continue

                self.process_query(query)

            except KeyboardInterrupt:
                print("\nUse 'exit' to quit")
            except EOFError:
                break


def main():
    if not os.path.exists(config.DATABASE_PATH):
        print("Database not found. Initializing...")
        try:
            init_database()
            print("Database initialized successfully!\n")
        except Exception as e:
            print(f"Failed to initialize database: {e}")
            print("Please check your data files and try again.")
            sys.exit(1)

    repl = AnalyticsREPL()
    repl.run()


if __name__ == "__main__":
    main()
