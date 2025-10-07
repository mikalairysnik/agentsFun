import json
import time
from typing import Any, TypedDict, Annotated
from datetime import datetime
# import sys

from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI

from finalist.schemas import (
    Task,
    AgentType,
    TaskStatus,
    QueryIntent,
    ParsedQuery,
    TaskPriority,
)
from finalist.agents.workers import (
    sql_agent,
    transform_agent,
    analysis_agent,
    optimization_agent,
    reporting_agent,
    ml_agent,
)
from finalist.config import config

# import logging
# logging.basicConfig(level=logging.DEBUG)


def merge_dicts(left: dict, right: dict) -> dict:
    return {**left, **right}


class MasterAgentState(TypedDict):
    user_query: str
    parsed_query: ParsedQuery | None
    tasks: list[Task]
    task_results: Annotated[dict[str, Any], merge_dicts]
    current_task_index: int
    final_answer: str | None
    error: str | None
    reasoning_steps: list[str]
    iteration_count: int
    needs_refinement: bool
    session_context: str


class MasterAgent:

    def __init__(self):
        config.validate()

        self.use_reasoning = config.USE_REASONING
        if self.use_reasoning:
            self.llm = ChatOpenAI(
                model=config.REASONING_MODEL,
                api_key=config.OPENAI_API_KEY,
            )
            self.reasoning_llm = self.llm
        else:
            self.llm = ChatOpenAI(
                model=config.OPENAI_MODEL,
                api_key=config.OPENAI_API_KEY,
                temperature=0,
            )
            self.reasoning_llm = self.llm

        self.workers = {
            AgentType.SQL: sql_agent,
            AgentType.TRANSFORM: transform_agent,
            AgentType.ANALYSIS: analysis_agent,
            AgentType.OPTIMIZATION: optimization_agent,
            AgentType.REPORTING: reporting_agent,
            AgentType.ML: ml_agent,
        }

        self.workflow = self._build_workflow()

    def _build_workflow(self) -> StateGraph:
        workflow = StateGraph(MasterAgentState)

        workflow.add_node("parse_query", self._parse_query_node)
        workflow.add_node("plan_tasks", self._plan_tasks_node)
        workflow.add_node("execute_task", self._execute_task_node)
        workflow.add_node("reflect", self._reflect_node)
        workflow.add_node("synthesize_answer", self._synthesize_answer_node)

        workflow.set_entry_point("parse_query")
        workflow.add_edge("parse_query", "plan_tasks")
        workflow.add_edge("plan_tasks", "execute_task")

        workflow.add_conditional_edges(
            "execute_task",
            self._should_continue,
            {
                "continue": "execute_task",
                "reflect": "reflect",
                "synthesize": "synthesize_answer",
            },
        )

        workflow.add_conditional_edges(
            "reflect",
            self._should_refine,
            {
                "refine": "plan_tasks",
                "synthesize": "synthesize_answer",
            }
        )

        workflow.add_edge("synthesize_answer", END)

        return workflow.compile()

    def _parse_query_node(self, state: MasterAgentState) -> dict:
        user_query = state["user_query"]
        session_context = state.get("session_context", "")

        # print(f"[DEBUG] parsing query: {user_query}")

        context_section = ""
        if session_context:
            context_section = f"\n{session_context}\n\nNote: Current query may reference previous results.\n"

        prompt = f"""You are a payment routing analytics assistant. Parse the following user query and extract:
1. Intent: exploratory, diagnostic, optimization, reporting, or prediction
2. Merchants: list of merchant IDs mentioned (e.g., MERCHANT_A)
3. MIDs: list of MID IDs mentioned (e.g., MID_PREMIUM_001)
4. GEOs: list of geographic regions (e.g., US, UK, EU, DE)
5. Payment methods: list of methods (e.g., VISA, MASTERCARD, AMEX)
6. Time range: start and end dates if mentioned
7. Metrics: what metrics to calculate (e.g., conversion_rate, decline_rate, margin)
8. Aggregations: how to aggregate (e.g., sum, avg, count)
{context_section}
User query: "{user_query}"

Respond with a JSON object containing these fields. If a field is not mentioned, use an empty list or null.

Example response:
{{
    "intent": "exploratory",
    "merchants": ["MERCHANT_A"],
    "mids": [],
    "geos": ["US"],
    "payment_methods": [],
    "time_range": null,
    "metrics": ["conversion_rate"],
    "aggregations": ["avg"]
}}
"""

        response = self.llm.invoke(prompt)
        content = response.content

        try:
            start = content.find("{")
            end = content.rfind("}") + 1
            json_str = content[start:end]
            parsed_data = json.loads(json_str)

            # TODO: add validation for parsed fields

            parsed_query = ParsedQuery(
                intent=QueryIntent(parsed_data.get("intent", "exploratory")),
                merchants=parsed_data.get("merchants", []),
                mids=parsed_data.get("mids", []),
                geos=parsed_data.get("geos", []),
                payment_methods=parsed_data.get("payment_methods", []),
                time_range=parsed_data.get("time_range"),
                metrics=parsed_data.get("metrics", []),
                aggregations=parsed_data.get("aggregations", []),
                raw_query=user_query,
            )

            return {"parsed_query": parsed_query}

        except Exception as e:
            # print(f"[ERROR] failed to parse: {e}")
            return {
                "parsed_query": ParsedQuery(
                    intent=QueryIntent.EXPLORATORY,
                    raw_query=user_query,
                )
            }

    def _plan_tasks_node(self, state: MasterAgentState) -> dict:
        parsed_query = state["parsed_query"]

        if not parsed_query:
            return {"error": "Failed to parse query"}

        existing_tasks = state.get("tasks", [])
        is_refinement = len(existing_tasks) > 0 and state.get("iteration_count", 0) > 0

        new_tasks = []

        if self.use_reasoning and self._is_complex_query(parsed_query):
            new_tasks = self._plan_tasks_with_reasoning(state)
        else:
            if parsed_query.intent == QueryIntent.EXPLORATORY:
                new_tasks = self._plan_exploratory_tasks(parsed_query)
            elif parsed_query.intent == QueryIntent.DIAGNOSTIC:
                new_tasks = self._plan_diagnostic_tasks(parsed_query)
            elif parsed_query.intent == QueryIntent.OPTIMIZATION:
                new_tasks = self._plan_optimization_tasks(parsed_query)
            elif parsed_query.intent == QueryIntent.REPORTING:
                new_tasks = self._plan_reporting_tasks(parsed_query)
            elif parsed_query.intent == QueryIntent.PREDICTION:
                new_tasks = self._plan_prediction_tasks(parsed_query)

        if is_refinement:
            all_tasks = existing_tasks + new_tasks
            current_index = len(existing_tasks)
            print(f"\nRefinement: Adding {len(new_tasks)} new tasks")
            return {"tasks": all_tasks, "current_task_index": current_index}
        else:
            return {"tasks": new_tasks, "current_task_index": 0, "task_results": {}}

    def _is_complex_query(self, parsed_query: ParsedQuery) -> bool:
        complexity_score = 0
        complexity_score += len(parsed_query.merchants)
        complexity_score += len(parsed_query.geos)
        complexity_score += len(parsed_query.metrics)
        if parsed_query.intent in [QueryIntent.DIAGNOSTIC, QueryIntent.OPTIMIZATION, QueryIntent.PREDICTION]:
            complexity_score += 2

        # complexity_score += len(parsed_query.payment_methods)

        return complexity_score >= 3

    def _plan_tasks_with_reasoning(self, state: MasterAgentState) -> list[Task]:
        parsed_query = state["parsed_query"]
        user_query = state["user_query"]

        prompt = f"""Analyze this analytics query and create an optimal execution plan.

User Query: "{user_query}"

Parsed Intent: {parsed_query.intent.value}
Filters: merchants={parsed_query.merchants}, geos={parsed_query.geos}, methods={parsed_query.payment_methods}
Metrics: {parsed_query.metrics}

Available Agents:
- SQL: Execute database queries
- TRANSFORM: Data aggregation, pivots, filtering
- ANALYSIS: Statistics, anomaly detection, correlations
- OPTIMIZATION: Routing optimization, MID selection
- REPORTING: Generate formatted reports
- ML: Predictions, clustering

Think step-by-step about:
1. What data needs to be fetched
2. What transformations are needed
3. What analysis should be performed
4. How to present results

Provide a JSON array of tasks. Each task should have: agent type, description, dependencies (task ids).

Example:
[
    {{"agent": "SQL", "description": "Fetch transaction data", "dependencies": []}},
    {{"agent": "TRANSFORM", "description": "Aggregate by merchant", "dependencies": ["task_001"]}},
    {{"agent": "REPORTING", "description": "Format results", "dependencies": ["task_002"]}}
]
"""

        try:
            response = self.reasoning_llm.invoke(prompt)
            # response_text = response.content
            # parsed_tasks = json.loads(response_text)
            # TODO: actually parse the reasoning model response and create tasks
            return self._plan_exploratory_tasks(parsed_query)
        except:
            if parsed_query.intent == QueryIntent.EXPLORATORY:
                return self._plan_exploratory_tasks(parsed_query)
            else:
                return []

    def _plan_exploratory_tasks(self, query: ParsedQuery) -> list[Task]:
        tasks = []

        sql_query = self._build_sql_query(query)

        fetch_mode = "dataframe"
        if "COUNT(" in sql_query.upper() and "GROUP BY" not in sql_query.upper():
            fetch_mode = "scalar"

        tasks.append(
            Task(
                task_id="task_001",
                agent=AgentType.SQL,
                priority=TaskPriority.HIGH,
                parameters={
                    "query": sql_query,
                    "fetch_mode": fetch_mode,
                },
                expected_output="scalar" if fetch_mode == "scalar" else "dataframe",
            )
        )

        if fetch_mode == "dataframe":
            tasks.append(
                Task(
                    task_id="task_002",
                    agent=AgentType.REPORTING,
                    priority=TaskPriority.MEDIUM,
                    dependencies=["task_001"],
                    parameters={
                        "report_type": "table",
                        "data": None,
                        "config": {"title": "Query Results"},
                    },
                    expected_output="report",
                )
            )

        return tasks

    def _plan_diagnostic_tasks(self, query: ParsedQuery) -> list[Task]:
        tasks = []

        sql_query = self._build_sql_query(query)
        tasks.append(
            Task(
                task_id="task_001",
                agent=AgentType.SQL,
                priority=TaskPriority.HIGH,
                parameters={
                    "query": sql_query,
                    "fetch_mode": "dataframe",
                },
                expected_output="dataframe",
            )
        )

        tasks.append(
            Task(
                task_id="task_002",
                agent=AgentType.ANALYSIS,
                priority=TaskPriority.HIGH,
                dependencies=["task_001"],
                parameters={
                    "data": None,
                    "analysis_type": "statistics",
                    "config": {},
                },
                expected_output="dict",
            )
        )

        return tasks

    def _plan_optimization_tasks(self, query: ParsedQuery) -> list[Task]:
        tasks = []

        tasks.append(
            Task(
                task_id="task_001",
                agent=AgentType.OPTIMIZATION,
                priority=TaskPriority.HIGH,
                parameters={
                    "optimization_type": "routing",
                    "merchant": query.merchants[0] if query.merchants else None,
                    "geo": query.geos[0] if query.geos else None,
                    "method": query.payment_methods[0] if query.payment_methods else None,
                    "objective": "maximize_margin",
                    "config": {},
                },
                expected_output="dict",
            )
        )

        return tasks

    def _plan_reporting_tasks(self, query: ParsedQuery) -> list[Task]:
        tasks = []

        sql_query = self._build_sql_query(query)
        tasks.append(
            Task(
                task_id="task_001",
                agent=AgentType.SQL,
                priority=TaskPriority.HIGH,
                parameters={
                    "query": sql_query,
                    "fetch_mode": "dataframe",
                },
                expected_output="dataframe",
            )
        )

        tasks.append(
            Task(
                task_id="task_002",
                agent=AgentType.REPORTING,
                priority=TaskPriority.MEDIUM,
                dependencies=["task_001"],
                parameters={
                    "report_type": "summary",
                    "data": None,
                    "config": {"title": "Analytics Report"},
                },
                expected_output="report",
            )
        )

        return tasks

    def _plan_prediction_tasks(self, query: ParsedQuery) -> list[Task]:
        tasks = []

        sql_query = self._build_sql_query(query)
        tasks.append(
            Task(
                task_id="task_001",
                agent=AgentType.SQL,
                priority=TaskPriority.HIGH,
                parameters={
                    "query": sql_query,
                    "fetch_mode": "dataframe",
                },
                expected_output="dataframe",
            )
        )

        tasks.append(
            Task(
                task_id="task_002",
                agent=AgentType.ML,
                priority=TaskPriority.HIGH,
                dependencies=["task_001"],
                parameters={
                    "ml_type": "predict_approval",
                    "data": None,
                    "config": {
                        "features": ["amount", "cascadeLength"],
                        "target": "step1_approved",
                    },
                },
                expected_output="dict",
            )
        )

        return tasks

    def _build_sql_query(self, query: ParsedQuery) -> str:

        schema = """
        Database Schema:

        1. transactions table:
           - txId TEXT PRIMARY KEY
           - timestamp TEXT
           - merchant TEXT (values: MERCHANT_A, MERCHANT_B, MERCHANT_C, MERCHANT_D, MERCHANT_E)
           - method TEXT (values: VISA, MASTERCARD, AMEX)
           - geo TEXT (values: US, UK, DE, FR, AU, CA, JP)
           - currency TEXT
           - amount REAL
           - sellRate REAL
           - finalStatus TEXT (values: 'APPROVED', 'DECLINED')
           - margin REAL
           - cascadeLength INTEGER
           - step1_mid TEXT, step1_buyRate REAL, step1_approved INTEGER (0 or 1)
           - step2_mid TEXT, step2_buyRate REAL, step2_approved INTEGER (0 or 1)
           - step3_mid TEXT, step3_buyRate REAL, step3_approved INTEGER (0 or 1)

        2. mids_config table:
           - id TEXT PRIMARY KEY
           - buyRate REAL
           - baseConvRate REAL
           - max_limit INTEGER
           - geoStrength TEXT

        3. merchant_rates table:
           - merchant_id TEXT PRIMARY KEY
           - sellRate REAL
        """

        prompt = f"""{schema}

User Query: "{query.raw_query}"

Parsed Information:
- Intent: {query.intent.value}
- Merchants: {', '.join(query.merchants) if query.merchants else 'all'}
- GEOs: {', '.join(query.geos) if query.geos else 'all'}
- Methods: {', '.join(query.payment_methods) if query.payment_methods else 'all'}
- Metrics: {', '.join(query.metrics) if query.metrics else 'none specified'}

Generate a SQL query to answer the user's question. Return ONLY the SQL query, no explanations.

Important rules:
- For "declined" transactions use: WHERE finalStatus = 'DECLINED'
- For "approved" transactions use: WHERE finalStatus = 'APPROVED'
- For counts use: SELECT COUNT(*) or SELECT COUNT(DISTINCT ...)
- For aggregations use appropriate GROUP BY
- Use proper column names from the schema
- Limit to 1000 rows for SELECT * queries

SQL Query:"""

        try:
            response = self.llm.invoke(prompt)
            sql = response.content.strip()

            if sql.startswith("```"):
                lines = sql.split("\n")
                sql = "\n".join([line for line in lines if not line.startswith("```")])
                sql = sql.strip()

            if sql.lower().startswith("sql"):
                sql = sql[3:].strip()

            return sql

        except Exception as e:
            sql = "SELECT * FROM transactions WHERE 1=1"

            if query.merchants:
                merchants_str = ", ".join([f"'{m}'" for m in query.merchants])
                sql += f" AND merchant IN ({merchants_str})"

            if query.geos:
                geos_str = ", ".join([f"'{g}'" for g in query.geos])
                sql += f" AND geo IN ({geos_str})"

            if query.payment_methods:
                methods_str = ", ".join([f"'{m}'" for m in query.payment_methods])
                sql += f" AND method IN ({methods_str})"

            sql += " LIMIT 1000"
            return sql

    def _execute_task_node(self, state: MasterAgentState) -> dict:
        tasks = state["tasks"]
        current_index = state["current_task_index"]
        task_results = state.get("task_results", {})

        if current_index >= len(tasks):
            return {}

        task = tasks[current_index]

        for dep_id in task.dependencies:
            if dep_id not in task_results:
                return {"error": f"Dependency {dep_id} not satisfied"}

        if task.dependencies and "data" in task.parameters and task.parameters["data"] is None:
            dep_id = task.dependencies[0]
            task.parameters["data"] = task_results[dep_id].get("result")

        worker = self.workers[task.agent]
        task.started_at = datetime.now()
        result = worker.execute(task)
        task.completed_at = datetime.now()

        task_results[task.task_id] = result

        return {
            "task_results": {task.task_id: result},
            "current_task_index": current_index + 1,
        }

    def _should_continue(self, state: MasterAgentState) -> str:
        current_index = state["current_task_index"]
        total_tasks = len(state["tasks"])

        if current_index >= total_tasks:
            return "reflect"
        return "continue"

    def _reflect_node(self, state: MasterAgentState) -> dict:
        task_results = state.get("task_results", {})
        user_query = state["user_query"]
        iteration_count = state.get("iteration_count", 0)
        reasoning_steps = state.get("reasoning_steps", [])

        MAX_ITERATIONS = 3

        if iteration_count >= MAX_ITERATIONS:
            reasoning_steps.append(f"[Iteration {iteration_count}] Max iterations reached, proceeding to synthesis")
            return {
                "needs_refinement": False,
                "reasoning_steps": reasoning_steps,
            }

        results_summary = []
        count = 0
        for task_id, result in task_results.items():
            if result.get("status") == "success":
                res_data = result.get("result")
                metadata = result.get("metadata", {})
                if isinstance(res_data, (int, float)):
                    results_summary.append(f"- {task_id}: Result = {res_data}")
                elif "rows" in metadata:
                    results_summary.append(f"- {task_id}: {metadata['rows']} rows returned")
                count += 1

        reflection_prompt = f"""You are analyzing results from a multi-agent analytics system.

User Query: "{user_query}"

Current Results:
{chr(10).join(results_summary)}

Current Iteration: {iteration_count + 1}

Analyze if the current results fully answer the user's query. Consider:
1. Are the results complete and sufficient?
2. Are there missing insights or data needed?
3. Would additional analysis improve the answer?

Respond with JSON:
{{
    "is_complete": true/false,
    "reasoning": "your analysis",
    "additional_actions": ["list of additional tasks needed, if any"]
}}

Return ONLY valid JSON, no other text."""

        try:
            response = self.llm.invoke(reflection_prompt)
            reflection_text = response.content.strip()

            if reflection_text.startswith("```"):
                lines = reflection_text.split("\n")
                reflection_text = "\n".join([line for line in lines if not line.startswith("```")])
                reflection_text = reflection_text.strip()

            if reflection_text.lower().startswith("json"):
                reflection_text = reflection_text[4:].strip()

            reflection = json.loads(reflection_text)

            is_complete = reflection.get("is_complete", True)
            reasoning = reflection.get("reasoning", "")
            additional_actions = reflection.get("additional_actions", [])

            step = f"[Iteration {iteration_count + 1}] Reflection: {reasoning}"
            reasoning_steps.append(step)
            print(f"\n{step}")

            needs_refinement = not is_complete and len(additional_actions) > 0

            if needs_refinement:
                refinement_step = f"[Iteration {iteration_count + 1}] Additional actions needed: {', '.join(additional_actions)}"
                reasoning_steps.append(refinement_step)
                print(f"{refinement_step}")

            return {
                "needs_refinement": needs_refinement,
                "reasoning_steps": reasoning_steps,
                "iteration_count": iteration_count + 1,
            }

        except Exception as e:
            reasoning_steps.append(f"[Iteration {iteration_count + 1}] Reflection error: {str(e)}, proceeding to synthesis")
            return {
                "needs_refinement": False,
                "reasoning_steps": reasoning_steps,
                "iteration_count": iteration_count + 1,
            }

    def _should_refine(self, state: MasterAgentState) -> str:
        needs_refinement = state.get("needs_refinement", False)

        if needs_refinement:
            return "refine"
        return "synthesize"

    def _synthesize_answer_node(self, state: MasterAgentState) -> dict:
        task_results = state.get("task_results", {})
        user_query = state["user_query"]

        summary_parts = []
        i = 0
        for task_id, result in task_results.items():
            if result.get("status") == "success":
                res_data = result.get("result")
                metadata = result.get("metadata", {})

                if isinstance(res_data, str):
                    summary_parts.append(res_data)
                elif isinstance(res_data, (int, float)):
                    summary_parts.append(f"Result: {res_data}")
                else:
                    if "rows" in metadata:
                        summary_parts.append(f"Result: {metadata['rows']} rows returned")
                        if "columns" in metadata:
                            summary_parts.append(f"Columns: {', '.join(metadata['columns'])}")
            i = i + 1

        prompt = f"""Based on the following analysis results, provide a concise answer to the user's query.

User query: "{user_query}"

Results:
{chr(10).join(summary_parts[:10])}

Provide a clear, direct answer with specific numbers if available.
"""

        try:
            response = self.llm.invoke(prompt)
            final_answer = response.content
        except:
            final_answer = f"Analysis complete. {len(task_results)} tasks executed."

        return {"final_answer": final_answer}

    def process_query(self, user_query: str, session_context: str = "") -> dict[str, Any]:
        initial_state = MasterAgentState(
            user_query=user_query,
            parsed_query=None,
            tasks=[],
            task_results={},
            current_task_index=0,
            final_answer=None,
            error=None,
            reasoning_steps=[],
            iteration_count=0,
            needs_refinement=False,
            session_context=session_context,
        )

        result = self.workflow.invoke(initial_state)

        return {
            "query": user_query,
            "parsed_query": result.get("parsed_query"),
            "tasks_executed": len(result.get("tasks", [])),
            "final_answer": result.get("final_answer"),
            "error": result.get("error"),
            "task_results": result.get("task_results", {}),
            "reasoning_steps": result.get("reasoning_steps", []),
            "iteration_count": result.get("iteration_count", 0),
        }


master_agent = MasterAgent()
