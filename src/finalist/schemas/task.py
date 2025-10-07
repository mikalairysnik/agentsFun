"""Pydantic schemas for task management and data models."""

from datetime import datetime
from typing import Any, Literal, Optional
from enum import Enum
from pydantic import BaseModel, Field


class AgentType(str, Enum):
    """Available worker agent types."""

    SQL = "TASK_AGENT_SQL"
    TRANSFORM = "TASK_AGENT_TRANSFORM"
    ANALYSIS = "TASK_AGENT_ANALYSIS"
    OPTIMIZATION = "TASK_AGENT_OPTIMIZATION"
    REPORTING = "TASK_AGENT_REPORTING"
    ML = "TASK_AGENT_ML"


class TaskPriority(str, Enum):
    """Task priority levels."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class TaskStatus(str, Enum):
    """Task execution status."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class RetryPolicy(BaseModel):
    """Retry policy for task execution."""

    max_retries: int = Field(default=3, ge=0, le=10)
    backoff: Literal["constant", "linear", "exponential"] = "exponential"
    initial_delay: float = Field(default=1.0, ge=0.1)


class Task(BaseModel):
    """Task definition for worker agents."""

    task_id: str = Field(..., description="Unique task identifier")
    agent: AgentType = Field(..., description="Agent type to execute this task")
    priority: TaskPriority = Field(default=TaskPriority.MEDIUM)
    dependencies: list[str] = Field(default_factory=list, description="Task IDs that must complete first")
    parameters: dict[str, Any] = Field(default_factory=dict, description="Task-specific parameters")
    expected_output: str = Field(..., description="Expected output format (dataframe, dict, report, etc.)")
    timeout: int = Field(default=30, ge=1, le=600, description="Timeout in seconds")
    retry_policy: RetryPolicy = Field(default_factory=RetryPolicy)
    status: TaskStatus = Field(default=TaskStatus.PENDING)
    created_at: datetime = Field(default_factory=datetime.now)
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    error: Optional[str] = None
    result: Optional[Any] = None


class QueryIntent(str, Enum):
    """User query intent classification."""

    EXPLORATORY = "exploratory"  # "Show me conversion rates"
    DIAGNOSTIC = "diagnostic"  # "Why is decline rate high?"
    OPTIMIZATION = "optimization"  # "Optimize routing for merchant X"
    REPORTING = "reporting"  # "Generate weekly report"
    PREDICTION = "prediction"  # "Predict next month's volume"


class ParsedQuery(BaseModel):
    """Structured representation of user query."""

    intent: QueryIntent
    merchants: list[str] = Field(default_factory=list)
    mids: list[str] = Field(default_factory=list)
    geos: list[str] = Field(default_factory=list)
    payment_methods: list[str] = Field(default_factory=list)
    time_range: Optional[dict[str, str]] = None  # {"start": "2025-09-01", "end": "2025-09-30"}
    metrics: list[str] = Field(default_factory=list)  # ["conversion_rate", "decline_rate", "margin"]
    aggregations: list[str] = Field(default_factory=list)  # ["sum", "avg", "count"]
    filters: dict[str, Any] = Field(default_factory=dict)
    raw_query: str = Field(..., description="Original user query")


class WorkflowState(BaseModel):
    """State for LangGraph workflow."""

    user_query: str
    parsed_query: Optional[ParsedQuery] = None
    tasks: list[Task] = Field(default_factory=list)
    completed_tasks: list[str] = Field(default_factory=list)
    failed_tasks: list[str] = Field(default_factory=list)
    results: dict[str, Any] = Field(default_factory=dict)
    final_answer: Optional[str] = None
    error: Optional[str] = None


# Data models for database

class Transaction(BaseModel):
    """Transaction record."""

    txId: str
    timestamp: datetime
    merchant: str
    method: str
    geo: str
    currency: str
    amount: float
    sellRate: float
    finalStatus: str
    margin: float
    cascadeLength: int
    step1_mid: Optional[str] = None
    step1_buyRate: Optional[float] = None
    step1_approved: Optional[bool] = None
    step2_mid: Optional[str] = None
    step2_buyRate: Optional[float] = None
    step2_approved: Optional[bool] = None
    step3_mid: Optional[str] = None
    step3_buyRate: Optional[float] = None
    step3_approved: Optional[bool] = None


class MIDConfig(BaseModel):
    """MID configuration."""

    id: str
    buyRate: float
    baseConvRate: float
    limit: int
    geoStrength: str


class MerchantRate(BaseModel):
    """Merchant sell rate configuration."""

    merchant_id: str
    sellRate: float
