from pydantic import BaseModel


class SegmentStats(BaseModel):
    segment: str
    customers: int
    flagged: int
    churn_rate: float
    avg_score: float


class Summary(BaseModel):
    model_version_id: int
    model_name: str
    threshold: float
    scored_customers: int
    flagged: int
    actual_churners: int
    churners_caught: int
    missed_churners: int
    false_alarms: int
    total_cost: int