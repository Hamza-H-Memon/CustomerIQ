from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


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


class CustomerRow(BaseModel):
    customer_id: int
    country: str
    age: int
    balance: float
    products_number: int
    active_member: bool
    churned: bool
    churn_score: float
    flagged: bool
    segment: str


class CustomerPage(BaseModel):
    total: int
    limit: int
    offset: int
    items: list[CustomerRow]


class Contribution(BaseModel):
    feature: str
    value: bool | int | float
    contribution: float


class Explanation(BaseModel):
    base_value: float
    contributions: list[Contribution]


class CustomerDetail(CustomerRow):
    credit_score: int
    gender: str
    tenure: int
    credit_card: bool
    estimated_salary: float
    split: str
    explanation: Explanation

class CustomerInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    credit_score: int = Field(ge=300, le=900)
    country: Literal["France", "Germany", "Spain"]
    gender: Literal["Female", "Male"]
    age: int = Field(ge=18, le=100)
    tenure: int = Field(ge=0, le=50)
    balance: float = Field(ge=0)
    products_number: int = Field(ge=1, le=4)
    credit_card: bool
    active_member: bool
    estimated_salary: float = Field(ge=0)


class PredictionResult(BaseModel):
    churn_score: float
    flagged: bool
    threshold: float
    segment: str
    explanation: Explanation