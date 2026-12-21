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