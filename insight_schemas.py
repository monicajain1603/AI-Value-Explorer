"""Structured response models for executive AI platform analysis."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


MetricClassification = Literal[
    "measured_activity",
    "hypothesis",
    "modeled_estimate",
]


class StrictInsightModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class MetricReference(StrictInsightModel):
    metric_id: str = Field(
        description=(
            "Exact dotted path to a numeric metric in the supplied context, "
            "such as adoption_metrics.workflow_adoption_percent."
        )
    )
    value: float | None = Field(
        description="The exact numeric value copied from that context path, or null."
    )


class ExecutiveSummary(StrictInsightModel):
    statement: str = Field(description="Concise executive-level summary.")
    metric_references: list[MetricReference] = Field(
        description="Context metrics supporting factual claims in the summary."
    )


class BusinessObservation(StrictInsightModel):
    statement: str = Field(description="One concise, context-supported observation.")
    classification: MetricClassification
    metric_references: list[MetricReference] = Field(
        description="Exact context metrics supporting the observation."
    )


class BusinessRisk(StrictInsightModel):
    kind: Literal["risk", "opportunity"]
    statement: str
    classification: MetricClassification
    metric_references: list[MetricReference]


class Recommendation(StrictInsightModel):
    priority: Literal[1, 2, 3]
    action: str = Field(description="Specific leadership action.")
    rationale: str
    metric_references: list[MetricReference]


class DataLimitation(StrictInsightModel):
    statement: str
    metric_references: list[MetricReference] = Field(
        description="Affected context metrics, including metrics whose values are null."
    )


class ExecutiveInsightReport(StrictInsightModel):
    executive_summary: ExecutiveSummary
    adoption_engagement_observations: list[BusinessObservation]
    operational_performance_observations: list[BusinessObservation]
    business_value_observations: list[BusinessObservation]
    business_risks: list[BusinessRisk]
    prioritized_recommendations: list[Recommendation]
    data_limitations: list[DataLimitation]
