"""
Pydantic schemas for the RanSMAP web application.
"""
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class TimelineData(BaseModel):
    t: List[float] = Field(..., description="Timestamps from 0.0 to 29.9s (0.1s step)")
    throughput_r_mb: List[float] = Field(..., description="Read throughput in MB/s")
    throughput_w_mb: List[float] = Field(..., description="Write throughput in MB/s")
    entropy_storage: List[float] = Field(..., description="Shannon entropy of storage writes [0..8]")
    entropy_memory: List[float] = Field(..., description="Shannon entropy of memory writes [0..8]")


class DetectionSummary(BaseModel):
    peak_write_mb: float
    peak_storage_entropy: float
    peak_memory_entropy: float
    total_4kb_pages: int
    total_2mb_pages: int
    total_mmio_pages: int


class FeatureAttribution(BaseModel):
    key: str
    label: str
    group: str
    importance_pct: float
    contribution: float
    direction: str
    value: float
    baseline: float
    unit: str
    description: str


class ExplanationReason(BaseModel):
    severity: str
    title: str
    detail: str
    feature: Optional[str] = None
    value: Optional[float] = None


class Explanation(BaseModel):
    method: str
    target: str
    summary: str
    confidence: float
    top_features: List[FeatureAttribution] = Field(default_factory=list)
    feature_attributions: List[FeatureAttribution] = Field(default_factory=list)
    reasons: List[ExplanationReason] = Field(default_factory=list)
    protective_factors: List[ExplanationReason] = Field(default_factory=list)
    timeline_importance: List[float] = Field(default_factory=list)
    generated_at: str


class LLMBehaviorObservation(BaseModel):
    behavior: str
    evidence: str = ""
    implication: str = ""


class LLMExplanationResponse(BaseModel):
    scan_id: int
    verdict: str
    confidence: float
    source: str = Field(..., description="'llm' for external AI, otherwise 'analyst' for the built-in XAI analyst")
    provider: Optional[str] = None
    model: Optional[str] = None
    generated_at: str
    headline: str
    verdict_explanation: str
    suspicious_behaviors: List[LLMBehaviorObservation] = Field(default_factory=list)
    security_implications: List[str] = Field(default_factory=list)
    recommended_precautions: List[str] = Field(default_factory=list)
    confidence_note: str = ""
    disclaimer: str = ""
    notice: Optional[str] = None
    fallback_reason: Optional[str] = None


class NoveltySignal(BaseModel):
    name: str
    value: float
    threshold: float
    severity: str
    description: str


class UnknownPattern(BaseModel):
    score: float
    detected: bool
    label: str
    summary: str
    classification: str
    model_uncertainty: float
    ood_feature_count: int
    ood_features: List[str] = Field(default_factory=list)
    signals: List[NoveltySignal] = Field(default_factory=list)
    generated_at: str


class DetectionResponse(BaseModel):
    scan_id: int
    model_id: str
    verdict: str                  # "ransomware" or "benign"
    probability: float            # 0.0 to 1.0 (confidence of verdict)
    class_probs: Dict[str, float] # probabilities per class
    timeline: TimelineData
    summary: DetectionSummary
    model_version_id: Optional[int] = None
    model_version_label: Optional[str] = None
    explanation: Optional[Explanation] = None
    novelty: Optional[UnknownPattern] = None


class ScanHistoryItem(BaseModel):
    scan_id: int
    timestamp: str
    source_name: str
    verdict: str
    probability: float
    model_id: Optional[str] = None
    model_version_id: Optional[int] = None
    source_type: Optional[str] = None
    is_demo: Optional[bool] = False
    has_novelty: Optional[bool] = False


class EvaluationMetricsResponse(BaseModel):
    model_id: str
    mode: str
    paper_reference_f1: float
    measured_mean_f1: float
    measured_best_f1: float
    f1_runs: List[float]
    paper_comparison: Dict[str, Any]


class DatasetManifestResponse(BaseModel):
    total_executions: int
    total_csv_files: int
    data_size_gb: float
    groups: Dict[str, Any]
    approved_submissions: Optional[int] = 0


# ---------------------------------------------------------------------------
# Developer dashboard / datasets / models
# ---------------------------------------------------------------------------
class DatasetSubmitResponse(BaseModel):
    dataset: Dict[str, Any]
    message: str


class DatasetReviewRequest(BaseModel):
    notes: str = ""


class ModelActionRequest(BaseModel):
    notes: str = ""


class AnalyticsOverviewResponse(BaseModel):
    totals: Dict[str, Any]
    trend: List[Dict[str, Any]]
    top_sources: List[Dict[str, Any]]
    model_usage: List[Dict[str, Any]]
