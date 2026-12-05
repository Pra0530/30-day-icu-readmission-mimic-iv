"""Unit tests for Step 3: RiskDashboard and risk tier assignment."""

from dashboard.app import RiskDashboard
from src.run_pipeline import assign_risk_tier


def test_assign_risk_tier():
    assert assign_risk_tier(0.45) == "HIGH RISK"
    assert assign_risk_tier(0.20) == "MEDIUM RISK"
    assert assign_risk_tier(0.05) == "LOW RISK"


def test_risk_dashboard_init():
    dash = RiskDashboard()
    assert dash.risk_tier == "LOW RISK"
    assert isinstance(dash.top_factors, list)
