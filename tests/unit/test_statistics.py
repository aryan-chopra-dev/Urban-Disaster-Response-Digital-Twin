import pytest
import pandas as pd
import numpy as np
from src.statistics.hypothesis_testing import analyze_heavy_rainfall_effect
from src.statistics.anova import run_one_way_anova
from src.statistics.confidence_intervals import compute_confidence_intervals

def test_hypothesis_testing():
    np.random.seed(42)
    df = pd.DataFrame({
        "precipitation_1h": [0.0] * 50 + [10.0] * 50,
        "incident_count": list(np.random.poisson(lam=1.0, size=50)) + list(np.random.poisson(lam=4.0, size=50))
    })
    
    res = analyze_heavy_rainfall_effect(df)
    assert "p_value_ttest" in res
    assert res["is_significant_p05"] is True
    assert res["difference_in_means"] > 0

def test_anova():
    df = pd.DataFrame({
        "zone_group": ["ZoneA"] * 20 + ["ZoneB"] * 20 + ["ZoneC"] * 20,
        "resolution_hours": [2.0] * 20 + [5.0] * 20 + [10.0] * 20
    })
    res = run_one_way_anova(df, group_col="zone_group", val_col="resolution_hours")
    assert res["is_significant_p05"] is True
    assert res["f_statistic"] > 0

def test_confidence_intervals():
    df = pd.DataFrame({
        "borough": ["MANHATTAN"] * 30 + ["BROOKLYN"] * 30,
        "incident_count": list(range(30)) + list(range(10, 40))
    })
    res = compute_confidence_intervals(df, group_col="borough", val_col="incident_count")
    assert len(res) == 2
    assert "ci_lower" in res.columns
    assert "ci_upper" in res.columns
