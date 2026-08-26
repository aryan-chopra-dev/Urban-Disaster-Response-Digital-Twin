import numpy as np
import pandas as pd
from scipy import stats
from src.utils.logger import logger

def analyze_heavy_rainfall_effect(df: pd.DataFrame) -> dict:
    """Hypothesis Test: Heavy rainfall vs Incident frequency.
    
    H0: Mean incident count during heavy rainfall is equal to normal conditions.
    H1: Mean incident count during heavy rainfall is significantly higher.
    
    Returns test statistics, p-value, effect size (Cohen's d), and 95% CI.
    """
    logger.info("Performing Hypothesis Test: Heavy Rainfall vs Incident Frequency...")
    
    if df.empty or "precipitation_1h" not in df.columns or "incident_count" not in df.columns:
        raise ValueError("DataFrame must contain 'precipitation_1h' and 'incident_count' columns.")
        
    heavy_rain = df[df["precipitation_1h"] > 5.0]["incident_count"]
    normal_weather = df[df["precipitation_1h"] <= 5.0]["incident_count"]
    
    if len(heavy_rain) < 2 or len(normal_weather) < 2:
        logger.warning("Insufficient data samples for heavy rain hypothesis test.")
        return {"error": "Insufficient sample size"}

    # Normality test
    _, norm_p_heavy = stats.shapiro(heavy_rain[:500]) if len(heavy_rain) >= 3 else (0, 0)
    
    # Mann-Whitney U test (non-parametric fallback if non-normal)
    u_stat, u_pval = stats.mannwhitneyu(heavy_rain, normal_weather, alternative='greater')
    
    # Welch's t-test (two-sample unequal variance)
    t_stat, t_pval = stats.ttest_ind(heavy_rain, normal_weather, equal_var=False, alternative='greater')
    
    # Cohen's d effect size
    n1, n2 = len(heavy_rain), len(normal_weather)
    s1, s2 = np.std(heavy_rain, ddof=1), np.std(normal_weather, ddof=1)
    s_pooled = np.sqrt(((n1 - 1) * s1**2 + (n2 - 1) * s2**2) / (n1 + n2 - 2))
    cohens_d = (np.mean(heavy_rain) - np.mean(normal_weather)) / (s_pooled + 1e-8)
    
    # 95% Confidence Interval for difference in means
    diff_mean = np.mean(heavy_rain) - np.mean(normal_weather)
    se_diff = np.sqrt((s1**2 / n1) + (s2**2 / n2))
    ci_lower = diff_mean - 1.96 * se_diff
    ci_upper = diff_mean + 1.96 * se_diff
    
    results = {
        "null_hypothesis": "Heavy rainfall does not affect incident count.",
        "alternative_hypothesis": "Heavy rainfall significantly increases incident count.",
        "mean_heavy_rain": float(np.mean(heavy_rain)),
        "mean_normal": float(np.mean(normal_weather)),
        "difference_in_means": float(diff_mean),
        "ci_95": [float(ci_lower), float(ci_upper)],
        "t_statistic": float(t_stat),
        "p_value_ttest": float(t_pval),
        "mann_whitney_u": float(u_stat),
        "p_value_mann_whitney": float(u_pval),
        "cohens_d": float(cohens_d),
        "is_significant_p05": bool(t_pval < 0.05),
        "business_interpretation": (
            "Heavy rainfall statistically significantly increases 311 incident volume, "
            f"with an average increase of {diff_mean:.2f} incidents per zone-hour (Cohen's d = {cohens_d:.2f})."
            if t_pval < 0.05 else "No statistically significant difference detected."
        )
    }
    
    logger.info("Hypothesis test completed. Significant: %s, p-value: %.5e", results["is_significant_p05"], t_pval)
    return results
