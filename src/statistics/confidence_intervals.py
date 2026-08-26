import numpy as np
import pandas as pd
from scipy import stats
from src.utils.logger import logger

def compute_confidence_intervals(df: pd.DataFrame, group_col: str, val_col: str, confidence: float = 0.95) -> pd.DataFrame:
    """Computes mean, standard error, and confidence intervals for a value column grouped by group_col."""
    logger.info("Calculating %d%% Confidence Intervals for '%s' grouped by '%s'...", int(confidence * 100), val_col, group_col)
    
    results = []
    for name, group in df.groupby(group_col):
        vals = group[val_col].dropna().values
        n = len(vals)
        if n == 0:
            continue
            
        mean = np.mean(vals)
        sem = stats.sem(vals) if n > 1 else 0.0
        
        if n > 1 and sem > 0:
            h = sem * stats.t.ppf((1 + confidence) / 2., n - 1)
        else:
            h = 0.0
            
        results.append({
            group_col: name,
            "count": n,
            "mean": float(mean),
            "std": float(np.std(vals, ddof=1)) if n > 1 else 0.0,
            "sem": float(sem),
            "ci_lower": float(mean - h),
            "ci_upper": float(mean + h)
        })
        
    res_df = pd.DataFrame(results)
    logger.info("Confidence intervals calculated for %d groups.", len(res_df))
    return res_df
