import pandas as pd
from scipy import stats
import pingouin as pg
from src.utils.logger import logger

def run_one_way_anova(df: pd.DataFrame, group_col: str, val_col: str) -> dict:
    """Performs one-way ANOVA test to check if means differ across groups.
    
    If significant (p < 0.05), performs Tukey HSD post-hoc test for pairwise comparisons.
    """
    logger.info("Running One-Way ANOVA for '%s' across categories in '%s'...", val_col, group_col)
    
    if df.empty or group_col not in df.columns or val_col not in df.columns:
        raise ValueError(f"Columns '{group_col}' and '{val_col}' must exist in DataFrame.")
        
    clean_df = df[[group_col, val_col]].dropna()
    groups = [group[val_col].values for _, group in clean_df.groupby(group_col)]
    
    if len(groups) < 2:
        return {"error": "Need at least 2 groups for ANOVA"}
        
    # One-Way ANOVA using scipy
    f_stat, p_val = stats.f_oneway(*groups)
    
    results = {
        "group_column": group_col,
        "value_column": val_col,
        "f_statistic": float(f_stat),
        "p_value": float(p_val),
        "is_significant_p05": bool(p_val < 0.05),
        "tukey_hsd": None
    }
    
    # If significant, run Tukey HSD post-hoc test using pingouin or scipy
    if p_val < 0.05:
        logger.info("ANOVA significant (p=%.5e). Running Tukey HSD post-hoc pairwise comparison...", p_val)
        try:
            tukey = pg.pairwise_tukey(data=clean_df, dv=val_col, between=group_col)
            results["tukey_hsd"] = tukey.to_dict(orient="records")
        except Exception as e:
            logger.warning("Pingouin Tukey HSD failed: %s. Using scipy fallback.", str(e))
            tukey_res = stats.tukey_hsd(*groups)
            results["tukey_hsd"] = str(tukey_res)
            
    logger.info("ANOVA finished. F-stat: %.4f, p-val: %.5e", f_stat, p_val)
    return results
