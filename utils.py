import statsmodels.api as sm
import scipy.stats as stats
import pandas as pd


def ttest_welch(group_A, group_B):
    """
    Runs t-test with equal_var=False performing Welch’s t-test.
    Inputs:
        group_A - pandas.Series
        group_B - pandas.Series
    returns:
        Mean difference and 95% confidence interval - Tuple 
    """

    test = stats.ttest_ind(
        group_A,
        group_B,
        equal_var=False
    )
    
    ci = test.confidence_interval(confidence_level=0.95)
    
    mean_diff = group_A.mean() - group_B.mean()
    
    return (mean_diff, ci.low, ci.high)


def mean_ci(x, confidence=0.95):
    """
    Runs t-test for series.
    Inputs:
        x - pandas.Series
    returns:
        Mean difference and specified confidence interval - Tuple 
    """
    x = x.dropna()

    mean = x.mean()
    se = stats.sem(x)

    ci_low, ci_high = stats.t.interval(
        confidence,
        df=len(x) - 1,
        loc=mean,
        scale=se
    )

    return mean, ci_low, ci_high


def summarise_data(input_data, psychology_name, cols=["month_0", "month_6", "month_12", "baseline_to_month_6", "baseline_to_month_12"]):
    """
    Summary metrics for input data
    Inputs:
        input_data - pandas.DataFrame
        psychology_name - string
        cols (must be in input_data) - List
    returns:
        Summary data - pandas.DataFrame
    """
    
    summary_df = pd.DataFrame(data={}, columns = ["type", "mean", "lower_95", "upper_95", "std", "n", "psychology"])
    
    for idx, col in enumerate(cols):
        summary_df.loc[len(summary_df), ["mean", "lower_95", "upper_95"]] = mean_ci(input_data[col])   
        summary_df.loc[len(summary_df)-1, "std"] = input_data[col].std()
        summary_df.loc[len(summary_df)-1, "median"] = input_data[col].median()
        summary_df.loc[len(summary_df)-1, "lower_iqr"] = input_data[col].quantile(0.25)
        summary_df.loc[len(summary_df)-1, "upper_iqr"] = input_data[col].quantile(0.75)
        summary_df.loc[len(summary_df)-1, "type"] = col
        summary_df.loc[len(summary_df)-1, "n"] = len(input_data[col].dropna())
        summary_df.loc[len(summary_df)-1, "psychology"] = psychology_name

    return summary_df