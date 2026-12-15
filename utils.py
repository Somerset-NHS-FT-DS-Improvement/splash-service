import statsmodels.api as sm
import scipy.stats as stats
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 14,
    "axes.labelsize": 12,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "axes.linewidth": 0.8,
    "pdf.fonttype": 42
})

styles = {
    "All": ("A. Overall cohort", "#555555"),
    "Y": ("B. Psychology support group", "#0072B2"),
    "N": ("C. No psychology support", "#D55E00")
}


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


def plot_z_scores(df, ylabel, filename):
    """
    Plot mean z-scores with 95% confidence intervals by psychology group
    at 0, 6 and 12 months, saving figures as PDF and PNG.
    """
    fig, axes = plt.subplots(1, 3, figsize=(10, 4), sharey=True)

    for ax, (group, (label, color)) in zip(axes, styles.items()):

        d = df[
            (df["psychology"] == group) &
            (df["type"].isin(["month_0", "month_6", "month_12"]))
        ].copy()

        d["month"] = d["type"].map({
            "month_0": 0,
            "month_6": 6,
            "month_12": 12
        })
        d = d.sort_values("month")

        x = d["month"].to_numpy(dtype=float)
        y = d["mean"].to_numpy(dtype=float)

        ax.errorbar(
            x, y,
            yerr=[
                y - d["lower_95"].to_numpy(dtype=float),
                d["upper_95"].to_numpy(dtype=float) - y
            ],
            fmt="o-",
            color=color,
            linewidth=1.8,
            markersize=7,
            markerfacecolor="white",
            markeredgewidth=1.8,
            capsize=4,
            capthick=1.2,
            elinewidth=1.2
        )

        ax.set_title(label, loc="left", fontsize=14, pad=14)
        ax.set_xticks([0, 6, 12])
        ax.set_xlim(-1, 13)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#EAEAEA", linewidth=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(direction="out", length=4, width=0.8)

    axes[0].set_ylabel(ylabel, fontsize=14)
    fig.supxlabel("Time (months)", fontsize=14, y=0.05)
    fig.tight_layout(w_pad=2)

    fig.savefig(f"{filename}.pdf", bbox_inches="tight")
    fig.savefig(f"{filename}.png", dpi=800, bbox_inches="tight")

    plt.show()
    plt.close(fig)