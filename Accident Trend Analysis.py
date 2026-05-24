"""Understanding road accident trends and factors is important for making informed
safety decisions and infrastructure improvements. In this script, we will analyze
the India Road Accident dataset using Python to find meaningful insights.
We aim to answer questions such as:

1. How are accidents distributed across the hours of the day? (step-7)
2. What is the severity of accidents across different road types? (step-8)
3. How do weather conditions correlate with the types of vehicles involved? (step-9)
4. Identify the states with the highest number of accidents. (step-10)"""

# Step 1: Importing necessary Python libraries.

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Set aesthetic style
sns.set_theme(style="whitegrid")
plt.rcParams["figure.figsize"] = (12, 6)

# Step 2: Creating the data frame.

dataframe = pd.read_csv("d:/DAP/accident_prediction_india.csv")
dataframe.columns = dataframe.columns.str.strip()

# display all column names
print(dataframe.columns)

# setting pandas display option to display all columns
pd.set_option("display.max_columns", None)

# display top few lines of data
print(dataframe.head(5))
# display shape of data
print(dataframe.shape)

# Step 3: Data Cleaning and Preparation
"""Before moving further we need to clean and process the data.
1. Extract 'Hour' from 'Time of Day' to facilitate temporal analysis."""


def handleTime(value):
    try:
        return pd.to_datetime(value, format="%H:%M:%S").hour
    except:
        try:
            return pd.to_datetime(value).hour
        except:
            return None


dataframe["Hour"] = dataframe["Time of Day"].apply(handleTime)
if dataframe["Hour"].isnull().sum() > 0:
    # Fallback to simple regex if datetime parsing fails
    dataframe["Hour"] = dataframe["Hour"].fillna(
        dataframe["Time of Day"].str.extract(r"(\d+)")[0].astype(float)
    )

print("----------After cleaning time column, printing top few records")
print(dataframe[["Time of Day", "Hour"]].head())

# Step 4: Getting summary of the dataframe using df.info()
print("----------Dataset summary------------------")
dataframe.info()

# Step 4.1: Getting description of the dataframe using df.describe()
print("----------Dataset description------------------")
print(dataframe.describe())

# Step 5: Checking for missing or null values to identify any data gaps (EDA)
print("---------Checking for missing or null values")
print(dataframe.isnull().sum())

# Step 6: Handling missing data: filling gaps
"""Filling missing categorical and numerical data as necessary for the plots.
For this dataset, we will apply a forward and backward fill strategy for simplicity 
as the dataset primarily consists of categorical environmental factors."""

df_cleaned = dataframe.ffill().bfill()
print("----------Displaying null value count after handling missing data")
print(df_cleaned.isnull().sum())
dataframe = df_cleaned

# Step 7: Exploring Accident Frequency by Hour (EDA - Univariate Analysis)
"""sns.lineplot or countplot is used to visualize the temporal distribution of accidents."""

plt.figure(figsize=(10, 6))
if "Hour" in dataframe.columns and not dataframe["Hour"].isnull().all():
    hour_counts = dataframe.groupby("Hour").size().sort_index()
    sns.lineplot(
        x=hour_counts.index,
        y=hour_counts.values,
        marker="o",
        color="#E63946",
        linewidth=2.5,
    )
    plt.title("Accident Frequency by Hour of the Day")
    plt.xlabel("Hour (24-hour format)")
    plt.ylabel("Number of Accidents")
    plt.xticks(range(int(dataframe["Hour"].min()), int(dataframe["Hour"].max()) + 1))
else:
    sns.countplot(data=dataframe, x="Time of Day", color="#E63946")
    plt.title("Accident Frequency by Time of Day")
    plt.xticks(rotation=45)

plt.grid(True, linestyle="--", alpha=0.7)
plt.savefig("d:/DAP/trend1_hourly_accidents.png", dpi=300, bbox_inches="tight")
print("trend1_hourly_accidents.png saved.")

# Conclusion: Accidents tend to peak during specific high-traffic hours.

# Step 8: Exploring Accident Severity by Road Type (EDA - Bivariate Analysis)

plt.figure(figsize=(10, 6))
sns.countplot(data=dataframe, x="Road Type", hue="Accident Severity", palette="viridis")
plt.title("Accident Severity across Different Road Types")
plt.xlabel("Road Type")
plt.ylabel("Accident Count")
plt.legend(title="Severity", bbox_to_anchor=(1.05, 1), loc="upper left")
plt.xticks(rotation=45)
plt.savefig("d:/DAP/trend2_severity_road_type.png", dpi=300, bbox_inches="tight")
print("trend2_severity_road_type.png saved.")

# Conclusion: Certain road types experience a higher count of severe and fatal accidents compared to others.

# Step 9: Weather Conditions vs Vehicle Types (EDA - Bivariate Analysis)
"""A heatmap is highly effective for visualizing the intersection of two categorical variables."""

plt.figure(figsize=(14, 8))
cross_tab = pd.crosstab(
    dataframe["Weather Conditions"], dataframe["Vehicle Type Involved"]
)
sns.heatmap(
    cross_tab,
    annot=True,
    fmt="d",
    cmap="YlGnBu",
    cbar_kws={"label": "Number of Accidents"},
)
plt.title("Heatmap: Weather Conditions vs Vehicle Types")
plt.xlabel("Vehicle Type Involved")
plt.ylabel("Weather Conditions")
plt.savefig("d:/DAP/trend3_weather_vehicle_heatmap.png", dpi=300, bbox_inches="tight")
print("trend3_weather_vehicle_heatmap.png saved.")

# Conclusion: Specific weather conditions like rain or fog disproportionately affect certain vehicle types like two-wheelers.

# Step 10: Identify the States with the Most Accidents

grouped_data = dataframe["State Name"].value_counts().head(5)
print("----------Top 5 States by Accident Count------------------")
print(grouped_data)

# Conclusion: Jammu and Kashmir, Kerala, and Madhya Pradesh frequently record the highest number of accidents in this sample dataset.

# Step 11: Deep state and severity analysis
state_counts = dataframe["State Name"].value_counts()
plt.figure(figsize=(14, 6))
sns.barplot(x=state_counts.index[:10], y=state_counts.values[:10], palette="magma")
plt.title("Top 10 States by Accident Count")
plt.xlabel("State Name")
plt.ylabel("Total Accident Count")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("d:/DAP/trend4_top_states.png", dpi=300, bbox_inches="tight")
print("trend4_top_states.png saved.")

if "Accident Severity" in dataframe.columns:
    state_severity = pd.crosstab(
        dataframe["State Name"], dataframe["Accident Severity"]
    )
    top_states = state_counts.index[:10]
    state_severity_top = state_severity.loc[top_states]
    state_severity_top_norm = state_severity_top.div(
        state_severity_top.sum(axis=1), axis=0
    )

    plt.figure(figsize=(14, 8))
    state_severity_top_norm.plot(kind="bar", stacked=True, colormap="viridis")
    plt.title("Normalized Accident Severity Distribution for Top 10 States")
    plt.xlabel("State Name")
    plt.ylabel("Proportion of Accident Severity")
    plt.legend(title="Severity", bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig("d:/DAP/trend5_state_severity_norm.png", dpi=300, bbox_inches="tight")
    print("trend5_state_severity_norm.png saved.")

    severe_levels = [
        x
        for x in state_severity.columns
        if "Fatal" in str(x) or "Severe" in str(x) or "High" in str(x)
    ]
    if len(severe_levels) > 0:
        high_impact = state_severity[severe_levels].sum(axis=1)
        severity_rate = (high_impact / state_counts).sort_values(ascending=False)
        print("Top 5 states by high-impact accident rate:")
        print(severity_rate.head(5))

# Step 12: Hour-of-day and day-part severity patterns
if "Hour" in dataframe.columns:
    dataframe["Day Part"] = pd.cut(
        dataframe["Hour"],
        bins=[-1, 5, 12, 17, 21, 24],
        labels=["Late Night", "Morning", "Afternoon", "Evening", "Night"],
    )

    plt.figure(figsize=(12, 6))
    sns.countplot(
        data=dataframe,
        x="Day Part",
        order=["Late Night", "Morning", "Afternoon", "Evening", "Night"],
        palette="coolwarm",
    )
    plt.title("Accidents by Time of Day Part")
    plt.xlabel("Day Part")
    plt.ylabel("Accident Count")
    plt.tight_layout()
    plt.savefig("d:/DAP/trend6_daypart_accidents.png", dpi=300, bbox_inches="tight")
    print("trend6_daypart_accidents.png saved.")

    if "Accident Severity" in dataframe.columns:
        plt.figure(figsize=(12, 6))
        sns.countplot(
            data=dataframe,
            x="Day Part",
            hue="Accident Severity",
            order=["Late Night", "Morning", "Afternoon", "Evening", "Night"],
            palette="Spectral",
        )
        plt.title("Accident Severity by Day Part")
        plt.xlabel("Day Part")
        plt.ylabel("Count")
        plt.legend(title="Severity", bbox_to_anchor=(1.05, 1), loc="upper left")
        plt.tight_layout()
        plt.savefig("d:/DAP/trend7_daypart_severity.png", dpi=300, bbox_inches="tight")
        print("trend7_daypart_severity.png saved.")

# Step 13: Numeric correlations and covariance checks
numeric_cols = dataframe.select_dtypes(include=["int64", "float64"])
print("Numeric columns used for correlation:", list(numeric_cols.columns))
if numeric_cols.shape[1] > 1:
    corr = numeric_cols.corr(method="pearson")
    plt.figure(figsize=(12, 10))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", linewidths=0.5)
    plt.title("Correlation Matrix of Numeric Features")
    plt.tight_layout()
    plt.savefig("d:/DAP/trend8_numeric_correlation.png", dpi=300, bbox_inches="tight")
    print("trend8_numeric_correlation.png saved.")
else:
    print("Not enough numeric columns to compute correlation matrix")

# Step 14: Cross-feature exploration using categorical plots
cat_cols = ["Road Type", "Weather Conditions", "Vehicle Type Involved", "Day Part"]
cat_cols = [c for c in cat_cols if c in dataframe.columns]
if "Accident Severity" in dataframe.columns:
    for c in cat_cols:
        plt.figure(figsize=(12, 5))
        sns.countplot(data=dataframe, x=c, hue="Accident Severity", palette="tab20")
        plt.title(f"Accident Severity across {c}")
        plt.xlabel(c)
        plt.ylabel("Count")
        plt.xticks(rotation=45)
        plt.legend(title="Severity", bbox_to_anchor=(1.05, 1), loc="upper left")
        plt.tight_layout()
        tag = c.replace(" ", "_").lower()
        plt.savefig(f"d:/DAP/trend14_{tag}_severity.png", dpi=300, bbox_inches="tight")
        print(f"trend14_{tag}_severity.png saved.")

if (
    "Hour" in dataframe.columns
    and "Weather Conditions" in dataframe.columns
    and "Day Part" in dataframe.columns
):
    pivot = pd.crosstab(
        dataframe["Weather Conditions"], dataframe["Day Part"], normalize="index"
    )
    plt.figure(figsize=(12, 8))
    sns.heatmap(pivot, annot=True, fmt=".2f", cmap="YlOrBr")
    plt.title("Proportion of Time-of-Day Parts by Weather Conditions")
    plt.tight_layout()
    plt.savefig(
        "d:/DAP/trend14_weather_daypart_heatmap.png", dpi=300, bbox_inches="tight"
    )
    print("trend14_weather_daypart_heatmap.png saved.")

# Step 15: Statistical significance testing (chi-square)
from scipy.stats import chi2_contingency

if "Accident Severity" in dataframe.columns:
    significant_results = []
    for c in ["Road Type", "Weather Conditions", "Vehicle Type Involved", "Day Part"]:
        if c in dataframe.columns:
            table = pd.crosstab(dataframe[c], dataframe["Accident Severity"])
            if table.shape[0] > 1 and table.shape[1] > 1:
                chi2, p, dof, expected = chi2_contingency(table)
                significant_results.append((c, chi2, p, dof))
                print(
                    f"Chi-square {c} vs Accident Severity: chi2={chi2:.2f}, p={p:.4e}, dof={dof}"
                )
    if significant_results:
        print("Columns with strong statistical associations under p<0.05:")
        for item in significant_results:
            if item[2] < 0.05:
                print("-", item[0], "p=", item[2])

# Step 16: Feature engineering for modelling readiness
if "Accident Severity" in dataframe.columns:
    severity_map = {
        lev: i for i, lev in enumerate(sorted(dataframe["Accident Severity"].unique()))
    }
    dataframe["SeverityEncoded"] = dataframe["Accident Severity"].map(severity_map)
    print("Severity mapping:", severity_map)

    if "Vehicle Type Involved" in dataframe.columns:
        vehicle_top = (
            dataframe["Vehicle Type Involved"].value_counts().nlargest(8).index.tolist()
        )
        dataframe["TopVehicle"] = dataframe["Vehicle Type Involved"].apply(
            lambda v: v if v in vehicle_top else "Other"
        )

    severity_counts = dataframe["SeverityEncoded"].value_counts(normalize=True)
    print("Severity class balance:")
    print(severity_counts)

    state_sev = pd.crosstab(
        dataframe["State Name"], dataframe["Accident Severity"], normalize="index"
    )
    print(state_sev.loc[state_counts.index[:10]])

# Step 17: Outlier and distribution review of numeric features
if numeric_cols.shape[1] > 0:
    for c in numeric_cols.columns:
        plt.figure(figsize=(10, 3))
        sns.boxplot(x=dataframe[c], color="lightblue")
        plt.title(f"Boxplot: {c}")
        plt.tight_layout()
        plt.savefig(f"d:/DAP/trend17_boxplot_{c}.png", dpi=300, bbox_inches="tight")
        print(f"trend17_boxplot_{c}.png saved.")

        plt.figure(figsize=(10, 3))
        sns.histplot(dataframe[c].dropna(), kde=True, bins=40, color="steelblue")
        plt.title(f"Distribution: {c}")
        plt.tight_layout()
        plt.savefig(f"d:/DAP/trend17_dist_{c}.png", dpi=300, bbox_inches="tight")
        print(f"trend17_dist_{c}.png saved.")

print(
    "Deep EDA script completed. Run these plots and review output images for final insights."
)
