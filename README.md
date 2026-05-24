# India Road Accident Data Analysis (Accident Trend Analysis)

Understanding road accident trends and factors is crucial for making informed safety decisions, planning infrastructure improvements, and developing policy measures. This project analyzes the India Road Accident dataset using Python to identify key accident trends, temporal patterns, environmental factors, and statistical significance of different variables.

## Project Objectives

We aim to answer critical questions such as:
1. **Temporal Distribution**: How are accidents distributed across the hours of the day and parts of the day? (Step 7 & 12)
2. **Road Type & Severity**: What is the severity of accidents across different road types? (Step 8)
3. **Weather & Vehicles**: How do weather conditions correlate with the types of vehicles involved in accidents? (Step 9)
4. **State-Level Distribution**: Which Indian states record the highest number of accidents, and what are their severity profiles? (Step 10 & 11)
5. **Statistical Significance**: Are categorical environmental factors like road type or weather conditions statistically associated with accident severity (using Chi-Square tests)? (Step 15)

---

## File Structure

The project directory consists of the following key files:
- [Accident Trend Analysis.py](file:///d:/DAP/TY5-37/Accident%20Trend%20Analysis.py): Python script that runs the entire end-to-end data cleaning, EDA, visualization, statistical testing, and feature engineering.
- [Accident Trend Analysis.ipynb](file:///d:/DAP/TY5-37/Accident%20Trend%20Analysis.ipynb): Jupyter Notebook containing step-by-step interactive code execution and inline visual plots.
- [Accident Trend Analysis.csv](file:///d:/DAP/TY5-37/Accident%20Trend%20Analysis.csv): The local sample dataset used for the analysis.
- [requirements.txt](file:///d:/DAP/TY5-37/requirements.txt): List of python library dependencies required to run the code.
- [TY5-37.pdf](file:///d:/DAP/TY5-37/TY5-37.pdf): Accompanying project description or report document.

---

## Installation & Setup

Follow these steps to set up the project on your local machine.

### 1. Set Up a Virtual Environment (venv)
It is recommended to use a virtual environment to manage dependencies locally.

**On Windows (Command Prompt/PowerShell):**
```cmd
# Create virtual environment
python -m venv venv

# Activate virtual environment
venv\Scripts\activate
```

**On macOS/Linux:**
```bash
# Create virtual environment
python3 -m venv venv

# Activate virtual environment
source venv/bin/activate
```

### 2. Install Dependencies
Once the virtual environment is active, install the required packages using:
```bash
pip install -r requirements.txt
```

---

## Analysis & Implementation Workflow

The analysis code is organized into sequential steps:
1. **Libraries Import**: Importing `pandas`, `numpy`, `matplotlib`, `seaborn`, and `scipy`.
2. **Data Ingestion**: Loading and parsing the dataset columns.
3. **Data Cleaning & Preparation**: Extracting hour-of-day integer values from raw timestamps.
4. **Summary & Profiling**: Summary stats using `info()` and descriptive stats using `describe()`.
5. **Missing Value Check**: Inspecting and identifying data gaps.
6. **Data Imputation**: Applying forward/backward fill strategy for missing environmental/license details.
7. **Univariate Analysis**: Plotting hourly accident frequencies.
8. **Bivariate Analysis (Road vs Severity)**: Visualizing accident severity across national highways, urban roads, state highways, etc.
9. **Categorical Interaction Heatmap**: Crosstab correlation showing how weather conditions affect vehicle types involved.
10. **Geographical Profiling**: Identifying the top states with the highest accident counts.
11. **Deep State Severity Analysis**: Analyzing normalized severity distributions for the top 10 states.
12. **Day Part Severity Patterns**: Categorizing hours into Late Night, Morning, Afternoon, Evening, and Night segments to find temporal peaks.
13. **Correlation Matrix**: Computing pearson correlation heatmaps for numeric features.
14. **Cross-Feature Exploration**: Visualizing severity distribution across various environmental factors.
15. **Statistical Significance Testing**: Executing Chi-Square contingency tests to verify p-value associations with accident severity.
16. **Feature Engineering**: Encoding the target severity variable and preparing the feature set for modelling.
17. **Outlier and Distribution Review**: Generating boxplots and histograms for numeric columns.

---

## How to Run

### Run the Python Script
To execute the complete analysis script and generate output plots:
```bash
python "Accident Trend Analysis.py"
```
*Note: Ensure your active directory contains the required CSV dataset.*

### Run the Jupyter Notebook
To run the interactive notebook step-by-step:
```bash
jupyter notebook "Accident Trend Analysis.ipynb"
```
Or open it inside your preferred IDE (e.g., VS Code or PyCharm).
