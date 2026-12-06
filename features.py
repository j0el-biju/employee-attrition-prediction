"""Feature definitions shared by the training notebook and the Streamlit app."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

TARGET = "Attrition"

# JobLevel and StockOptionLevel are one-hot encoded: their effect on attrition
# is not monotonic (e.g. stock level 0 is high-risk, levels 1-2 are low-risk).
CATEGORICAL = ["OverTime", "MaritalStatus", "BusinessTravel", "JobRole",
               "JobLevel", "StockOptionLevel"]

NUMERIC = [
    "Age", "MonthlyIncome", "DistanceFromHome", "NumCompaniesWorked",
    "PercentSalaryHike", "PerformanceRating", "TotalWorkingYears",
    "TrainingTimesLastYear", "YearsAtCompany", "YearsInCurrentRole",
    "YearsSinceLastPromotion", "YearsWithCurrManager",
    "EnvironmentSatisfaction", "JobInvolvement", "JobSatisfaction",
    "RelationshipSatisfaction", "WorkLifeBalance",
]

# Raw columns the model takes as input -- exactly what the app collects.
INPUTS = CATEGORICAL + NUMERIC

# Relationships that hold for every employee in the dataset. Inputs that break
# them describe an employee the model has never seen.
RULES = [
    ("YearsAtCompany <= TotalWorkingYears", "Years at company cannot exceed total working years."),
    ("YearsInCurrentRole <= YearsAtCompany", "Years in current role cannot exceed years at company."),
    ("YearsWithCurrManager <= YearsAtCompany", "Years with current manager cannot exceed years at company."),
    ("YearsSinceLastPromotion <= YearsAtCompany", "Years since last promotion cannot exceed years at company."),
    ("Age - TotalWorkingYears >= 18", "Total working years implies starting work before age 18."),
]


def rule_violations(row: pd.DataFrame) -> list[str]:
    """Messages for every consistency rule the (single-row) input breaks."""
    return [msg for expr, msg in RULES if not row.eval(expr).all()]


def build_pipeline(estimator) -> Pipeline:
    """Feature engineering -> encode/scale -> estimator, fitted as one unit so CV and the app agree."""
    preprocess = ColumnTransformer(
        [("cat", OneHotEncoder(drop="if_binary", handle_unknown="ignore", sparse_output=False), CATEGORICAL)],
        remainder=StandardScaler(),
        verbose_feature_names_out=False,
    )
    return Pipeline([
        ("features", FunctionTransformer(add_features)),
        ("preprocess", preprocess),
        ("model", estimator),
    ])


def source_input(column: str) -> str:
    """Map a model column (e.g. 'JobRole_Manager', 'LogMonthlyIncome') to the input it came from."""
    for col in CATEGORICAL:
        if column.startswith(col + "_"):
            return col
    return {"LogMonthlyIncome": "MonthlyIncome"}.get(column, column)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Select model inputs and derive ratio features. Row-wise only, so it cannot leak."""
    out = df[INPUTS].copy()
    out["IncomePerYearWorked"] = out["MonthlyIncome"] / (out["TotalWorkingYears"] + 1)
    out["YearsAtCompanyRatio"] = out["YearsAtCompany"] / out["Age"]
    # Income is right-skewed; the log is what a linear model should see.
    out["LogMonthlyIncome"] = np.log(out.pop("MonthlyIncome"))
    return out


def explain_rows(pipeline: Pipeline, explainer, X: pd.DataFrame) -> pd.DataFrame:
    """Exact SHAP values (log-odds of attrition) per original input, one row per employee.

    One-hot columns are summed back to the input they came from, so 'JobRole' is one bar,
    not nine. Contributions are additive: explainer.expected_value + row sum == decision_function.
    """
    names = pipeline["preprocess"].get_feature_names_out()
    values = explainer.shap_values(pipeline[:-1].transform(X))
    grouped = pd.DataFrame(values, columns=names).T.groupby([source_input(n) for n in names]).sum().T
    grouped.index = X.index
    return grouped


def explain_one(pipeline: Pipeline, explainer, employee: pd.DataFrame, top: int = 10) -> pd.DataFrame:
    """Largest SHAP contributions for a single employee, labelled with the values behind them."""
    contrib = explain_rows(pipeline, explainer, employee).iloc[0]
    shown = pd.concat([pipeline["features"].transform(employee).iloc[0], employee.iloc[0]])
    shown = shown[~shown.index.duplicated(keep="last")]  # raw inputs win over derived ones
    contrib = contrib.reindex(contrib.abs().sort_values(ascending=False).index)[:top]

    def label(name):
        v = shown[name]
        return f"{name} = {v:,.2f}".rstrip("0").rstrip(".") if isinstance(v, float) else f"{name} = {v}"

    return pd.DataFrame({"label": [label(k) for k in contrib.index], "impact": contrib.values})


# The questions asked about an employee, shared by the notebook form and the app.
# kind: "int" (slider), "number" (free numeric box), "choice" (dropdown).
QUESTIONS = [
    dict(col="Age", label="Age", kind="int", min=18, max=60, default=35, group="Profile"),
    dict(col="MaritalStatus", label="Marital status", kind="choice", options=["Single", "Married", "Divorced"], default="Single", group="Profile"),
    dict(col="DistanceFromHome", label="Distance from home (km)", kind="int", min=1, max=29, default=8, group="Profile"),
    dict(col="NumCompaniesWorked", label="Companies worked at before", kind="int", min=0, max=9, default=2, group="Profile"),
    dict(col="TotalWorkingYears", label="Total working years", kind="int", min=0, max=40, default=10, group="Profile"),
    dict(col="BusinessTravel", label="Business travel", kind="choice", options=["Non-Travel", "Travel_Rarely", "Travel_Frequently"], default="Travel_Rarely", group="Profile"),
    dict(col="JobRole", label="Job role", kind="choice", default="Sales Executive", group="Role",
         options=["Healthcare Representative", "Human Resources", "Laboratory Technician", "Manager",
                  "Manufacturing Director", "Research Director", "Research Scientist",
                  "Sales Executive", "Sales Representative"]),
    dict(col="JobLevel", label="Job level (1-5)", kind="int", min=1, max=5, default=2, group="Role"),
    dict(col="OverTime", label="Works overtime", kind="choice", options=["No", "Yes"], default="No", group="Role"),
    dict(col="YearsAtCompany", label="Years at company", kind="int", min=0, max=40, default=5, group="Role"),
    dict(col="YearsInCurrentRole", label="Years in current role", kind="int", min=0, max=18, default=3, group="Role"),
    dict(col="YearsSinceLastPromotion", label="Years since last promotion", kind="int", min=0, max=15, default=1, group="Role"),
    dict(col="YearsWithCurrManager", label="Years with current manager", kind="int", min=0, max=17, default=3, group="Role"),
    dict(col="MonthlyIncome", label="Monthly income ($)", kind="number", min=1000, max=20000, step=250, default=6000, group="Pay and satisfaction"),
    dict(col="PercentSalaryHike", label="Last salary hike (%)", kind="int", min=11, max=25, default=14, group="Pay and satisfaction"),
    dict(col="StockOptionLevel", label="Stock option level (0-3)", kind="int", min=0, max=3, default=1, group="Pay and satisfaction"),
    dict(col="PerformanceRating", label="Performance rating", kind="choice", options=[3, 4], default=3, group="Pay and satisfaction"),
    dict(col="TrainingTimesLastYear", label="Training sessions last year", kind="int", min=0, max=6, default=2, group="Pay and satisfaction"),
    dict(col="JobInvolvement", label="Job involvement (1-4)", kind="int", min=1, max=4, default=3, group="Pay and satisfaction"),
    dict(col="EnvironmentSatisfaction", label="Environment satisfaction (1-4)", kind="int", min=1, max=4, default=3, group="Pay and satisfaction"),
    dict(col="JobSatisfaction", label="Job satisfaction (1-4)", kind="int", min=1, max=4, default=3, group="Pay and satisfaction"),
    dict(col="RelationshipSatisfaction", label="Relationship satisfaction (1-4)", kind="int", min=1, max=4, default=3, group="Pay and satisfaction"),
    dict(col="WorkLifeBalance", label="Work-life balance (1-4)", kind="int", min=1, max=4, default=3, group="Pay and satisfaction"),
]
assert sorted(q["col"] for q in QUESTIONS) == sorted(INPUTS)
