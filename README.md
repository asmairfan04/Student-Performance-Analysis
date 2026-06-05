# Student Performance Factors Analysis

A comprehensive empirical analysis identifying which factors significantly affect student exam performance, using statistical testing, regression, and machine learning.

## Notebook

| File | Description |
|---|---|
| `EAProject.ipynb` | Full analysis pipeline from EDA to modelling |

---

## Dataset

| Property | Value |
|---|---|
| File | `StudentPerformanceFactors.csv` |
| Rows | 6,607 (6,378 after cleaning) |
| Columns | 20 |
| Target | `Exam_Score` (continuous — regression) |
| Duplicates | None |

### Features

| Type | Variables |
|---|---|
| Numerical | Hours_Studied, Attendance, Sleep_Hours, Previous_Scores, Tutoring_Sessions, Physical_Activity |
| Ordinal (encoded) | Parental_Involvement, Access_to_Resources, Motivation_Level, Family_Income, Teacher_Quality, Peer_Influence, Parental_Education_Level, Distance_from_Home |
| Binary (encoded) | Extracurricular_Activities, Internet_Access, School_Type, Gender, Learning_Disabilities |

---

## Pipeline

| Step | Detail |
|---|---|
| **Data Cleaning** | Drop nulls, check duplicates |
| **EDA** | Histograms, boxplots, countplots, pairplot, KDE, scatter plots |
| **Encoding** | Ordinal and binary mappings for categorical features |
| **Skewness & Kurtosis** | All features near-symmetric |
| **Normality Tests** | Shapiro-Wilk, Kolmogorov-Smirnov, QQ plots — all non-normal (p=0.000) |
| **Levene's Test** | Equal variance check across groups — passed for all categories |
| **Welch ANOVA** | Applied to `Access_to_Resources` (borderline Levene) — significant |
| **Tukey's HSD** | Post-hoc pairwise comparison for all significant ANOVA variables |
| **Independent T-Test** | Binary variable comparisons vs Exam_Score |
| **Paired T-Test** | Previous_Scores vs Exam_Score (t=43.79, p=0.0) |
| **One-Way ANOVA** | All categorical variables — Gender and School_Type non-significant |
| **Two-Way ANOVA** | Interaction effects across factor pairs |
| **Chi-Square Test** | Association between all categorical variable pairs |
| **Permutation Test** | Non-parametric validation of interaction effects |
| **ANCOVA** | Gender + Hours_Studied as predictors of Exam_Score |
| **MANOVA** | Exam_Score + Attendance ~ School_Type |
| **PCA + KMeans** | 2-component dimensionality reduction and clustering |
| **Linear Regression** | R² = 0.733 |
| **Random Forest + SHAP** | R² = 0.636, MSE = 5.66 — feature importance and SHAP summary plot |

---

## Results

### Model Performance

| Model | R² | MSE |
|---|---|---|
| **Linear Regression** | **0.733** | — |
| Random Forest | 0.636 | 5.659 |

Linear Regression outperforms Random Forest, indicating that the feature-score relationships are largely linear rather than complex or non-linear.

### Top Correlations with Exam Score

| Feature | Correlation |
|---|---|
| Attendance | 0.580 |
| Hours_Studied | 0.445 |
| Previous_Scores | 0.174 |
| Access_to_Resources | ~0.14 |

### Top Linear Regression Coefficients

| Feature | Coefficient |
|---|---|
| Access_to_Resources | 1.022 |
| Parental_Involvement | 1.007 |
| Internet_Access | 0.900 |

---

## Key Findings

- **Attendance and study hours are the strongest predictors** of exam score.
- **Gender and School_Type have no significant effect** on scores — excluded from post-hoc analysis.
- **All features are non-normally distributed**, justifying robust statistical tests (Welch ANOVA, permutation tests).
- **Relationships are predominantly linear** — Linear Regression (R²=0.733) outperforms Random Forest (R²=0.636).
- **Socioeconomic factors** (family income, parental involvement, internet access) all significantly affect scores via ANOVA and post-hoc tests.
- **SHAP analysis** confirms attendance, study hours, and resource access as the top drivers of predictions.

---

## Requirements

```bash
pip install pandas numpy matplotlib seaborn scikit-learn scipy statsmodels pingouin shap
```

## Usage

1. Place `StudentPerformanceFactors.csv` in the working directory
2. Open `EAProject.ipynb` in Jupyter Notebook or Google Colab
3. Run cells sequentially
