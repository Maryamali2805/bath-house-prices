# Bath House Prices — Statistical Modelling Project

Statistical analysis of 350 residential property transactions in Bath (2022),
modelling the drivers of sale price using linear regression, polynomial
regression, and Generalised Additive Models (GAMs).

## Overview

| | |
|---|---|
| **Dataset** | Bath house price transactions, 2022 (n = 350) |
| **Response** | Sale Price (£222,500 – £1,000,000) |
| **Predictors** | Living area, bedrooms, garage capacity, garden status, distance from school |
| **Best model** | Multiple linear regression (M3): R² = 0.888, RSE = £43,428 |

## What's Inside

| File | Description |
|---|---|
| `BathHousePrices_Analysis.Rmd` | Full R Markdown statistical report (knits to HTML) |
| `dashboard.py` | Interactive Streamlit dashboard with Plotly charts |
| `requirements.txt` | Python dependencies for the dashboard |

## Analysis Structure

### R Markdown Report
1. **Exploratory Data Analysis** — distributions, scatter plots, correlation matrix
2. **Simple Linear Regression** — marginal R² and coefficients for each predictor
3. **Multiple Linear Regression** — four nested models compared via AIC, BIC, and adjusted R²
4. **Non-Linear Extensions** — polynomial regression and GAM with smooth term visualisation
5. **Model Diagnostics** — residuals vs fitted, Q-Q plot, Cook's distance, Shapiro-Wilk, Breusch-Pagan, VIF

### Interactive Dashboard (4 tabs)
- **EDA** — price distributions, scatter plots, correlation heatmap
- **Model Predictions** — observed vs predicted, prediction grid by garden status
- **Residual Diagnostics** — Q-Q plot, scale-location, formal assumption tests
- **GAM Smooth Terms** — partial effect plots with 95% CI for non-linear terms

## Key Findings

1. **Garden** is the dominant price driver — a large garden adds ~**£209,000** (95% CI: £190k–£229k)
2. **Living area** contributes **£125 per sq ft** — a 500 sq ft extension is worth ~£62,500
3. **Garage capacity** adds ~**£32,000 per parking space**
4. **Distance from school** has a positive effect (+£10,000/km), reflecting Bath's urban geography
5. **Bedrooms** has a negative adjusted effect (−£22,000/bedroom at fixed floor area) — more bedrooms means smaller rooms

The GAM and polynomial models recover the same near-linear functional form as the OLS model,
confirming that a standard multiple linear regression is the appropriate specification.

## How to Run

### R Markdown Report
Open `BathHousePrices_Analysis.Rmd` in RStudio with `BathHousePrices.rda` in the
working directory, then click **Knit**.

Required R packages:
```r
install.packages(c("tidyverse", "mgcv", "gratia", "corrplot", "car",
                   "lmtest", "patchwork", "kableExtra", "broom", "modelr"))
```

### Streamlit Dashboard
```bash
pip install -r requirements.txt
# Place BathHousePrices.rda in the same folder
streamlit run dashboard.py
```

## Tech Stack

**R:** tidyverse · ggplot2 · mgcv · gratia · corrplot · car · lmtest · broom · patchwork

**Python:** Streamlit · Plotly · statsmodels · pyGAM · pyreadr · pandas · scipy
