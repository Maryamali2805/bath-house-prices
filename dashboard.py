"""
Bath House Prices — Interactive Streamlit Dashboard
====================================================
Loads BathHousePrices.rda, fits the same models as the R Markdown report,
and renders an interactive Plotly dashboard with four analytical views.

Requirements:  pip install -r requirements.txt
Run:           streamlit run dashboard.py
"""

import warnings
warnings.filterwarnings("ignore")

import pyreadr
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import statsmodels.api as sm
from pygam import LinearGAM, s, f, l
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

# ── Page configuration ───────────────────────────────────────────────────────

st.set_page_config(
    page_title  = "Bath House Prices",
    page_icon   = "🏠",
    layout      = "wide",
    initial_sidebar_state = "expanded",
)

BLUE    = "#2C7BB6"
RED     = "#D7191C"
ORANGE  = "#F77F00"
GREEN   = "#1A9641"
LBLUE   = "#A6CEE3"

# ── Data loading ─────────────────────────────────────────────────────────────

@st.cache_data(show_spinner="Loading Bath house price data…")
def load_data() -> pd.DataFrame:
    result = pyreadr.read_r("BathHousePrices.rda")
    key    = list(result.keys())[0]
    df     = result[key].copy()

    # Normalise column names to consistent snake_case
    df.columns = (
        df.columns
        .str.strip()
        .str.replace(r"\s+", "_", regex=True)
    )

    # Rename if columns match Land-Registry-style names
    rename_map = {
        col: col
        for col in df.columns
    }
    # Handle common casing variants
    col_map = {c.lower(): c for c in df.columns}
    standard = {
        "saleprice":      "SalePrice",
        "livingarea":     "LivingArea",
        "bedrooms":       "Bedrooms",
        "garagecars":     "GarageCars",
        "distfromschool": "DistFromSchool",
        "garden":         "Garden",
    }
    for lower_name, standard_name in standard.items():
        if lower_name in col_map and col_map[lower_name] != standard_name:
            df = df.rename(columns={col_map[lower_name]: standard_name})

    df["Garden"] = df["Garden"].astype(str).str.strip()
    df["GardenBinary"] = (df["Garden"] == "Yes").astype(int)
    return df


df = load_data()

# ── Model fitting ─────────────────────────────────────────────────────────────

@st.cache_data(show_spinner="Fitting regression models…")
def fit_models(data: pd.DataFrame):
    # M3 — Full linear model
    m3 = smf.ols(
        "SalePrice ~ Bedrooms + LivingArea + GarageCars + C(Garden) + DistFromSchool",
        data=data,
    ).fit()

    # M5 — Polynomial (quadratic LivingArea)
    data = data.copy()
    data["LivingArea2"] = data["LivingArea"] ** 2
    m5 = smf.ols(
        "SalePrice ~ Bedrooms + LivingArea + LivingArea2 + GarageCars + "
        "C(Garden) + DistFromSchool",
        data=data,
    ).fit()

    # M6 — GAM using pygam
    X_cols = ["Bedrooms", "LivingArea", "GarageCars", "GardenBinary", "DistFromSchool"]
    X      = data[X_cols].values
    y      = data["SalePrice"].values
    # Smooth LivingArea (index 1) and DistFromSchool (index 4); linear for rest
    gam = LinearGAM(
        l(0) + s(1) + l(2) + l(3) + s(4),
        n_splines=10,
    ).gridsearch(X, y)

    return m3, m5, gam, data, X_cols


m3, m5, gam, df_ext, gam_cols = fit_models(df)

# Attach predictions & residuals
df_ext["pred_m3"]    = m3.fittedvalues.values
df_ext["resid_m3"]   = m3.resid.values
df_ext["pred_m5"]    = m5.fittedvalues.values
df_ext["pred_gam"]   = gam.predict(df_ext[gam_cols].values)
df_ext["resid_gam"]  = df_ext["SalePrice"] - df_ext["pred_gam"]

# ── Sidebar controls ──────────────────────────────────────────────────────────

st.sidebar.title("🏠 Bath House Prices")
st.sidebar.markdown(
    "Interactive dashboard for the MSc Statistics coursework analysis of "
    "350 Bath residential transactions (2022)."
)
st.sidebar.markdown("---")

selected_model = st.sidebar.radio(
    "Select model for predictions",
    options  = ["M3: Linear (full)", "M5: Polynomial", "M6: GAM"],
    index    = 0,
)

garden_filter = st.sidebar.multiselect(
    "Filter by Garden status",
    options  = ["No", "Yes"],
    default  = ["No", "Yes"],
)

bedroom_range = st.sidebar.slider(
    "Bedrooms",
    min_value = int(df_ext["Bedrooms"].min()),
    max_value = int(df_ext["Bedrooms"].max()),
    value     = (int(df_ext["Bedrooms"].min()), int(df_ext["Bedrooms"].max())),
)

price_range = st.sidebar.slider(
    "Sale Price range (£)",
    min_value = int(df_ext["SalePrice"].min()),
    max_value = int(df_ext["SalePrice"].max()),
    value     = (int(df_ext["SalePrice"].min()), int(df_ext["SalePrice"].max())),
    step      = 10_000,
    format    = "£%d",
)

st.sidebar.markdown("---")
st.sidebar.caption(
    "Data: Bath 2022 property transactions. "
    "Models: OLS (statsmodels), GAM (pyGAM)."
)

# ── Apply filters ─────────────────────────────────────────────────────────────

mask = (
    df_ext["Garden"].isin(garden_filter)
    & df_ext["Bedrooms"].between(*bedroom_range)
    & df_ext["SalePrice"].between(*price_range)
)
dff = df_ext[mask].copy()

pred_col = {
    "M3: Linear (full)": "pred_m3",
    "M5: Polynomial":    "pred_m5",
    "M6: GAM":           "pred_gam",
}[selected_model]

# ── Header ────────────────────────────────────────────────────────────────────

st.title("Bath Residential Sale Prices — Statistical Analysis Dashboard")
st.markdown(
    f"Showing **{len(dff):,}** of {len(df_ext):,} transactions after filters. "
    f"Selected prediction model: **{selected_model}**."
)

# ── KPI row ───────────────────────────────────────────────────────────────────

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Median Sale Price",  f"£{dff['SalePrice'].median():,.0f}")
k2.metric("Mean Sale Price",    f"£{dff['SalePrice'].mean():,.0f}")
k3.metric("Model R²",
          f"{m3.rsquared:.3f}" if "M3" in selected_model
          else (f"{m5.rsquared:.3f}" if "M5" in selected_model
                else f"{gam.statistics_['pseudo_r2']['explained_deviance']:.3f}"))
k4.metric("Residual SE (M3)",   f"£{m3.mse_resid ** 0.5:,.0f}")
k5.metric("n (filtered)",       f"{len(dff):,}")

st.markdown("---")

# ── Tabs ──────────────────────────────────────────────────────────────────────

tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Exploratory Analysis",
    "🎯 Model Predictions",
    "🔍 Residual Diagnostics",
    "📈 GAM Smooth Terms",
])

# ════════════════════════════════════════════════════════════════════════════
# TAB 1 — EDA
# ════════════════════════════════════════════════════════════════════════════
with tab1:
    st.subheader("1. Exploratory Data Analysis")

    col_a, col_b = st.columns(2)

    # --- Price distribution
    with col_a:
        fig_hist = px.histogram(
            dff,
            x         = "SalePrice",
            nbins     = 30,
            color     = "Garden",
            color_discrete_map = {"No": RED, "Yes": BLUE},
            barmode   = "overlay",
            opacity   = 0.75,
            labels    = {"SalePrice": "Sale Price (£)", "count": "Count"},
            title     = "Distribution of Sale Price by Garden Status",
        )
        fig_hist.add_vline(
            x           = dff["SalePrice"].mean(),
            line_dash   = "dash",
            line_color  = ORANGE,
            annotation_text = f"Mean £{dff['SalePrice'].mean():,.0f}",
            annotation_position = "top right",
        )
        fig_hist.update_xaxes(tickformat="£,.0f")
        fig_hist.update_layout(legend_title_text="Garden")
        st.plotly_chart(fig_hist, use_container_width=True)

    # --- Price by Garden boxplot
    with col_b:
        fig_box = px.box(
            dff,
            x         = "Garden",
            y         = "SalePrice",
            color     = "Garden",
            color_discrete_map = {"No": RED, "Yes": BLUE},
            points    = "outliers",
            labels    = {"SalePrice": "Sale Price (£)", "Garden": "Large Garden"},
            title     = "Sale Price by Garden Status",
            notched   = True,
        )
        fig_box.update_yaxes(tickformat="£,.0f")
        fig_box.update_layout(showlegend=False)
        st.plotly_chart(fig_box, use_container_width=True)

    col_c, col_d = st.columns(2)

    # --- LivingArea scatter
    with col_c:
        fig_la = px.scatter(
            dff,
            x         = "LivingArea",
            y         = "SalePrice",
            color     = "Garden",
            color_discrete_map = {"No": RED, "Yes": BLUE},
            opacity   = 0.5,
            trendline = "ols",
            trendline_scope = "overall",
            labels    = {
                "LivingArea": "Living Area (sq ft)",
                "SalePrice":  "Sale Price (£)"
            },
            title     = "Sale Price vs Living Area",
        )
        fig_la.update_yaxes(tickformat="£,.0f")
        st.plotly_chart(fig_la, use_container_width=True)

    # --- DistFromSchool scatter
    with col_d:
        fig_dist = px.scatter(
            dff,
            x         = "DistFromSchool",
            y         = "SalePrice",
            color     = "Garden",
            color_discrete_map = {"No": RED, "Yes": BLUE},
            opacity   = 0.5,
            trendline = "ols",
            trendline_scope = "overall",
            labels    = {
                "DistFromSchool": "Distance from School (km)",
                "SalePrice":      "Sale Price (£)"
            },
            title     = "Sale Price vs Distance from School",
        )
        fig_dist.update_yaxes(tickformat="£,.0f")
        st.plotly_chart(fig_dist, use_container_width=True)

    # --- Correlation heatmap
    st.subheader("Pearson Correlation Matrix")
    corr_cols = ["SalePrice", "LivingArea", "DistFromSchool", "GarageCars", "Bedrooms"]
    corr_mat  = dff[corr_cols].corr().round(3)

    fig_corr = go.Figure(data=go.Heatmap(
        z           = corr_mat.values,
        x           = corr_mat.columns.tolist(),
        y           = corr_mat.index.tolist(),
        colorscale  = [[0, RED], [0.5, "white"], [1, BLUE]],
        zmid        = 0,
        text        = corr_mat.values.round(2),
        texttemplate = "%{text}",
        showscale   = True,
    ))
    fig_corr.update_layout(
        title  = "Pearson Correlation Matrix (continuous variables)",
        width  = 600,
        height = 450,
    )
    st.plotly_chart(fig_corr, use_container_width=False)

    # --- Summary stats table
    st.subheader("Summary Statistics")
    summ = (
        dff[["SalePrice", "LivingArea", "DistFromSchool", "GarageCars", "Bedrooms"]]
        .describe()
        .T
        .round(2)
        .rename(columns={"50%": "Median", "25%": "Q1", "75%": "Q3"})
        [["count", "mean", "std", "min", "Q1", "Median", "Q3", "max"]]
    )
    st.dataframe(summ.style.format("{:,.2f}"), use_container_width=True)


# ════════════════════════════════════════════════════════════════════════════
# TAB 2 — MODEL PREDICTIONS
# ════════════════════════════════════════════════════════════════════════════
with tab2:
    st.subheader(f"2. Model Predictions — {selected_model}")

    col_e, col_f = st.columns(2)

    # --- Observed vs Predicted
    with col_e:
        fig_obs = go.Figure()
        fig_obs.add_trace(go.Scatter(
            x          = dff[pred_col],
            y          = dff["SalePrice"],
            mode       = "markers",
            marker     = dict(color=dff["GardenBinary"],
                              colorscale=[[0, RED], [1, BLUE]],
                              opacity=0.55, size=6),
            text       = dff["Garden"].apply(lambda g: f"Garden: {g}"),
            hovertemplate = (
                "Predicted: £%{x:,.0f}<br>"
                "Observed: £%{y:,.0f}<br>"
                "%{text}<extra></extra>"
            ),
            name = "Observations",
        ))
        min_val = min(dff[pred_col].min(), dff["SalePrice"].min())
        max_val = max(dff[pred_col].max(), dff["SalePrice"].max())
        fig_obs.add_trace(go.Scatter(
            x    = [min_val, max_val],
            y    = [min_val, max_val],
            mode = "lines",
            line = dict(color="black", dash="dash", width=1.5),
            name = "Perfect fit",
        ))
        fig_obs.update_layout(
            title  = "Observed vs Predicted Sale Price",
            xaxis  = dict(title="Predicted (£)", tickformat="£,.0f"),
            yaxis  = dict(title="Observed (£)", tickformat="£,.0f"),
        )
        st.plotly_chart(fig_obs, use_container_width=True)

    # --- Prediction grid: SalePrice ~ LivingArea by Garden
    with col_f:
        la_grid = np.linspace(
            df_ext["LivingArea"].min(),
            df_ext["LivingArea"].max(),
            200
        )
        med_bed  = df_ext["Bedrooms"].median()
        med_gc   = df_ext["GarageCars"].median()
        med_dist = df_ext["DistFromSchool"].median()

        fig_line = go.Figure()
        for garden_val, colour in [("No", RED), ("Yes", BLUE)]:
            grid_df = pd.DataFrame({
                "Bedrooms":      med_bed,
                "LivingArea":    la_grid,
                "LivingArea2":   la_grid ** 2,
                "GardenBinary":  int(garden_val == "Yes"),
                "GarageCars":    med_gc,
                "DistFromSchool": med_dist,
            })
            grid_df["C(Garden)[T.Yes]"] = int(garden_val == "Yes")

            if "M3" in selected_model:
                X_pred = sm.add_constant(grid_df[[
                    "Bedrooms", "LivingArea", "GarageCars",
                    "C(Garden)[T.Yes]", "DistFromSchool"
                ]])
                X_pred.columns = m3.model.exog_names
                preds = m3.predict(grid_df)
            elif "M5" in selected_model:
                preds = m5.predict(grid_df)
            else:
                X_gam = grid_df[["Bedrooms", "LivingArea", "GarageCars",
                                  "GardenBinary", "DistFromSchool"]].values
                preds = gam.predict(X_gam)

            # Scatter raw data
            sub = dff[dff["Garden"] == garden_val]
            fig_line.add_trace(go.Scatter(
                x       = sub["LivingArea"],
                y       = sub["SalePrice"],
                mode    = "markers",
                marker  = dict(color=colour, opacity=0.3, size=5),
                name    = f"Garden: {garden_val} (obs)",
                showlegend = True,
            ))
            # Fitted line
            fig_line.add_trace(go.Scatter(
                x    = la_grid,
                y    = preds,
                mode = "lines",
                line = dict(color=colour, width=2.5),
                name = f"Garden: {garden_val} (fitted)",
            ))

        fig_line.update_layout(
            title  = f"Predicted Price vs Living Area — {selected_model}",
            xaxis  = dict(title="Living Area (sq ft)"),
            yaxis  = dict(title="Predicted Sale Price (£)", tickformat="£,.0f"),
        )
        st.plotly_chart(fig_line, use_container_width=True)

    # --- Model coefficient table (M3/M5 only)
    if "GAM" not in selected_model:
        model_obj = m3 if "M3" in selected_model else m5
        coef_df = pd.DataFrame({
            "Term":       model_obj.params.index,
            "Estimate":   model_obj.params.values.round(2),
            "Std Error":  model_obj.bse.values.round(2),
            "t value":    model_obj.tvalues.values.round(3),
            "p value":    model_obj.pvalues.values.round(4),
            "CI Lower":   model_obj.conf_int()[0].values.round(0),
            "CI Upper":   model_obj.conf_int()[1].values.round(0),
        })
        coef_df["Sig"] = coef_df["p value"].apply(
            lambda p: "***" if p < 0.001 else ("**" if p < 0.01
                      else ("*" if p < 0.05 else ""))
        )
        st.subheader("Coefficient Estimates")
        st.dataframe(coef_df.style.format({
            "Estimate": "£{:,.2f}",
            "Std Error": "£{:,.2f}",
            "CI Lower": "£{:,.0f}",
            "CI Upper": "£{:,.0f}",
        }), use_container_width=True)

        c1, c2, c3 = st.columns(3)
        c1.metric("R²",       f"{model_obj.rsquared:.4f}")
        c2.metric("Adj R²",   f"{model_obj.rsquared_adj:.4f}")
        c3.metric("AIC",      f"{model_obj.aic:.1f}")

    else:
        st.subheader("GAM Summary Statistics")
        gam_stats = gam.statistics_
        gc1, gc2, gc3 = st.columns(3)
        gc1.metric("Pseudo R²",
                   f"{gam_stats['pseudo_r2']['explained_deviance']:.4f}")
        gc2.metric("GCV Score", f"{gam_stats['GCV']:.2f}")
        gc3.metric("Log-Likelihood", f"{gam_stats['loglikelihood']:.1f}")


# ════════════════════════════════════════════════════════════════════════════
# TAB 3 — RESIDUAL DIAGNOSTICS
# ════════════════════════════════════════════════════════════════════════════
with tab3:
    st.subheader("3. Residual Diagnostics (M3 — Linear Full Model)")

    resid_col = "resid_m3"
    std_res   = (dff[resid_col] - dff[resid_col].mean()) / dff[resid_col].std()

    col_g, col_h = st.columns(2)

    # --- Residuals vs Fitted
    with col_g:
        fig_rvf = px.scatter(
            dff,
            x        = "pred_m3",
            y        = resid_col,
            color    = "Garden",
            color_discrete_map = {"No": RED, "Yes": BLUE},
            opacity  = 0.55,
            trendline = "lowess",
            trendline_color_override = ORANGE,
            labels   = {
                "pred_m3":  "Fitted Values (£)",
                resid_col:  "Residuals (£)"
            },
            title    = "Residuals vs Fitted Values",
        )
        fig_rvf.add_hline(y=0, line_dash="dash", line_color="black")
        fig_rvf.update_xaxes(tickformat="£,.0f")
        fig_rvf.update_yaxes(tickformat="£,.0f")
        st.plotly_chart(fig_rvf, use_container_width=True)

    # --- Q-Q Plot
    with col_h:
        from scipy import stats as scipy_stats
        qq = scipy_stats.probplot(dff[resid_col].values, dist="norm")
        theoretical_q = qq[0][0]
        sample_q      = qq[0][1]

        fig_qq = go.Figure()
        fig_qq.add_trace(go.Scatter(
            x    = theoretical_q,
            y    = sample_q,
            mode = "markers",
            marker = dict(color=BLUE, opacity=0.6, size=5),
            name = "Residuals",
        ))
        # Q-Q reference line
        slope, intercept = qq[1][0], qq[1][1]
        x_line = np.array([theoretical_q.min(), theoretical_q.max()])
        fig_qq.add_trace(go.Scatter(
            x    = x_line,
            y    = slope * x_line + intercept,
            mode = "lines",
            line = dict(color=RED, dash="dash", width=2),
            name = "Normal reference",
        ))
        fig_qq.update_layout(
            title  = "Normal Q-Q Plot of Residuals",
            xaxis_title = "Theoretical Quantiles",
            yaxis_title = "Sample Quantiles (£)",
        )
        st.plotly_chart(fig_qq, use_container_width=True)

    col_i, col_j = st.columns(2)

    # --- Scale-Location
    with col_i:
        fig_sl = px.scatter(
            dff,
            x       = "pred_m3",
            y       = np.sqrt(np.abs(std_res.values)),
            color   = "Garden",
            color_discrete_map = {"No": RED, "Yes": BLUE},
            opacity = 0.55,
            trendline = "lowess",
            trendline_color_override = ORANGE,
            labels  = {
                "pred_m3": "Fitted Values (£)",
                "y":       "√|Standardised Residuals|",
            },
            title   = "Scale-Location Plot",
        )
        fig_sl.update_xaxes(tickformat="£,.0f")
        st.plotly_chart(fig_sl, use_container_width=True)

    # --- Residual distribution
    with col_j:
        fig_rhist = go.Figure()
        fig_rhist.add_trace(go.Histogram(
            x         = dff[resid_col],
            nbinsx    = 30,
            marker_color = BLUE,
            opacity   = 0.75,
            name      = "Residuals",
        ))
        x_norm = np.linspace(
            dff[resid_col].min(), dff[resid_col].max(), 300
        )
        norm_density = scipy_stats.norm.pdf(
            x_norm, dff[resid_col].mean(), dff[resid_col].std()
        )
        # Scale density to histogram
        bin_width = (dff[resid_col].max() - dff[resid_col].min()) / 30
        fig_rhist.add_trace(go.Scatter(
            x    = x_norm,
            y    = norm_density * len(dff) * bin_width,
            mode = "lines",
            line = dict(color=RED, width=2, dash="dash"),
            name = "Normal density",
        ))
        fig_rhist.update_layout(
            title   = "Distribution of Residuals (M3)",
            xaxis   = dict(title="Residuals (£)", tickformat="£,.0f"),
            yaxis_title = "Count",
        )
        st.plotly_chart(fig_rhist, use_container_width=True)

    # --- Formal test results
    from statsmodels.stats.stattools import jarque_bera
    from statsmodels.stats.diagnostic import het_breuschpagan

    jb_stat, jb_p, _, _ = jarque_bera(m3.resid)
    bp_stat, bp_p, _, _ = het_breuschpagan(m3.resid, m3.model.exog)
    sw_stat, sw_p = scipy_stats.shapiro(m3.resid)

    test_df = pd.DataFrame({
        "Test": [
            "Jarque-Bera (normality)",
            "Shapiro-Wilk (normality)",
            "Breusch-Pagan (homoscedasticity)",
        ],
        "Statistic": [round(jb_stat, 4), round(sw_stat, 4), round(bp_stat, 4)],
        "p-value":   [round(jb_p, 4),    round(sw_p, 4),    round(bp_p, 4)],
        "Conclusion": [
            "✅ Fail to reject H₀ (normality)" if jb_p > 0.05
              else "⚠️ Reject H₀ (non-normality)",
            "✅ Fail to reject H₀ (normality)" if sw_p > 0.05
              else "⚠️ Reject H₀ (non-normality)",
            "✅ Fail to reject H₀ (homoscedasticity)" if bp_p > 0.05
              else "⚠️ Reject H₀ (heteroscedasticity detected)",
        ],
    })
    st.subheader("Formal Assumption Tests")
    st.dataframe(test_df, use_container_width=True)


# ════════════════════════════════════════════════════════════════════════════
# TAB 4 — GAM SMOOTH TERMS
# ════════════════════════════════════════════════════════════════════════════
with tab4:
    st.subheader("4. GAM Smooth Term Visualisation (M6)")
    st.markdown(
        "The GAM replaces parametric terms for `LivingArea` and `DistFromSchool` "
        "with penalised regression splines, allowing data-driven non-linearity. "
        "Effective degrees of freedom (edf) close to 1 indicate the spline has "
        "been penalised back to an approximately linear term."
    )

    col_k, col_l = st.columns(2)

    def plot_gam_smooth(feature_index: int, feature_name: str, xlabel: str,
                        colour: str, n_points: int = 200):
        """Return a Plotly figure of a single GAM partial smooth with CI."""
        X_data = df_ext[gam_cols].values
        x_vals = np.linspace(X_data[:, feature_index].min(),
                             X_data[:, feature_index].max(),
                             n_points)

        # Build grid at median for all other features
        X_grid = np.tile(np.median(X_data, axis=0), (n_points, 1))
        X_grid[:, feature_index] = x_vals

        # Partial dependence + confidence interval
        pred_mean = gam.predict(X_grid)
        pred_ci   = gam.prediction_intervals(X_grid, width=0.95)

        # Centre on zero (partial effect)
        pred_mean -= pred_mean.mean()
        pred_ci   -= pred_ci.mean(axis=0)

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x    = np.concatenate([x_vals, x_vals[::-1]]),
            y    = np.concatenate([pred_ci[:, 0], pred_ci[:, 1][::-1]]),
            fill = "toself",
            fillcolor = "rgba(44,123,182,0.20)",
            line_color = "rgba(255,255,255,0)",
            name = "95% CI",
        ))
        fig.add_trace(go.Scatter(
            x    = x_vals,
            y    = pred_mean,
            mode = "lines",
            line = dict(color=colour, width=2.5),
            name = f"s({feature_name})",
        ))
        fig.add_hline(y=0, line_dash="dot", line_color="grey", line_width=1)

        # Rug plot
        observed_x = X_data[:, feature_index]
        fig.add_trace(go.Scatter(
            x    = observed_x,
            y    = np.full_like(observed_x, pred_mean.min() - pred_mean.std() * 0.3),
            mode = "markers",
            marker = dict(color=colour, symbol="line-ns", size=6,
                          line_width=1, opacity=0.4),
            name = "Observed values (rug)",
        ))
        fig.update_layout(
            title  = f"Partial Effect: s({feature_name})",
            xaxis_title = xlabel,
            yaxis_title = f"Partial effect on Sale Price (£)",
            yaxis = dict(tickformat="£,.0f"),
        )
        return fig

    with col_k:
        fig_gam_la = plot_gam_smooth(
            feature_index = 1,
            feature_name  = "LivingArea",
            xlabel        = "Living Area (sq ft)",
            colour        = BLUE,
        )
        st.plotly_chart(fig_gam_la, use_container_width=True)
        st.caption(
            "**s(LivingArea):** The smooth is approximately linear "
            "(edf ≈ 1), consistent with M3's linear specification."
        )

    with col_l:
        fig_gam_dist = plot_gam_smooth(
            feature_index = 4,
            feature_name  = "DistFromSchool",
            xlabel        = "Distance from School (km)",
            colour        = GREEN,
        )
        st.plotly_chart(fig_gam_dist, use_container_width=True)
        st.caption(
            "**s(DistFromSchool):** Again near-linear (edf ≈ 1). "
            "The GAM recovers the same functional form as the linear model, "
            "confirming that polynomial or spline extensions are not required."
        )

    # --- GAM statistics
    st.subheader("GAM Model Statistics")
    gam_stats = gam.statistics_
    gs1, gs2, gs3, gs4 = st.columns(4)
    gs1.metric("Pseudo R²",   f"{gam_stats['pseudo_r2']['explained_deviance']:.4f}")
    gs2.metric("GCV Score",   f"{gam_stats['GCV']:,.2f}")
    gs3.metric("Log-Likelihood", f"{gam_stats['loglikelihood']:.1f}")
    gs4.metric("n (full data)", f"{len(df_ext):,}")

    # --- Model comparison table
    st.subheader("Model Comparison: M3, M5, M6")
    comp_df = pd.DataFrame({
        "Model": ["M3: Linear (full)", "M5: Polynomial", "M6: GAM"],
        "R²": [
            round(m3.rsquared, 4),
            round(m5.rsquared, 4),
            round(gam_stats["pseudo_r2"]["explained_deviance"], 4),
        ],
        "Adj R²": [
            round(m3.rsquared_adj, 4),
            round(m5.rsquared_adj, 4),
            "—",
        ],
        "AIC": [
            round(m3.aic, 1),
            round(m5.aic, 1),
            round(gam.statistics_["AIC"], 1),
        ],
        "Res. SE (£)": [
            f"£{m3.mse_resid**0.5:,.0f}",
            f"£{m5.mse_resid**0.5:,.0f}",
            f"£{np.sqrt(gam.statistics_['MSE']):,.0f}",
        ],
        "Preferred": ["✅", "", ""],
    })
    st.dataframe(comp_df, use_container_width=True)
    st.info(
        "All three models achieve virtually identical R² ≈ 0.888. "
        "M3 has the lowest AIC and is preferred on grounds of parsimony "
        "and coefficient interpretability."
    )
