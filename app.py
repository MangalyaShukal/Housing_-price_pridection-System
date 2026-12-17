"""
app.py
------
Main Streamlit web application for the House Price Prediction System.

Pages:
1. Home              - Project introduction, workflow, and quick overview.
2. Dataset Analysis  - Dataset preview, cleaning report, and summary statistics.
3. Visualizations    - Exploratory charts (Seaborn, Matplotlib, and Plotly).
4. House Price Prediction - Interactive form using the exact trained pipeline.
5. Model Performance - Real test-set comparison of Linear Regression vs Random Forest.
"""

from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns
import streamlit as st

# ---------------------------------------------------------------------------
# Page Configuration & Custom Blue/White Theme Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="House Price Prediction System",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    /* Main canvas and typography */
    .stApp {
        background-color: #F7FAFF;
        color: #0F2942;
    }
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0D47A1 0%, #1565C0 60%, #1976D2 100%);
        color: #FFFFFF;
    }
    section[data-testid="stSidebar"] * {
        color: #FFFFFF !important;
    }
    section[data-testid="stSidebar"] code {
        background-color: rgba(255, 255, 255, 0.18) !important;
        color: #FFFFFF !important;
        padding: 0.15rem 0.45rem;
        border-radius: 6px;
        border: 1px solid rgba(255, 255, 255, 0.25);
    }
    section[data-testid="stSidebar"] .stRadio > label {
        font-weight: 600;
        font-size: 0.95rem;
    }

    /* Hero banner */
    .hero-card {
        background: linear-gradient(135deg, #0D47A1 0%, #1976D2 100%);
        color: #FFFFFF;
        padding: 1.8rem 2rem;
        border-radius: 14px;
        box-shadow: 0 6px 20px rgba(13, 71, 161, 0.16);
        margin-bottom: 1.5rem;
    }
    .hero-card h1 {
        color: #FFFFFF;
        margin: 0 0 0.4rem 0;
        font-size: 2rem;
    }
    .hero-card p {
        color: #E3F2FD;
        margin: 0;
        font-size: 1.02rem;
        line-height: 1.5;
    }

    /* White dashboard cards */
    .info-card {
        background-color: #FFFFFF;
        border: 1px solid #D6E4F7;
        border-left: 5px solid #1565C0;
        border-radius: 12px;
        padding: 1.2rem 1.4rem;
        box-shadow: 0 2px 10px rgba(21, 101, 192, 0.06);
        margin-bottom: 1rem;
    }
    .info-card h3, .info-card h4 {
        color: #0D47A1;
        margin-top: 0;
    }

    /* KPI metric boxes */
    .kpi-box {
        background-color: #FFFFFF;
        border: 1px solid #D6E4F7;
        border-radius: 12px;
        padding: 1rem 1.2rem;
        text-align: center;
        box-shadow: 0 2px 8px rgba(21, 101, 192, 0.06);
    }
    .kpi-label {
        font-size: 0.85rem;
        font-weight: 600;
        color: #4A6B8A;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    .kpi-value {
        font-size: 1.7rem;
        font-weight: 700;
        color: #0D47A1;
        margin-top: 0.25rem;
    }

    /* Prediction result card */
    .prediction-card {
        background: linear-gradient(135deg, #FFFFFF 0%, #EBF3FE 100%);
        border: 2px solid #1565C0;
        border-radius: 16px;
        padding: 1.8rem;
        text-align: center;
        box-shadow: 0 8px 24px rgba(21, 101, 192, 0.14);
        margin-top: 1rem;
    }
    .prediction-title {
        font-size: 0.95rem;
        font-weight: 700;
        color: #1565C0;
        text-transform: uppercase;
        letter-spacing: 0.06em;
    }
    .prediction-amount {
        font-size: 2.6rem;
        font-weight: 800;
        color: #0D47A1;
        margin: 0.4rem 0;
    }
    .prediction-unit {
        font-size: 0.92rem;
        color: #355778;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# File Paths & Cached Loaders
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "Housing.csv"
MODEL_PATH = BASE_DIR / "model.pkl"


@st.cache_data
def load_dataset() -> pd.DataFrame:
    """Load Housing.csv from disk."""
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def load_model_bundle() -> dict:
    """Load the trained scikit-learn pipeline and metadata saved by train_model.py."""
    return joblib.load(MODEL_PATH)


# Load data and trained model bundle
if not DATA_PATH.exists():
    st.error(f"Dataset file not found at `{DATA_PATH}`.")
    st.stop()

if not MODEL_PATH.exists():
    st.error(
        f"Trained model file not found at `{MODEL_PATH}`. "
        "Please run `python train_model.py` first."
    )
    st.stop()

df = load_dataset()
bundle = load_model_bundle()
best_model = bundle["model"]
best_model_name = bundle["best_model_name"]
metrics = bundle["metrics"]

# ---------------------------------------------------------------------------
# Sidebar Navigation
# ---------------------------------------------------------------------------
st.sidebar.markdown("## 🏠 House Price ML")
st.sidebar.caption("B.Tech IT Academic Project")
st.sidebar.markdown("---")

PAGES = [
    "Home",
    "Dataset Analysis",
    "Visualizations",
    "House Price Prediction",
    "Model Performance",
]
selected_page = st.sidebar.radio("Navigation", PAGES, index=0)

st.sidebar.markdown("---")
st.sidebar.markdown(
    f"""
    **Active Model:** `{best_model_name}`  
    **Dataset Rows:** `{len(df):,}`  
    **Features Used:** `{len(bundle['feature_columns'])}`
    """
)


# ---------------------------------------------------------------------------
# Helper Functions
# ---------------------------------------------------------------------------
def render_kpi_row(items: list[tuple[str, str]]) -> None:
    """Render a clean row of KPI cards."""
    cols = st.columns(len(items))
    for col, (label, value) in zip(cols, items):
        with col:
            st.markdown(
                f"""
                <div class="kpi-box">
                    <div class="kpi-label">{label}</div>
                    <div class="kpi-value">{value}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


# ---------------------------------------------------------------------------
# Page 1: Home
# ---------------------------------------------------------------------------
if selected_page == "Home":
    st.markdown(
        """
        <div class="hero-card">
            <h1>House Price Prediction System Using Machine Learning</h1>
            <p>
                An interactive data science and machine learning dashboard built with Python,
                Scikit-learn, and Streamlit to analyze property features, compare regression models,
                and estimate house prices in the dataset's original price units.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    render_kpi_row(
        [
            ("Total Records", f"{len(df):,}"),
            ("Input Features", f"{len(bundle['feature_columns'])}"),
            ("Best Model", best_model_name),
            ("Best Test R²", f"{metrics[best_model_name]['test']['r2']:.4f}"),
        ]
    )

    st.markdown("<br>", unsafe_allow_html=True)

    col_left, col_right = st.columns([1.2, 1])

    with col_left:
        st.markdown(
            """
            <div class="info-card">
                <h3>Project Overview & Objectives</h3>
                <p>
                    Estimating residential property prices involves analyzing structural attributes
                    (area, bedrooms, bathrooms, floors, construction year) alongside location and condition.
                    This academic project demonstrates an end-to-end machine learning workflow:
                </p>
                <ul>
                    <li><strong>Data Loading & Cleaning:</strong> Inspecting raw records, removing non-predictive IDs, and validating missing or duplicate values.</li>
                    <li><strong>Exploratory Data Analysis (EDA):</strong> Summarizing numerical and categorical distributions and relationships with house price.</li>
                    <li><strong>Consistent Preprocessing Pipeline:</strong> Combining median/mode imputation, feature scaling, and one-hot encoding inside a Scikit-learn <code>ColumnTransformer</code>.</li>
                    <li><strong>Model Comparison:</strong> Training and evaluating Linear Regression and Random Forest Regressor using R², MAE, and RMSE.</li>
                    <li><strong>Interactive Prediction:</strong> Serving the exact trained pipeline in a clean Streamlit web interface.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_right:
        st.markdown(
            """
            <div class="info-card">
                <h3>Technology Stack</h3>
                <ul>
                    <li><strong>Language:</strong> Python</li>
                    <li><strong>Data Handling:</strong> Pandas, NumPy</li>
                    <li><strong>Machine Learning:</strong> Scikit-learn, Joblib</li>
                    <li><strong>Visualization:</strong> Matplotlib, Seaborn, Plotly</li>
                    <li><strong>Web Dashboard:</strong> Streamlit</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            """
            <div class="info-card">
                <h3>Dataset Features Used</h3>
                <p>
                    <strong>Numeric:</strong> Area (sq ft), Bedrooms, Bathrooms, Floors, YearBuilt<br>
                    <strong>Categorical:</strong> Location, Condition, Garage<br>
                    <strong>Target:</strong> Price (original dataset numeric units)
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.info(
        "Use the left sidebar to explore the dataset, inspect visual trends, "
        "predict house prices for custom property inputs, and review real model performance metrics."
    )


# ---------------------------------------------------------------------------
# Page 2: Dataset Analysis
# ---------------------------------------------------------------------------
elif selected_page == "Dataset Analysis":
    st.markdown(
        """
        <div class="hero-card">
            <h1>Dataset Analysis & Statistics</h1>
            <p>Explore the raw Housing.csv dataset, data cleaning checks, and statistical summaries.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    cleaning = bundle["cleaning_summary"]
    render_kpi_row(
        [
            ("Rows", f"{df.shape[0]:,}"),
            ("Raw Columns", f"{df.shape[1]}"),
            ("Missing Values", f"{int(df.isnull().sum().sum())}"),
            ("Duplicate Rows", f"{cleaning['duplicates_removed']}"),
        ]
    )

    st.markdown("<br>", unsafe_allow_html=True)

    tab_preview, tab_stats, tab_quality = st.tabs(
        ["Dataset Preview", "Statistical Summary", "Data Cleaning & Schema"]
    )

    with tab_preview:
        st.subheader("Filter & Preview Records")
        filter_col1, filter_col2, filter_col3 = st.columns(3)
        with filter_col1:
            loc_filter = st.multiselect(
                "Filter by Location",
                options=sorted(df["Location"].unique()),
                default=sorted(df["Location"].unique()),
            )
        with filter_col2:
            cond_filter = st.multiselect(
                "Filter by Condition",
                options=sorted(df["Condition"].unique()),
                default=sorted(df["Condition"].unique()),
            )
        with filter_col3:
            rows_to_show = st.slider("Number of rows to display", 5, 100, 20)

        filtered_df = df[
            df["Location"].isin(loc_filter) & df["Condition"].isin(cond_filter)
        ]
        st.write(f"Showing **{min(rows_to_show, len(filtered_df))}** of **{len(filtered_df):,}** matching rows.")
        st.dataframe(filtered_df.head(rows_to_show), use_container_width=True)

    with tab_stats:
        st.subheader("Numeric Features Summary")
        numeric_cols = ["Area", "Bedrooms", "Bathrooms", "Floors", "YearBuilt", "Price"]
        st.dataframe(df[numeric_cols].describe().T.round(2), use_container_width=True)

        st.subheader("Categorical Feature Breakdown")
        cat_cols = st.columns(3)
        for idx, col_name in enumerate(["Location", "Condition", "Garage"]):
            with cat_cols[idx]:
                counts = df[col_name].value_counts().reset_index()
                counts.columns = [col_name, "Count"]
                counts["Share (%)"] = (counts["Count"] / len(df) * 100).round(1)
                st.markdown(f"**{col_name}**")
                st.dataframe(counts, use_container_width=True, hide_index=True)

    with tab_quality:
        st.subheader("Column Schema & Missing Value Check")
        schema_df = pd.DataFrame(
            {
                "Column": df.columns,
                "Data Type": df.dtypes.astype(str).values,
                "Non-Null Count": df.notnull().sum().values,
                "Missing Count": df.isnull().sum().values,
                "Unique Values": [df[c].nunique() for c in df.columns],
                "Role in ML Pipeline": [
                    "Dropped (Row Identifier)"
                    if c == "Id"
                    else ("Target Variable" if c == "Price" else "Input Feature")
                    for c in df.columns
                ],
            }
        )
        st.dataframe(schema_df, use_container_width=True, hide_index=True)
        st.success(
            "All 2,000 records have zero missing values and zero duplicate rows. "
            "The `Id` column is excluded before training so the model learns only from real property features."
        )


# ---------------------------------------------------------------------------
# Page 3: Visualizations
# ---------------------------------------------------------------------------
elif selected_page == "Visualizations":
    st.markdown(
        """
        <div class="hero-card">
            <h1>Exploratory Data Visualizations</h1>
            <p>Visual analysis of house prices, property features, and feature correlations.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    sns.set_theme(style="whitegrid")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("1. Distribution of House Prices")
        fig_hist = px.histogram(
            df,
            x="Price",
            nbins=35,
            color_discrete_sequence=["#1565C0"],
            title="House Price Distribution (Dataset Units)",
        )
        fig_hist.update_layout(
            plot_bgcolor="#FFFFFF",
            paper_bgcolor="#FFFFFF",
            xaxis_title="Price (Dataset Units)",
            yaxis_title="Number of Houses",
        )
        st.plotly_chart(fig_hist, use_container_width=True)

    with col2:
        st.subheader("2. Area vs. House Price")
        fig_scatter = px.scatter(
            df,
            x="Area",
            y="Price",
            color="Location",
            opacity=0.65,
            title="Area (sq ft) vs. Price by Location",
            color_discrete_sequence=["#0D47A1", "#1976D2", "#42A5F5", "#90CAF9"],
        )
        fig_scatter.update_layout(
            plot_bgcolor="#FFFFFF",
            paper_bgcolor="#FFFFFF",
            xaxis_title="Area (sq ft)",
            yaxis_title="Price (Dataset Units)",
        )
        st.plotly_chart(fig_scatter, use_container_width=True)

    col3, col4 = st.columns(2)

    with col3:
        st.subheader("3. Price Distribution by Location")
        fig_box_loc = px.box(
            df,
            x="Location",
            y="Price",
            color="Location",
            title="House Price Across Locations",
            color_discrete_sequence=["#0D47A1", "#1565C0", "#1E88E5", "#64B5F6"],
        )
        fig_box_loc.update_layout(
            plot_bgcolor="#FFFFFF",
            paper_bgcolor="#FFFFFF",
            showlegend=False,
            yaxis_title="Price (Dataset Units)",
        )
        st.plotly_chart(fig_box_loc, use_container_width=True)

    with col4:
        st.subheader("4. Average Price by Condition & Garage")
        grouped = (
            df.groupby(["Condition", "Garage"], as_index=False)["Price"]
            .mean()
            .round(2)
        )
        fig_bar = px.bar(
            grouped,
            x="Condition",
            y="Price",
            color="Garage",
            barmode="group",
            title="Mean Price by Condition and Garage Availability",
            color_discrete_map={"Yes": "#0D47A1", "No": "#64B5F6"},
        )
        fig_bar.update_layout(
            plot_bgcolor="#FFFFFF",
            paper_bgcolor="#FFFFFF",
            yaxis_title="Average Price (Dataset Units)",
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    col5, col6 = st.columns(2)

    with col5:
        st.subheader("5. Correlation Heatmap (Matplotlib & Seaborn)")
        fig_corr, ax_corr = plt.subplots(figsize=(7, 5))
        numeric_df = df[["Area", "Bedrooms", "Bathrooms", "Floors", "YearBuilt", "Price"]]
        corr_matrix = numeric_df.corr()
        sns.heatmap(
            corr_matrix,
            annot=True,
            fmt=".3f",
            cmap="Blues",
            linewidths=0.6,
            ax=ax_corr,
        )
        ax_corr.set_title("Numeric Feature Correlation Matrix", fontsize=12, fontweight="bold")
        plt.tight_layout()
        st.pyplot(fig_corr)
        plt.close(fig_corr)

    with col6:
        st.subheader("6. Price Trend by Bedrooms & Floors (Seaborn)")
        fig_bed, ax_bed = plt.subplots(figsize=(7, 5))
        sns.boxplot(
            data=df,
            x="Bedrooms",
            y="Price",
            hue="Floors",
            palette="Blues",
            ax=ax_bed,
        )
        ax_bed.set_title("Price Distribution by Bedrooms and Floors", fontsize=12, fontweight="bold")
        ax_bed.set_ylabel("Price (Dataset Units)")
        plt.tight_layout()
        st.pyplot(fig_bed)
        plt.close(fig_bed)


# ---------------------------------------------------------------------------
# Page 4: House Price Prediction
# ---------------------------------------------------------------------------
elif selected_page == "House Price Prediction":
    st.markdown(
        """
        <div class="hero-card">
            <h1>House Price Prediction</h1>
            <p>
                Enter property features below. Your inputs pass through the exact same
                preprocessing pipeline used during model training.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    ranges = bundle["numeric_ranges"]
    cat_opts = bundle["categorical_options"]

    with st.form("prediction_form"):
        st.subheader("Property Specifications")
        c1, c2, c3 = st.columns(3)

        with c1:
            area = st.number_input(
                "Area (sq ft)",
                min_value=ranges["Area"]["min"],
                max_value=ranges["Area"]["max"],
                value=ranges["Area"]["median"],
                step=50,
            )
            bedrooms = st.selectbox(
                "Bedrooms",
                options=list(range(ranges["Bedrooms"]["min"], ranges["Bedrooms"]["max"] + 1)),
                index=2,
            )
            bathrooms = st.selectbox(
                "Bathrooms",
                options=list(range(ranges["Bathrooms"]["min"], ranges["Bathrooms"]["max"] + 1)),
                index=1,
            )

        with c2:
            floors = st.selectbox(
                "Floors",
                options=list(range(ranges["Floors"]["min"], ranges["Floors"]["max"] + 1)),
                index=1,
            )
            year_built = st.slider(
                "Year Built",
                min_value=ranges["YearBuilt"]["min"],
                max_value=ranges["YearBuilt"]["max"],
                value=ranges["YearBuilt"]["median"],
            )
            garage = st.radio(
                "Garage Availability",
                options=cat_opts["Garage"],
                horizontal=True,
            )

        with c3:
            location = st.selectbox(
                "Location",
                options=cat_opts["Location"],
            )
            condition = st.selectbox(
                "Property Condition",
                options=cat_opts["Condition"],
            )

        submitted = st.form_submit_button("Predict House Price", type="primary", use_container_width=True)

    if submitted:
        input_df = pd.DataFrame(
            [
                {
                    "Area": area,
                    "Bedrooms": bedrooms,
                    "Bathrooms": bathrooms,
                    "Floors": floors,
                    "YearBuilt": year_built,
                    "Location": location,
                    "Condition": condition,
                    "Garage": garage,
                }
            ]
        )

        predicted_price = float(best_model.predict(input_df)[0])

        # Also compute the secondary model's estimate for transparency
        secondary_estimates = {
            name: float(pipe.predict(input_df)[0])
            for name, pipe in bundle["all_models"].items()
        }

        st.markdown(
            f"""
            <div class="prediction-card">
                <div class="prediction-title">Estimated House Price ({best_model_name})</div>
                <div class="prediction-amount">{predicted_price:,.2f}</div>
                <div class="prediction-unit">
                    Displayed in the dataset's original numeric price units
                    (dataset range: {df['Price'].min():,} to {df['Price'].max():,}).
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("<br>", unsafe_allow_html=True)
        res_col1, res_col2 = st.columns(2)
        with res_col1:
            st.subheader("Submitted Property Summary")
            st.dataframe(input_df.T.rename(columns={0: "Value"}), use_container_width=True)
        with res_col2:
            st.subheader("Both Models on This Input")
            comp_df = pd.DataFrame(
                [
                    {
                        "Model": name,
                        "Predicted Price (Dataset Units)": f"{val:,.2f}",
                        "Selected": "Yes (Best)" if name == best_model_name else "No",
                    }
                    for name, val in secondary_estimates.items()
                ]
            )
            st.dataframe(comp_df, use_container_width=True, hide_index=True)

        st.caption(
            "Disclaimer: This output is an educational machine learning estimate expressed in the "
            "dataset's original numeric price units. It does not represent a real-world market valuation "
            "or a specific currency such as INR."
        )


# ---------------------------------------------------------------------------
# Page 5: Model Performance
# ---------------------------------------------------------------------------
elif selected_page == "Model Performance":
    st.markdown(
        """
        <div class="hero-card">
            <h1>Model Performance & Evaluation</h1>
            <p>
                Honest comparison of Linear Regression and Random Forest Regressor on the
                20% held-out test split (400 records).
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.success(
        f"**Selected Best Model:** {best_model_name} "
        f"(Test R²: `{metrics[best_model_name]['test']['r2']:.4f}`, "
        f"Test MAE: `{metrics[best_model_name]['test']['mae']:,.2f}`, "
        f"Test RMSE: `{metrics[best_model_name]['test']['rmse']:,.2f}`)"
    )

    # Build comparison table from real metrics stored in model.pkl
    comparison_rows = []
    for model_name, m in metrics.items():
        comparison_rows.append(
            {
                "Model": model_name,
                "Train R²": round(m["train"]["r2"], 4),
                "Test R²": round(m["test"]["r2"], 4),
                "Test MAE": round(m["test"]["mae"], 2),
                "Test RMSE": round(m["test"]["rmse"], 2),
                "Selected": "Winner" if model_name == best_model_name else "-",
            }
        )
    comparison_df = pd.DataFrame(comparison_rows)
    st.subheader("1. Regression Metrics Comparison Table")
    st.dataframe(comparison_df, use_container_width=True, hide_index=True)

    st.info(
        "**Why is R² near zero on this dataset?** In `Housing.csv`, the numeric and categorical "
        "features have near-zero correlation with `Price` (for example, `Area` vs `Price` correlation "
        "is `0.0015`). Because `Price` behaves nearly independently of the input features, no regression "
        "model can achieve a high R². In this scenario, **Linear Regression** generalizes better than "
        "**Random Forest Regressor** (which overfits training noise, resulting in higher Train R² but "
        "worse Test RMSE), so Linear Regression is selected."
    )

    col_m1, col_m2 = st.columns(2)
    with col_m1:
        st.subheader("2. Error Comparison (MAE & RMSE)")
        err_df = comparison_df.melt(
            id_vars="Model",
            value_vars=["Test MAE", "Test RMSE"],
            var_name="Metric",
            value_name="Error (Dataset Units)",
        )
        fig_err = px.bar(
            err_df,
            x="Model",
            y="Error (Dataset Units)",
            color="Metric",
            barmode="group",
            color_discrete_map={"Test MAE": "#42A5F5", "Test RMSE": "#0D47A1"},
        )
        fig_err.update_layout(plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF")
        st.plotly_chart(fig_err, use_container_width=True)

    with col_m2:
        st.subheader("3. Actual vs. Predicted (Test Set)")
        y_test = np.array(bundle["y_test"])
        y_pred_best = np.array(bundle["test_predictions"][best_model_name])
        fig_avp = go.Figure()
        fig_avp.add_trace(
            go.Scatter(
                x=y_test,
                y=y_pred_best,
                mode="markers",
                name=best_model_name,
                marker=dict(color="#1565C0", opacity=0.65),
            )
        )
        min_v, max_v = float(y_test.min()), float(y_test.max())
        fig_avp.add_trace(
            go.Scatter(
                x=[min_v, max_v],
                y=[min_v, max_v],
                mode="lines",
                name="Ideal y = x",
                line=dict(color="#D32F2F", dash="dash"),
            )
        )
        fig_avp.update_layout(
            plot_bgcolor="#FFFFFF",
            paper_bgcolor="#FFFFFF",
            xaxis_title="Actual Price (Dataset Units)",
            yaxis_title="Predicted Price (Dataset Units)",
        )
        st.plotly_chart(fig_avp, use_container_width=True)

    col_f1, col_f2 = st.columns(2)
    with col_f1:
        st.subheader(f"4. Feature Importance ({best_model_name})")
        imp_df = pd.DataFrame(bundle["feature_importances"][best_model_name])
        fig_imp = px.bar(
            imp_df.sort_values("Importance", ascending=True),
            x="Importance",
            y="Feature",
            orientation="h",
            color_discrete_sequence=["#1565C0"],
        )
        fig_imp.update_layout(plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF")
        st.plotly_chart(fig_imp, use_container_width=True)

    with col_f2:
        st.subheader(f"5. Residual Distribution ({best_model_name})")
        residuals = y_test - y_pred_best
        fig_res, ax_res = plt.subplots(figsize=(7, 4.5))
        sns.histplot(residuals, bins=25, kde=True, color="#1565C0", ax=ax_res)
        ax_res.axvline(0, color="#D32F2F", linestyle="--", linewidth=1.2)
        ax_res.set_title("Test Residuals (Actual - Predicted)")
        ax_res.set_xlabel("Residual Error (Dataset Units)")
        plt.tight_layout()
        st.pyplot(fig_res)
        plt.close(fig_res)
