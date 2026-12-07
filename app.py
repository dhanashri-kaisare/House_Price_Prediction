from pathlib import Path
import duckdb
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Bengaluru Real Estate Valuation & SQL Intelligence",
    page_icon="🏙️",
    layout="wide",
)

MODEL_PATH = Path("artifacts/model_bundle.joblib")
CLEANED_CSV_PATH = Path("data/cleaned_bengaluru_housing.csv")


@st.cache_resource
def load_bundle():
    if not MODEL_PATH.exists():
        import train_and_evaluate
        train_and_evaluate.main()
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_cleaned_df() -> pd.DataFrame:
    if not CLEANED_CSV_PATH.exists():
        import train_and_evaluate
        train_and_evaluate.main()
    return pd.read_csv(CLEANED_CSV_PATH)

def format_inr_lakhs(lakhs: float) -> str:
    if lakhs >= 100:
        return f"₹{lakhs / 100:.2f} Cr"
    return f"₹{lakhs:.2f} L"


def predict_with_interval(bundle, location: str, sqft: float, bath: int, bhk: int):
    input_df = pd.DataFrame(
        [{"location": location, "total_sqft": sqft, "bath": bath, "bhk": bhk}]
    )
    point_pred = float(bundle["best_pipeline"].predict(input_df)[0])

    # Compute 10th-90th percentile spread across individual Random Forest trees
    rf_pipe = bundle["rf_pipeline"]
    X_trans = rf_pipe.named_steps["preprocessor"].transform(input_df)
    tree_preds = np.array(
        [tree.predict(X_trans)[0] for tree in rf_pipe.named_steps["model"].estimators_]
    )
    low_10, high_90 = np.percentile(tree_preds, [10, 90])
    return max(point_pred, 5.0), max(float(low_10), 5.0), max(float(high_90), 5.0)


bundle = load_bundle()
df = load_cleaned_df()

st.title("🏙️ Bengaluru Real Estate Price Estimator & SQL Market Intelligence")
st.caption(
    f"Trained on {bundle['cleaned_row_count']:,} cleaned mid-market listings "
    f"(from {bundle['raw_row_count']:,} raw rows) · Best Model: **{bundle['best_model_name']}**"
)

tab1, tab2 = st.tabs(["🏠 Price & Valuation Estimator", "🗄️ DuckDB SQL Market Analytics"])

with tab1:
    col_in, col_out = st.columns([1, 1.4], gap="large")

    with col_in:
        st.subheader("Property Configuration")
        locations = bundle["locations"]
        default_idx = locations.index("Whitefield") if "Whitefield" in locations else 0
        location = st.selectbox("Locality", locations, index=default_idx)
        bhk = st.slider("Bedrooms (BHK)", min_value=1, max_value=6, value=2)
        bath = st.slider("Bathrooms", min_value=1, max_value=6, value=2)
        sqft = st.number_input(
            "Total Built-up Area (sq. ft.)",
            min_value=300,
            max_value=15000,
            value=1200,
            step=50,
        )

    with col_out:
        st.subheader("Model Valuation & Market Benchmark")
        sqft_per_bhk = sqft / bhk
        if sqft_per_bhk < 300:
            st.warning(
                f"⚠️ **Space Anomaly Warning:** {sqft_per_bhk:.0f} sq. ft. per BHK is below the "
                "300 sq. ft./BHK domain threshold used during cleaning. Model estimates may be unreliable."
            )

        pred, p10, p90 = predict_with_interval(bundle, location, float(sqft), bath, bhk)
        est_pps = (pred * 100000.0) / sqft

        loc_df = df[df["location"] == location]
        loc_median_pps = float(loc_df["price_per_sqft"].median()) if not loc_df.empty else est_pps
        diff_pct = ((est_pps - loc_median_pps) / loc_median_pps) * 100.0

        m1, m2, m3 = st.columns(3)
        m1.metric("Estimated Price", format_inr_lakhs(pred))
        m2.metric("Est. Price / Sq. Ft.", f"₹{est_pps:,.0f}", f"{diff_pct:+.1f}% vs median")
        m3.metric("Locality Median / Sq. Ft.", f"₹{loc_median_pps:,.0f}", f"{len(loc_df)} listings")

        st.info(
            f"📊 **10th–90th Percentile Model Range:** {format_inr_lakhs(p10)} to {format_inr_lakhs(p90)} "
            "*(statistical spread across decision trees—an estimate range, not a price guarantee)*."
        )

        # Top 3 closest comparable properties in the same locality
        st.markdown("#### 🔍 Top 3 Comparable Listings in This Locality")
        if not loc_df.empty:
            comp_df = loc_df.copy()
            comp_df["area_diff"] = (comp_df["total_sqft"] - sqft).abs()
            comp_df["bhk_diff"] = (comp_df["bhk"] - bhk).abs()
            top_comps = (
                comp_df.sort_values(["bhk_diff", "area_diff"])
                .head(3)[["location", "bhk", "bath", "total_sqft", "price", "price_per_sqft"]]
                .rename(
                    columns={
                        "location": "Locality",
                        "bhk": "BHK",
                        "bath": "Bath",
                        "total_sqft": "Sq. Ft.",
                        "price": "Price (₹ Lakhs)",
                        "price_per_sqft": "₹ / Sq. Ft.",
                    }
                )
            )
            top_comps["₹ / Sq. Ft."] = top_comps["₹ / Sq. Ft."].round(0).astype(int)
            st.dataframe(top_comps, use_container_width=True, hide_index=True)

with tab2:
    st.subheader("Live SQL Market Intelligence (Powered by DuckDB)")
    st.markdown(
        "Executes analytical SQL directly against `cleaned_bengaluru_housing.csv` to audit "
        "locality pricing premiums, BHK density, and data-cleaning coverage."
    )

    con = duckdb.connect(database=":memory:")
    con.register("housing", df)

    q_top_loc = """
    SELECT
        location AS Locality,
        COUNT(*) AS Listings,
        ROUND(MEDIAN(price), 2) AS Median_Price_Lakhs,
        ROUND(MEDIAN(price_per_sqft), 0) AS Median_Price_Per_SqFt
    FROM housing
    WHERE location != 'other'
    GROUP BY location
    HAVING COUNT(*) >= 30
    ORDER BY Median_Price_Per_SqFt DESC
    LIMIT 12;
    """

    q_bhk_summary = """
    SELECT
        bhk AS BHK,
        COUNT(*) AS Listings,
        ROUND(AVG(total_sqft), 0) AS Avg_SqFt,
        ROUND(MEDIAN(price), 2) AS Median_Price_Lakhs,
        ROUND(MIN(total_sqft / bhk), 0) AS Min_SqFt_Per_BHK
    FROM housing
    WHERE bhk <= 5
    GROUP BY bhk
    ORDER BY bhk;
    """

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**1. Top 12 Premium Localities (Min. 30 Listings)**")
        res_loc = con.execute(q_top_loc).df()
        st.dataframe(res_loc, use_container_width=True, hide_index=True)
        with st.expander("View SQL Query"):
            st.code(q_top_loc.strip(), language="sql")

    with c2:
        st.markdown("**2. Configuration Breakdown by BHK (1–5 BHK)**")
        res_bhk = con.execute(q_bhk_summary).df()
        st.dataframe(res_bhk, use_container_width=True, hide_index=True)
        with st.expander("View SQL Query"):
            st.code(q_bhk_summary.strip(), language="sql")

    st.markdown("**3. Honest Model Benchmark Comparison (5-Fold CV + Holdout)**")
    metrics_df = pd.DataFrame.from_dict(bundle["metrics"], orient="index").reset_index()
    metrics_df.columns = ["Model", "5-Fold CV R²", "Holdout R²", "Holdout MAE (₹L)", "Holdout RMSE (₹L)"]
    st.dataframe(metrics_df, use_container_width=True, hide_index=True)