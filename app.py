import glob
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="NYC Neighborhood NO2 Predictor",
    page_icon="🌫️",
    layout="wide",
)

BOROUGH_MAP = {
    "All Boroughs": None,
    "Bronx": "1",
    "Brooklyn": "2",
    "Manhattan": "3",
    "Queens": "4",
    "Staten Island": "5",
}


@st.cache_resource
def load_model():
    return joblib.load("model.joblib")


@st.cache_data
def load_no2_reference():
    csv_files = sorted(glob.glob("*.csv"))
    if not csv_files:
        return None

    df = pd.read_csv(csv_files[0])
    no2 = df[df["Name"].str.contains("Nitrogen dioxide", case=False, na=False)].copy()
    no2["Start_Date"] = pd.to_datetime(no2["Start_Date"], errors="coerce")
    no2["year"] = no2["Start_Date"].dt.year
    no2 = no2.dropna(
        subset=["Geo Type Name", "Geo Place Name", "Geo Join ID", "Measure", "year", "Data Value"]
    )
    no2["year"] = no2["year"].astype(int)
    no2["Geo Join ID"] = no2["Geo Join ID"].astype(int).astype(str)
    return no2


def filter_locations(df: pd.DataFrame, geo_type: str) -> list[str]:
    subset = df[df["Geo Type Name"] == geo_type]

    if geo_type in ["CD", "UHF34", "UHF42"]:
        selected_borough = st.selectbox("Filter by Borough", list(BOROUGH_MAP.keys()))
        prefix = BOROUGH_MAP[selected_borough]
        if prefix:
            subset = subset[subset["Geo Join ID"].str.startswith(prefix)]

    search_query = st.text_input(
        "Search Neighborhood",
        placeholder="Type a name (e.g., Jamaica, Harlem)...",
    )
    places = sorted(subset["Geo Place Name"].unique())

    if search_query:
        places = [p for p in places if search_query.lower() in p.lower()]

    return places


model = load_model()
ref_df = load_no2_reference()

st.title("NYC Neighborhood Nitrogen Dioxide (NO₂) Predictor")
st.caption(
    "CS383 Data Science Capstone — Tuned Gradient Boosting Regressor "
    "(Test MAE: 0.864 ppb | Test RMSE: 1.195 ppb | Test R²: 0.9606)"
)

tab_pred, tab_card = st.tabs(["Interactive Predictor", "Model Card & Limitations"])

with tab_pred:
    if ref_df is None:
        st.error("NYC Air Quality CSV file not found in the project directory.")
        st.stop()

    col_in, col_out = st.columns([1, 1.3], gap="large")

    with col_in:
        st.subheader("1. Select Location & Time Period")

        geo_types = sorted(ref_df["Geo Type Name"].unique())
        default_geo_idx = geo_types.index("CD") if "CD" in geo_types else 0
        geo_type = st.selectbox("Geography Level (Geo Type Name)", geo_types, index=default_geo_idx)

        valid_places = filter_locations(ref_df, geo_type)
        if not valid_places:
            st.warning("No neighborhoods match your filter. Clear the search box or select 'All Boroughs'.")
            st.stop()

        geo_place = st.selectbox("Neighborhood / Area (Geo Place Name)", valid_places)

        measures = sorted(ref_df["Measure"].unique())
        measure = st.selectbox("Seasonal Measurement Period (Measure)", measures)

        min_yr, max_yr = int(ref_df["year"].min()), int(ref_df["year"].max())
        year = st.slider("Year", min_value=min_yr, max_value=max_yr + 2, value=max_yr)

        if year > max_yr:
            st.warning(
                f"Years after {max_yr} extrapolate beyond the training window ({min_yr}–{max_yr})."
            )

    with col_out:
        st.subheader("2. Predicted NO₂ Concentration")

        input_row = pd.DataFrame(
            [
                {
                    "Geo Type Name": geo_type,
                    "Geo Place Name": geo_place,
                    "Measure": measure,
                    "year": year,
                }
            ]
        )

        pred_ppb = float(model.predict(input_row)[0])
        city_avg = float(ref_df["Data Value"].mean())
        delta_vs_avg = pred_ppb - city_avg

        m1, m2 = st.columns(2)
        m1.metric(
            label="Predicted NO₂ (ppb)",
            value=f"{pred_ppb:.2f} ppb",
            delta=f"{delta_vs_avg:+.2f} ppb vs. NYC historical avg ({city_avg:.1f} ppb)",
            delta_color="inverse",
        )
        m2.metric(
            label="Model Expected Error (Test MAE)",
            value="± 0.864 ppb",
            help="Mean Absolute Error across 1,354 held-out NYC test records.",
        )

        hist_subset = ref_df[
            (ref_df["Geo Type Name"] == geo_type)
            & (ref_df["Geo Place Name"] == geo_place)
            & (ref_df["Measure"] == measure)
        ].sort_values("year")

        if not hist_subset.empty:
            st.markdown(f"**Historical NYC DOHMH Readings — {geo_place} ({measure})**")
            chart_df = hist_subset[["year", "Data Value"]].rename(
                columns={"year": "Year", "Data Value": "Observed NO₂ (ppb)"}
            )
            st.line_chart(chart_df.set_index("Year"))
        else:
            st.info("No historical records for this exact neighborhood-season combination.")

with tab_card:
    st.subheader("Model Card: NYC Neighborhood NO₂ Concentration Predictor")
    st.markdown(
        """             
- Labeling to understand the model and it's goals - Estimating 
neighbohood-level seasonal/annual NO2 in ppb for public-Health screening and education

- It's limitations and boundaires - Records seasonal and annual
 neighborhood averages of Air Quality 

- What can go wrong? -  Looks at the real-world consequences of errors and blind spots. 
 Under-predicting NO2 in a high-traffic neighborhood could delay air-quality interventions, while over-predicting could unfairly prioritize an area.

- Responsible Use - use the predictions as an exploratory screening
  and visualization aid alongside live NYC DEP / EPA monitoring and re-train the pipeline when new annual NYC DOHMH air-quality surveillance data is released.
    """
    )