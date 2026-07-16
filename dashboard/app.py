import os
from datetime import date, timedelta
from pathlib import Path

import altair as alt
import httpx
import pandas as pd
import streamlit as st

API_URL = os.getenv("FARE_API_URL", "http://localhost:8000")
APP_DIR = Path(__file__).resolve().parent
DATA_DIR = APP_DIR / "data"


@st.cache_data
def load_dashboard_data():
    monthly = pd.read_csv(DATA_DIR / "monthly_fare_statistics.csv")
    aircraft = pd.read_csv(DATA_DIR / "aircraft_options.csv")
    horizon = pd.read_csv(DATA_DIR / "fare_by_booking_horizon.csv")
    return monthly, aircraft, horizon


monthly_statistics, aircraft_statistics, booking_horizon = load_dashboard_data()

st.set_page_config(
    page_title="AA/DFW Fare Estimator",
    page_icon="✈️",
    layout="centered",
)

st.title("AA/DFW Nonstop Fare Estimator")
st.caption(
    "Estimate an Expedia-style quoted total fare for an AA nonstop coach itinerary."
)

direction = st.radio(
    "Direction",
    ["To DFW", "From DFW"],
    horizontal=True,
)

other_airport = st.text_input(
    "Other airport",
    value="LGA",
    max_chars=3,
).upper()

starting_airport = other_airport if direction == "To DFW" else "DFW"
destination_airport = "DFW" if direction == "To DFW" else other_airport
selected_route = f"{starting_airport}_{destination_airport}"

left, right = st.columns(2)

with left:
    search_date = st.date_input(
        "Search date",
        value=date.today(),
    )
    departure_hour = st.slider(
        "Departure hour",
        0,
        23,
        9,
    )
    duration = st.number_input(
        "Travel duration (minutes)",
        30,
        1440,
        210,
    )
    basic_economy = st.checkbox("Basic economy")

with right:
    flight_date = st.date_input(
        "Flight date",
        value=date.today() + timedelta(days=21),
    )
    arrival_hour = st.slider(
        "Arrival hour",
        0,
        23,
        12,
    )
    distance = st.number_input(
        "Travel distance (miles)",
        50,
        10000,
        1389,
    )
    equipment = st.selectbox(
        "Aircraft",
        aircraft_statistics["aircraft"].tolist(),
        index=1,
    )

if st.button(
    "Estimate fare",
    type="primary",
    use_container_width=True,
):
    payload = {
        "search_date": search_date.isoformat(),
        "flight_date": flight_date.isoformat(),
        "starting_airport": starting_airport,
        "destination_airport": destination_airport,
        "departure_hour_local": departure_hour,
        "arrival_hour_local": arrival_hour,
        "travel_duration_minutes": duration,
        "total_travel_distance": distance,
        "equipment_description": equipment,
        "is_basic_economy": basic_economy,
    }

    try:
        response = httpx.post(
            f"{API_URL}/predict",
            json=payload,
            timeout=30,
        )
        response.raise_for_status()
        result = response.json()
        st.metric(
            "Estimated total fare",
            f"${result['predicted_total_fare']:,.2f}",
        )
        st.caption(
            f"{result['route']} · "
            f"{result['days_until_departure']} days before departure · "
            f"{result['model_name']}"
        )
    except httpx.HTTPStatusError as exc:
        st.error(
            exc.response.json().get(
                "detail",
                str(exc),
            )
        )
    except httpx.HTTPError:
        st.error(
            f"Cannot reach the prediction API at {API_URL}."
        )

st.divider()
st.subheader("Historical fare insights")
st.caption(
    "These statistics summarize the 2022 training and validation quotes."
)

route_statistics = monthly_statistics[
    monthly_statistics["ROUTE"].eq(selected_route)
].copy()

if route_statistics.empty:
    chart_statistics = monthly_statistics[
        monthly_statistics["ROUTE"].eq("All routes")
    ].copy()
    chart_title = "Monthly fare trend for all AA/DFW routes"
    st.info(
        f"Historical route statistics are unavailable for {selected_route}. "
        "The chart shows all routes."
    )
else:
    chart_statistics = route_statistics
    chart_title = f"Monthly fare trend for {selected_route}"

month_names = {
    4: "Apr",
    5: "May",
    6: "Jun",
    7: "Jul",
    8: "Aug",
    9: "Sep",
    10: "Oct",
    11: "Nov",
}

chart_statistics["Month"] = chart_statistics["FLIGHT_MONTH"].map(month_names)

monthly_long = chart_statistics.melt(
    id_vars=["FLIGHT_MONTH", "Month", "quotes"],
    value_vars=["median_fare", "mean_fare"],
    var_name="Statistic",
    value_name="Fare",
)

monthly_long["Statistic"] = monthly_long["Statistic"].map(
    {
        "median_fare": "Median fare",
        "mean_fare": "Mean fare",
    }
)

monthly_chart = (
    alt.Chart(monthly_long)
    .mark_line(point=True, strokeWidth=3)
    .encode(
        x=alt.X(
            "Month:N",
            sort=chart_statistics["Month"].tolist(),
            title="Flight month",
        ),
        y=alt.Y(
            "Fare:Q",
            title="Fare ($)",
            scale=alt.Scale(zero=False),
        ),
        color=alt.Color(
            "Statistic:N",
            scale=alt.Scale(
                range=["#2563eb", "#f97316"],
            ),
        ),
        tooltip=[
            "Month:N",
            "Statistic:N",
            alt.Tooltip("Fare:Q", format="$.2f"),
            alt.Tooltip("quotes:Q", format=","),
        ],
    )
    .properties(
        title=chart_title,
        height=320,
    )
)

st.altair_chart(
    monthly_chart,
    use_container_width=True,
)

if not route_statistics.empty:
    route_quotes = int(route_statistics["quotes"].sum())
    route_median = (
        route_statistics["median_fare"]
        .median()
    )
    metric_left, metric_right = st.columns(2)
    metric_left.metric(
        "Historical quotes",
        f"{route_quotes:,}",
    )
    metric_right.metric(
        "Median monthly fare",
        f"${route_median:,.2f}",
    )

st.subheader("Fare by booking horizon")

horizon_chart = (
    alt.Chart(booking_horizon)
    .mark_line(color="#2563eb", strokeWidth=3)
    .encode(
        x=alt.X(
            "DAYS_UNTIL_DEPARTURE:Q",
            title="Days until departure",
        ),
        y=alt.Y(
            "median_fare:Q",
            title="Median fare ($)",
            scale=alt.Scale(zero=False),
        ),
        tooltip=[
            alt.Tooltip(
                "DAYS_UNTIL_DEPARTURE:Q",
                title="Days before departure",
            ),
            alt.Tooltip(
                "median_fare:Q",
                title="Median fare",
                format="$.2f",
            ),
            alt.Tooltip(
                "quotes:Q",
                title="Quotes",
                format=",",
            ),
        ],
    )
    .properties(height=280)
)

st.altair_chart(
    horizon_chart,
    use_container_width=True,
)

st.info(
    "Historical patterns are descriptive and do not guarantee a future purchasable fare."
)
