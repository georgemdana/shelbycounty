from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import pandas as pd
import streamlit as st


DATA_PATH = Path(__file__).parent / "data" / "collierville_voter_roll_event_level.csv.gz"


@st.cache_data(show_spinner=False)
def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    df["VRS_ID"] = df["VRS_ID"].astype(str)
    df["Election_Date"] = pd.to_datetime(df["Election_Date"], errors="coerce")
    df["Date_of_Birth"] = pd.to_datetime(df["Date_of_Birth"], errors="coerce")
    df["Registration_Date"] = pd.to_datetime(df["Registration_Date"], errors="coerce")
    df["Voted_Flag"] = pd.to_numeric(df["Voted_Flag"], errors="coerce").fillna(0).astype(int)
    df["Age"] = pd.to_numeric(df["Age"], errors="coerce")
    return df


def latest_party_by_voter(event_df: pd.DataFrame) -> pd.Series:
    party_df = event_df.dropna(subset=["Party_Any_Clean"]).copy()
    if party_df.empty:
        return pd.Series(dtype="object")
    party_df = party_df.sort_values(["VRS_ID", "Election_Date"], na_position="first")
    return party_df.groupby("VRS_ID")["Party_Any_Clean"].last()


def build_voter_profile(event_df: pd.DataFrame) -> pd.DataFrame:
    voter_cols = [
        "VRS_ID",
        "Legacy_ID",
        "State_ID",
        "Precinct",
        "Split",
        "First_Name",
        "Middle_Name",
        "Last_Name",
        "Address_1",
        "Address_2",
        "City",
        "State",
        "Zip",
        "Latitude",
        "Longitude",
        "Voter_Status",
        "Race",
        "Gender",
        "Date_of_Birth",
        "Age",
        "Registration_Date",
        "Phone",
        "Email",
        "Congressional_Dist",
        "Senate",
        "County_Comm",
        "School_District",
        "Municipality",
    ]
    existing = [c for c in voter_cols if c in event_df.columns]
    voters = event_df[existing].drop_duplicates(subset=["VRS_ID"]).copy()
    return voters


def main() -> None:
    st.set_page_config(page_title="Voter Roll Dashboard", layout="wide")
    st.title("Voter Roll Dashboard")
    st.caption("Example app using the full event-level voter dataset for filtering, targeting, and mapping.")

    df = load_data(str(DATA_PATH))
    voters = build_voter_profile(df)

    if df.empty:
        st.error("No data loaded.")
        return

    valid_dates = df["Election_Date"].dropna()
    min_date = valid_dates.min().date() if not valid_dates.empty else pd.Timestamp.today().date()
    max_date = valid_dates.max().date() if not valid_dates.empty else pd.Timestamp.today().date()

    with st.sidebar:
        st.header("Filters")

        city_options = sorted(voters["City"].dropna().astype(str).unique().tolist()) if "City" in voters.columns else []
        selected_cities = st.multiselect("City", city_options, default=city_options)

        zip_options = sorted(voters["Zip"].dropna().astype(str).unique().tolist()) if "Zip" in voters.columns else []
        selected_zips = st.multiselect("Zip", zip_options, default=zip_options)

        precinct_options = sorted(voters["Precinct"].dropna().astype(str).unique().tolist())
        selected_precincts = st.multiselect("Precinct", precinct_options, default=precinct_options)

        gender_options = sorted(voters["Gender"].dropna().astype(str).unique().tolist())
        selected_genders = st.multiselect("Gender", gender_options, default=gender_options)

        age_min = int(voters["Age"].min()) if voters["Age"].notna().any() else 18
        age_max = int(voters["Age"].max()) if voters["Age"].notna().any() else 100
        selected_age_range = st.slider("Age Range", min_value=age_min, max_value=age_max, value=(age_min, age_max))

        selected_date_range = st.date_input(
            "Election Date Range",
            value=(min_date, max_date),
            min_value=min_date,
            max_value=max_date,
        )
        if isinstance(selected_date_range, tuple) and len(selected_date_range) == 2:
            start_date, end_date = selected_date_range
        else:
            start_date = min_date
            end_date = max_date

        years_back = st.slider("Last X Years (for vote count)", min_value=1, max_value=20, value=4)
        min_votes_last_x_years = st.slider("Minimum Times Voted in Last X Years", min_value=0, max_value=20, value=1)

    filtered_events = df[(df["Election_Date"] >= pd.Timestamp(start_date)) & (df["Election_Date"] <= pd.Timestamp(end_date))]

    party_series = latest_party_by_voter(filtered_events if not filtered_events.empty else df)
    voters = voters.merge(party_series.rename("Party_Any_Clean"), on="VRS_ID", how="left")
    party_options = sorted(voters["Party_Any_Clean"].dropna().astype(str).unique().tolist())
    selected_parties = st.sidebar.multiselect("Party", party_options, default=party_options)

    end_anchor = pd.Timestamp(end_date)
    cutoff_date = end_anchor - timedelta(days=365 * years_back)
    recent_votes = df[(df["Election_Date"] >= cutoff_date) & (df["Election_Date"] <= end_anchor) & (df["Voted_Flag"] == 1)]
    vote_counts_recent = recent_votes.groupby("VRS_ID", as_index=False)["Voted_Flag"].sum()
    vote_counts_recent = vote_counts_recent.rename(columns={"Voted_Flag": "Times_Voted_Last_X_Years"})

    votes_in_date_range = filtered_events[filtered_events["Voted_Flag"] == 1].groupby("VRS_ID", as_index=False)["Voted_Flag"].sum()
    votes_in_date_range = votes_in_date_range.rename(columns={"Voted_Flag": "Times_Voted_In_Selected_Date_Range"})

    voters = voters.merge(vote_counts_recent, on="VRS_ID", how="left")
    voters = voters.merge(votes_in_date_range, on="VRS_ID", how="left")
    voters["Times_Voted_Last_X_Years"] = voters["Times_Voted_Last_X_Years"].fillna(0).astype(int)
    voters["Times_Voted_In_Selected_Date_Range"] = voters["Times_Voted_In_Selected_Date_Range"].fillna(0).astype(int)

    filtered_voters = voters.copy()
    if selected_cities and "City" in filtered_voters.columns:
        filtered_voters = filtered_voters[filtered_voters["City"].astype(str).isin(selected_cities)]
    if selected_zips and "Zip" in filtered_voters.columns:
        filtered_voters = filtered_voters[filtered_voters["Zip"].astype(str).isin(selected_zips)]
    if selected_precincts:
        filtered_voters = filtered_voters[filtered_voters["Precinct"].astype(str).isin(selected_precincts)]
    if selected_genders:
        filtered_voters = filtered_voters[filtered_voters["Gender"].astype(str).isin(selected_genders)]
    if selected_parties:
        filtered_voters = filtered_voters[filtered_voters["Party_Any_Clean"].astype(str).isin(selected_parties)]

    filtered_voters = filtered_voters[
        (filtered_voters["Age"].fillna(-1) >= selected_age_range[0])
        & (filtered_voters["Age"].fillna(-1) <= selected_age_range[1])
        & (filtered_voters["Times_Voted_Last_X_Years"] >= min_votes_last_x_years)
    ]

    col1, col2, col3 = st.columns(3)
    col1.metric("Matching Voters", f"{len(filtered_voters):,}")
    col2.metric("Date Range", f"{start_date} to {end_date}")
    col3.metric(f"Min Votes in Last {years_back} Years", min_votes_last_x_years)

    st.subheader("Filtered Voter List")
    display_cols = [
        "VRS_ID",
        "First_Name",
        "Last_Name",
        "Address_1",
        "Address_2",
        "City",
        "State",
        "Zip",
        "Precinct",
        "Gender",
        "Age",
        "Party_Any_Clean",
        "Times_Voted_Last_X_Years",
        "Times_Voted_In_Selected_Date_Range",
        "Phone",
        "Email",
    ]
    display_cols = [c for c in display_cols if c in filtered_voters.columns]
    st.dataframe(filtered_voters[display_cols], use_container_width=True, height=420)

    csv_bytes = filtered_voters.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download Filtered List as CSV",
        data=csv_bytes,
        file_name="filtered_voter_targets.csv",
        mime="text/csv",
    )

    st.subheader("Map of Matching Voters")
    map_df = filtered_voters.copy()
    map_df["Latitude"] = pd.to_numeric(map_df["Latitude"], errors="coerce")
    map_df["Longitude"] = pd.to_numeric(map_df["Longitude"], errors="coerce")
    map_df = map_df.dropna(subset=["Latitude", "Longitude"])

    if map_df.empty:
        st.info("No mappable records after filters.")
    else:
        st.map(map_df.rename(columns={"Latitude": "lat", "Longitude": "lon"})[["lat", "lon"]], size=8, zoom=10)
        st.caption("Map points use latitude/longitude from the voter file.")

    with st.expander("How this maps to a Tableau workbook"):
        st.markdown(
            """
            - Voter list table -> Tableau detail sheet.
            - KPI metrics (matching voters, vote frequency) -> Tableau dashboard header.
            - Map points -> Tableau map layer using latitude/longitude.
            - Sidebar filters here mirror Tableau quick filters and parameter controls.
            """
        )


if __name__ == "__main__":
    main()
