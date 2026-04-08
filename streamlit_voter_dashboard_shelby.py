from __future__ import annotations

from datetime import date, timedelta
from functools import reduce
from pathlib import Path
import re

import pandas as pd
import streamlit as st


DATA_PATH = str(Path(__file__).parent / "data" / "shelby_voter_roll_event_level.csv.gz")


CONSTANT_COLUMNS_MAP = {
    "VRS ID": "VRS_ID",
    "Legacy ID": "Legacy_ID",
    "State ID": "State_ID",
    "Precinct": "Precinct",
    "Split": "Split",
    "First Name": "First_Name",
    "Middle Name": "Middle_Name",
    "Last Name": "Last_Name",
    "Address 1": "Address_1",
    "Address 2": "Address_2",
    "City": "City",
    "State": "State",
    "Zip": "Zip",
    "Latitude": "Latitude",
    "Longitude": "Longitude",
    "Voter Status": "Voter_Status",
    "Race": "Race",
    "Gender": "Gender",
    "Date of Birth": "Date_of_Birth",
    "Registration Date": "Registration_Date",
    "Phone": "Phone",
    "Email": "Email",
    "Cong Dist": "Congressional_Dist",
    "TN Senate": "Senate",
    "County Commission": "County_Comm",
    "School District": "School_District",
    "Municipality": "Municipality",
}


def compute_age(dob: pd.Series) -> pd.Series:
    today = date.today()
    years = (today - dob.dt.date).apply(lambda x: x.days if pd.notna(x) else pd.NA)
    return (years / 365.2425).apply(lambda x: int(x) if pd.notna(x) else pd.NA)


def classify_column(column_name: str) -> str | None:
    lower = column_name.lower().strip()

    if lower == "voter status":
        return None
    if "presdential preference primary party" in lower or "presidential preference primary party" in lower:
        return "pres_pref_party"
    if "party" in lower:
        if "type" in lower:
            return "type_party"
        return "party"
    if "vote method" in lower or re.search(r"\btype$", lower):
        return "vote_method"
    if re.search(r"\bvote\b", lower):
        return "voted"
    return None


def event_label(column_name: str, category: str) -> str:
    label = column_name.strip()
    if category == "pres_pref_party":
        label = re.sub(
            r"\s+presdential preference primary party$|\s+presidential preference primary party$",
            "",
            label,
            flags=re.IGNORECASE,
        )
    elif category in {"party", "type_party"}:
        label = re.sub(r"\s+party$", "", label, flags=re.IGNORECASE)
    elif category == "vote_method":
        label = re.sub(r"\s+vote method$", "", label, flags=re.IGNORECASE)
        label = re.sub(r"\s+type$", "", label, flags=re.IGNORECASE)
    elif category == "voted":
        label = re.sub(r"\s+vote$", "", label, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", label).strip()


def melt_category(
    source_df: pd.DataFrame,
    id_columns: list[str],
    category_columns: list[str],
    category: str,
    value_col_name: str,
) -> pd.DataFrame:
    if not category_columns:
        return pd.DataFrame(columns=id_columns + ["Election_Event", value_col_name])
    melted = source_df[id_columns + category_columns].melt(
        id_vars=id_columns,
        value_vars=category_columns,
        var_name="Source_Column",
        value_name=value_col_name,
    )
    melted = melted[melted[value_col_name].notna()]
    if melted.empty:
        return pd.DataFrame(columns=id_columns + ["Election_Event", value_col_name])
    melted["Election_Event"] = melted["Source_Column"].apply(lambda c: event_label(c, category))
    return melted[id_columns + ["Election_Event", value_col_name]]


def normalize_party_value(value: object) -> object:
    if pd.isna(value):
        return pd.NA
    text = str(value).strip()
    if not text:
        return pd.NA
    key = text.upper().replace("-", "").replace(" ", "")
    mapping = {
        "DEMOCRATIC": "Democratic",
        "DEM": "Democratic",
        "D": "Democratic",
        "REPUBLICAN": "Republican",
        "REP": "Republican",
        "R": "Republican",
        "UNAFFILIATED": "Unaffiliated",
        "U": "Unaffiliated",
        "NONPARTISAN": "Nonpartisan",
        "X": pd.NA,
    }
    return mapping.get(key, text.title())


def normalize_election_date(event_name: object) -> pd.Timestamp | pd.NaT:
    if pd.isna(event_name):
        return pd.NaT
    text = str(event_name)
    month_pattern = (
        r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
        r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|"
        r"Nov(?:ember)?|Dec(?:ember)?)"
    )

    day_year_match = re.search(rf"(?i)\b({month_pattern}\s+\d{{1,2}},?\s+\d{{4}})\b", text)
    if day_year_match:
        cleaned = re.sub(r"\s+", " ", day_year_match.group(1)).replace(",", "")
        parsed = pd.to_datetime(cleaned, errors="coerce")
        if pd.notna(parsed):
            return parsed.normalize()

    month_year_match = re.search(rf"(?i)\b({month_pattern}\s+\d{{4}})\b", text)
    if month_year_match:
        cleaned = re.sub(r"\s+", " ", month_year_match.group(1))
        parsed = pd.to_datetime(cleaned, errors="coerce")
        if pd.notna(parsed):
            return parsed.normalize().replace(day=1)
    return pd.NaT


def to_event_level_from_excel(path: str) -> pd.DataFrame:
    df = pd.read_excel(path)
    df = df[~(df.get("First Name").isna() & df.get("Last Name").isna())].copy()

    constants = [c for c in CONSTANT_COLUMNS_MAP.keys() if c in df.columns]
    base = df[constants].rename(columns=CONSTANT_COLUMNS_MAP)

    if "VRS_ID" not in base.columns:
        base["VRS_ID"] = (base.index + 1).astype(str)
    else:
        base["VRS_ID"] = base["VRS_ID"].astype(str)

    if "Date_of_Birth" in base.columns:
        dob = pd.to_datetime(base["Date_of_Birth"], errors="coerce")
        base["Date_of_Birth"] = dob
        base["Age"] = compute_age(dob)
    else:
        base["Age"] = pd.NA

    non_constant_columns = [c for c in df.columns if c not in constants]
    categories: dict[str, list[str]] = {
        "party": [],
        "voted": [],
        "vote_method": [],
        "pres_pref_party": [],
        "type_party": [],
    }
    for column in non_constant_columns:
        category = classify_column(column)
        if category:
            categories[category].append(column)

    id_columns = list(base.columns)
    working_df = pd.concat([base, df[non_constant_columns]], axis=1)
    melted_frames = [
        melt_category(working_df, id_columns, categories["party"], "party", "Party_Value"),
        melt_category(working_df, id_columns, categories["voted"], "voted", "Voted_Value"),
        melt_category(working_df, id_columns, categories["vote_method"], "vote_method", "Vote_Method_Value"),
        melt_category(
            working_df,
            id_columns,
            categories["pres_pref_party"],
            "pres_pref_party",
            "Presidential_Pref_Primary_Party_Value",
        ),
        melt_category(working_df, id_columns, categories["type_party"], "type_party", "Type_Party_Value"),
    ]

    non_empty = [frame for frame in melted_frames if not frame.empty]
    if non_empty:
        event_merged = reduce(
            lambda left, right: pd.merge(left, right, on=id_columns + ["Election_Event"], how="outer"),
            non_empty,
        )
        merged = pd.merge(base, event_merged, on=id_columns, how="left")
    else:
        merged = base.copy()

    merged["Party_Value_Clean"] = merged.get("Party_Value", pd.Series(dtype="object")).apply(normalize_party_value)
    merged["Presidential_Pref_Primary_Party_Value_Clean"] = merged.get(
        "Presidential_Pref_Primary_Party_Value",
        pd.Series(dtype="object"),
    ).apply(normalize_party_value)
    merged["Type_Party_Value_Clean"] = merged.get("Type_Party_Value", pd.Series(dtype="object")).apply(
        normalize_party_value
    )
    merged["Party_Any_Clean"] = merged["Party_Value_Clean"].fillna(merged["Presidential_Pref_Primary_Party_Value_Clean"])
    merged["Party_Any_Clean"] = merged["Party_Any_Clean"].fillna(merged["Type_Party_Value_Clean"])
    merged["Election_Date"] = merged.get("Election_Event", pd.Series(dtype="object")).apply(normalize_election_date)
    merged["Voted_Flag"] = merged.get("Voted_Value", pd.Series(dtype="object")).notna().map({True: 1, False: 0})
    return merged


@st.cache_data(show_spinner=False)
def load_data(path: str) -> pd.DataFrame:
    if path.lower().endswith((".xlsx", ".xls")):
        df = to_event_level_from_excel(path)
    else:
        df = pd.read_csv(path, low_memory=False)

    if "VRS_ID" in df.columns:
        df["VRS_ID"] = df["VRS_ID"].astype(str)
    else:
        df["VRS_ID"] = (df.index + 1).astype(str)

    df["Election_Date"] = pd.to_datetime(df.get("Election_Date"), errors="coerce")
    df["Date_of_Birth"] = pd.to_datetime(df.get("Date_of_Birth"), errors="coerce")
    df["Registration_Date"] = pd.to_datetime(df.get("Registration_Date"), errors="coerce")
    df["Voted_Flag"] = pd.to_numeric(df.get("Voted_Flag"), errors="coerce").fillna(0).astype(int)
    df["Age"] = pd.to_numeric(df.get("Age"), errors="coerce")
    return df


def latest_party_by_voter(event_df: pd.DataFrame) -> pd.Series:
    if "Party_Any_Clean" not in event_df.columns:
        return pd.Series(dtype="object")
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
    for col, default in {"Precinct": "Unknown", "Gender": "Unknown"}.items():
        if col not in voters.columns:
            voters[col] = default
    return voters


def main() -> None:
    st.set_page_config(page_title="Voter Roll Dashboard", layout="wide")
    st.title("Voter Roll Dashboard")
    st.caption("Example app using the full event-level voter dataset for filtering, targeting, and mapping.")

    df = load_data(DATA_PATH)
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
        "Municipality",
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
    if "Latitude" in filtered_voters.columns and "Longitude" in filtered_voters.columns:
        map_df = filtered_voters.copy()
        map_df["Latitude"] = pd.to_numeric(map_df["Latitude"], errors="coerce")
        map_df["Longitude"] = pd.to_numeric(map_df["Longitude"], errors="coerce")
        map_df = map_df.dropna(subset=["Latitude", "Longitude"])
    else:
        map_df = pd.DataFrame()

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
