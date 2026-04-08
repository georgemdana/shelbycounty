from __future__ import annotations

from datetime import date
from functools import reduce
from pathlib import Path
import re

import pandas as pd


_DIR = Path(__file__).parent

INPUT_FILE = _DIR / "Collierville Voter Roll Feb 1, 2026.xlsx"
OUTPUT_FILE = _DIR / "collierville_voter_roll_optimized.csv"
ANALYTICS_OUTPUT_FILE = _DIR / "data" / "collierville_voter_roll_event_level.csv.gz"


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
    month_year_col_name: str,
    value_col_name: str,
) -> pd.DataFrame:
    if not category_columns:
        return pd.DataFrame(columns=id_columns + ["Election_Event", month_year_col_name, value_col_name])

    melted = source_df[id_columns + category_columns].melt(
        id_vars=id_columns,
        value_vars=category_columns,
        var_name="Source_Column",
        value_name=value_col_name,
    )
    melted = melted[melted[value_col_name].notna()]
    if melted.empty:
        return pd.DataFrame(columns=id_columns + ["Election_Event", month_year_col_name, value_col_name])

    melted["Election_Event"] = melted["Source_Column"].apply(lambda c: event_label(c, category))
    melted[month_year_col_name] = melted["Election_Event"]
    return melted[id_columns + ["Election_Event", month_year_col_name, value_col_name]]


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
        # "X" means a vote mark in some source columns, not a party.
        "X": pd.NA,
    }
    return mapping.get(key, text.title())


def normalize_vote_method(value: object) -> object:
    if pd.isna(value):
        return pd.NA

    text = str(value).strip()
    if not text:
        return pd.NA

    key = text.upper().replace("-", "").replace(" ", "")
    mapping = {
        "EARLY": "Early",
        "MACHINE": "Machine",
        "ELECTIONDAY": "Election Day",
        "MAILIN": "Mail In",
        "MAIL": "Mail",
        "PROVISIONAL": "Provisional",
        "AB2": "Absentee",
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
            # Month-year events are normalized to first day of month.
            return parsed.normalize().replace(day=1)

    return pd.NaT


def build_event_level_output(merged: pd.DataFrame) -> pd.DataFrame:
    event_df = merged.copy()

    event_df["Party_Value_Clean"] = event_df["Party_Value"].apply(normalize_party_value)
    event_df["Presidential_Pref_Primary_Party_Value_Clean"] = event_df[
        "Presidential_Pref_Primary_Party_Value"
    ].apply(normalize_party_value)
    event_df["Type_Party_Value_Clean"] = event_df["Type_Party_Value"].apply(normalize_party_value)
    event_df["Vote_Method_Value_Clean"] = event_df["Vote_Method_Value"].apply(normalize_vote_method)

    event_df["Party_Any_Clean"] = event_df["Party_Value_Clean"]
    event_df["Party_Any_Clean"] = event_df["Party_Any_Clean"].fillna(
        event_df["Presidential_Pref_Primary_Party_Value_Clean"]
    )
    event_df["Party_Any_Clean"] = event_df["Party_Any_Clean"].fillna(event_df["Type_Party_Value_Clean"])

    event_df["Election_Date"] = event_df["Election_Event"].apply(normalize_election_date)
    event_df["Election_Year"] = event_df["Election_Date"].dt.year.astype("Int64")
    event_df["Election_Month"] = event_df["Election_Date"].dt.month.astype("Int64")

    event_df["Voted_Flag"] = event_df["Voted_Value"].notna()
    event_df["Voted_Flag"] = event_df["Voted_Flag"].map({True: 1, False: 0})

    event_columns = [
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
        "Election_Event",
        "Election_Date",
        "Election_Year",
        "Election_Month",
        "Voted_Flag",
        "Voted_Value",
        "Party_Value",
        "Party_Value_Clean",
        "Presidential_Pref_Primary_Party_Value",
        "Presidential_Pref_Primary_Party_Value_Clean",
        "Type_Party_Value",
        "Type_Party_Value_Clean",
        "Party_Any_Clean",
        "Vote_Method_Value",
        "Vote_Method_Value_Clean",
    ]
    for column in event_columns:
        if column not in event_df.columns:
            event_df[column] = pd.NA

    event_df = event_df[event_columns].sort_values(
        ["Last_Name", "First_Name", "Election_Date", "Election_Event"],
        na_position="last",
    )

    return event_df


def main() -> None:
    df = pd.read_excel(INPUT_FILE)

    # Keep only rows that look like voter records.
    df = df[~(df["VRS ID"].isna() & df["First Name"].isna() & df["Last Name"].isna())].copy()

    # Build base constant table and standardize requested output names.
    constants = [c for c in CONSTANT_COLUMNS_MAP.keys() if c in df.columns]
    base = df[constants].rename(columns=CONSTANT_COLUMNS_MAP)

    # Age based on Date_of_Birth as of today.
    base["Age"] = pd.NA
    if "Date_of_Birth" in base.columns:
        dob = pd.to_datetime(base["Date_of_Birth"], errors="coerce")
        base["Age"] = compute_age(dob)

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
        melt_category(
            source_df=working_df,
            id_columns=id_columns,
            category_columns=categories["party"],
            category="party",
            month_year_col_name="Month_Year_Party",
            value_col_name="Party_Value",
        ),
        melt_category(
            source_df=working_df,
            id_columns=id_columns,
            category_columns=categories["voted"],
            category="voted",
            month_year_col_name="Month_Year_Voted",
            value_col_name="Voted_Value",
        ),
        melt_category(
            source_df=working_df,
            id_columns=id_columns,
            category_columns=categories["vote_method"],
            category="vote_method",
            month_year_col_name="Month_Year_Vote_Method",
            value_col_name="Vote_Method_Value",
        ),
        melt_category(
            source_df=working_df,
            id_columns=id_columns,
            category_columns=categories["pres_pref_party"],
            category="pres_pref_party",
            month_year_col_name="Month_Year_Presidential_Pref_Primary_Party",
            value_col_name="Presidential_Pref_Primary_Party_Value",
        ),
        melt_category(
            source_df=working_df,
            id_columns=id_columns,
            category_columns=categories["type_party"],
            category="type_party",
            month_year_col_name="Month_Year_Type_Party",
            value_col_name="Type_Party_Value",
        ),
    ]

    non_empty = [frame for frame in melted_frames if not frame.empty]
    if non_empty:
        event_merged = reduce(
            lambda left, right: pd.merge(left, right, on=id_columns + ["Election_Event"], how="outer"),
            non_empty,
        )
        # Preserve full voter universe even when a voter has no non-null event history.
        merged = pd.merge(base, event_merged, on=id_columns, how="left")
    else:
        merged = base.copy()

    ordered_columns = [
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
        "Election_Event",
        "Month_Year_Party",
        "Party_Value",
        "Month_Year_Voted",
        "Voted_Value",
        "Month_Year_Vote_Method",
        "Vote_Method_Value",
        "Month_Year_Presidential_Pref_Primary_Party",
        "Presidential_Pref_Primary_Party_Value",
        "Month_Year_Type_Party",
        "Type_Party_Value",
    ]

    for column in ordered_columns:
        if column not in merged.columns:
            merged[column] = pd.NA

    merged = merged[ordered_columns].sort_values(["Last_Name", "First_Name", "Election_Event"], na_position="last")

    merged.to_csv(OUTPUT_FILE, index=False)
    event_level = build_event_level_output(merged)
    ANALYTICS_OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    event_level.to_csv(ANALYTICS_OUTPUT_FILE, index=False, compression="gzip")

    print(f"Output written: {OUTPUT_FILE}")
    print(f"Rows: {len(merged):,}")
    print(f"Columns: {len(merged.columns)}")
    print(f"Event output written: {ANALYTICS_OUTPUT_FILE}")
    print(f"Event rows: {len(event_level):,}")
    print(f"Event columns: {len(event_level.columns)}")


if __name__ == "__main__":
    main()
