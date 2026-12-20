"""Extended validation tests for the Karachi Housing Finder take-home exercise."""

import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

APP_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(APP_DIR))

from housing_service import (
    AREA_MAP,
    MATCH_FEATURE_COLS,
    find_similar_homes,
    query_all_listings,
    query_area_summary,
    query_empty_areas,
    run_housing_etl,
)

RAW_DIR = APP_DIR / "data" / "raw"


@pytest.fixture()
def areas_df() -> pd.DataFrame:
    return pd.read_csv(RAW_DIR / "areas.csv")


@pytest.fixture()
def raw_listings_df() -> pd.DataFrame:
    return pd.read_csv(RAW_DIR / "listings_raw.csv")


@pytest.fixture()
def cleaned_db(tmp_path: Path, areas_df: pd.DataFrame, raw_listings_df: pd.DataFrame):
    db_path = tmp_path / "karachi_housing.db"
    clean_df, report = run_housing_etl(areas_df, raw_listings_df, db_path)
    return db_path, clean_df, report


def test_etl_report_and_clean_frame_details(
    tmp_path: Path, areas_df: pd.DataFrame, raw_listings_df: pd.DataFrame
) -> None:
    original_raw = raw_listings_df.copy(deep=True)
    original_areas = areas_df.copy(deep=True)
    db_path = tmp_path / "nested" / "karachi_housing.db"

    clean_df, report = run_housing_etl(areas_df, raw_listings_df, db_path)

    assert report == {
        "raw_listings": 23,
        "duplicates_removed": 1,
        "negative_prices_dropped": 1,
        "outlier_prices_dropped": 1,
        "missing_year_built_kept": 4,
        "clean_listings": 20,
    }
    assert list(clean_df.columns) == [
        "listing_id",
        "title",
        "area_id",
        "area_name",
        "bedrooms",
        "baths",
        "sqft",
        "price_crore",
        "year_built",
    ]
    assert clean_df["listing_id"].is_unique
    assert clean_df["listing_id"].nunique() == 20
    assert "H121" not in set(clean_df["listing_id"])
    assert "H122" not in set(clean_df["listing_id"])
    assert (clean_df["price_crore"] > 0).all()
    assert clean_df["price_crore"].max() < 20.0
    assert clean_df["area_id"].notna().all()
    assert set(clean_df["area_name"]) == set(AREA_MAP.values()) - {"Bahria Town"}
    assert set(clean_df.loc[clean_df["year_built"].isna(), "listing_id"]) == {
        "H104",
        "H108",
        "H112",
        "H120",
    }

    # Inputs must remain untouched.
    pd.testing.assert_frame_equal(areas_df, original_areas)
    pd.testing.assert_frame_equal(raw_listings_df, original_raw)

    report_file = tmp_path / "nested" / "quality_report.json"
    assert report_file.exists()
    assert json.loads(report_file.read_text(encoding="utf-8")) == report

    with sqlite3.connect(db_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM areas").fetchone()[0] == 6
        assert conn.execute("SELECT COUNT(*) FROM listings").fetchone()[0] == 20


def test_etl_is_idempotent_in_sqlite(
    cleaned_db, areas_df: pd.DataFrame, raw_listings_df: pd.DataFrame
) -> None:
    db_path, _, _ = cleaned_db
    clean_again, report_again = run_housing_etl(areas_df, raw_listings_df, db_path)

    assert len(clean_again) == 20
    assert report_again["clean_listings"] == 20
    with sqlite3.connect(db_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM areas").fetchone()[0] == 6
        assert conn.execute("SELECT COUNT(*) FROM listings").fetchone()[0] == 20


def test_query_all_listings_joins_zones(cleaned_db) -> None:
    db_path, _, _ = cleaned_db
    result = query_all_listings(db_path)

    assert len(result) == 20
    assert list(result.columns) == [
        "listing_id",
        "title",
        "area_name",
        "zone",
        "bedrooms",
        "baths",
        "sqft",
        "price_crore",
        "year_built",
    ]
    assert result["listing_id"].tolist() == sorted(result["listing_id"].tolist())
    assert result["zone"].notna().all()
    h101 = result.loc[result["listing_id"] == "H101"].iloc[0]
    assert h101["area_name"] == "DHA Phase 6"
    assert h101["zone"] == "South"
    assert "Bahria Town" not in set(result["area_name"])


def test_query_area_summary_uses_having_and_order(cleaned_db) -> None:
    db_path, _, _ = cleaned_db

    summary = query_area_summary(db_path, min_listings=4)
    assert len(summary) == 5
    assert list(summary.columns) == [
        "area_name",
        "zone",
        "listing_count",
        "avg_price_crore",
        "avg_sqft",
    ]
    assert (summary["listing_count"] == 4).all()
    assert summary["avg_price_crore"].tolist() == sorted(
        summary["avg_price_crore"].tolist(), reverse=True
    )
    assert set(summary["area_name"]) == {
        "DHA Phase 6",
        "Clifton",
        "PECHS",
        "Gulshan-e-Iqbal",
        "North Nazimabad",
    }
    assert len(query_area_summary(db_path, min_listings=5)) == 0
    assert len(query_area_summary(db_path)) == 5


def test_query_empty_areas_returns_bahria_town(cleaned_db) -> None:
    db_path, _, _ = cleaned_db
    empty = query_empty_areas(db_path)

    assert empty["area_name"].tolist() == ["Bahria Town"]
    assert empty.iloc[0]["zone"] == "Malir"
    assert empty.iloc[0]["area_id"] == "A06"


def test_find_similar_homes_ranking_and_limits(cleaned_db) -> None:
    db_path, _, _ = cleaned_db
    listings = query_all_listings(db_path)
    before = listings.copy(deep=True)

    matches = find_similar_homes(
        listings,
        target_bedrooms=3,
        target_sqft=1800,
        target_price_crore=3.8,
        top_n=3,
    )

    assert len(matches) == 3
    assert matches["match_pct"].is_monotonic_decreasing
    assert matches["match_pct"].between(0.0, 100.0).all()
    assert matches["match_pct"].iloc[0] >= 95.0
    assert set(matches["listing_id"].head(2)) == {"H108", "H109"}
    assert all(col in matches.columns for col in MATCH_FEATURE_COLS)
    pd.testing.assert_frame_equal(listings, before)

    exact = find_similar_homes(
        listings,
        target_bedrooms=3,
        target_sqft=1800,
        target_price_crore=3.6,
        top_n=20,
    )
    assert len(exact) == 20
    assert exact.iloc[0]["listing_id"] == "H109"
    assert exact.iloc[0]["match_pct"] == 100.0


def test_find_similar_homes_handles_zero_span_and_empty() -> None:
    same = pd.DataFrame(
        {
            "listing_id": ["X1", "X2"],
            "title": ["A", "B"],
            "area_name": ["Clifton", "Clifton"],
            "zone": ["South", "South"],
            "bedrooms": [3, 3],
            "baths": [3, 3],
            "sqft": [1800, 1800],
            "price_crore": [3.5, 3.5],
            "year_built": [2020, 2021],
        }
    )
    matches = find_similar_homes(same, 3, 1800, 3.5, top_n=2)
    assert len(matches) == 2
    assert np.allclose(matches["match_pct"].to_numpy(), [100.0, 100.0])

    empty = same.iloc[0:0].copy()
    empty_result = find_similar_homes(empty, 3, 1800, 3.5)
    assert empty_result.empty
    assert "match_pct" in empty_result.columns


def test_app_task4_charts_and_captions_exist() -> None:
    source = (APP_DIR / "app.py").read_text(encoding="utf-8")
    compile(source, str(APP_DIR / "app.py"), "exec")

    assert source.count("st.info(") >= 3
    assert source.count("**How to read:**") >= 3
    assert 'title="Neighborhood"' in source or 'legend(title="Neighborhood"' in source
    assert "median_by_area" in source
    assert "median_by_bed" in source
    assert "sns.scatterplot" in source
