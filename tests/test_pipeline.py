import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import duckdb
import numpy as np
import pandas as pd
import pytest
from train_and_evaluate import clean_housing_data, parse_total_sqft


def test_parse_total_sqft_range_bug_fixed():
    # '2100 - 2850' must average to 2475.0 (not 3525.0)
    assert parse_total_sqft("2100 - 2850") == pytest.approx(2475.0)
    assert parse_total_sqft("1250") == pytest.approx(1250.0)
    assert np.isnan(parse_total_sqft("34.46Sq. Meter"))


def test_clean_housing_data_enforces_domain_rules():
    sample = pd.DataFrame(
        {
            "location": ["Whitefield"] * 12 + ["TinyTown"],
            "size": ["2 BHK"] * 12 + ["3 BHK"],
            "total_sqft": ["1200"] * 11 + ["400", "1500"],  # 400 / 2 = 200 < 300 threshold
            "bath": [2] * 13,
            "price": [75.0] * 11 + [30.0, 90.0],
        }
    )
    cleaned = clean_housing_data(sample)
    # Row with 200 sq ft/BHK must be removed; rare locality grouped to 'other'
    assert (cleaned["total_sqft"] / cleaned["bhk"] >= 300).all()
    assert "other" in set(cleaned["location"])


def test_duckdb_sql_contract():
    df = pd.DataFrame(
        {
            "location": ["Indiranagar", "Indiranagar", "Whitefield"],
            "bhk": [2, 3, 2],
            "bath": [2, 3, 2],
            "total_sqft": [1100.0, 1650.0, 1200.0],
            "price": [110.0, 185.0, 82.0],
            "price_per_sqft": [10000.0, 11212.12, 6833.33],
        }
    )
    con = duckdb.connect(":memory:")
    con.register("housing", df)
    out = con.execute(
        "SELECT location, COUNT(*) AS cnt FROM housing GROUP BY location ORDER BY cnt DESC"
    ).df()
    assert out.iloc[0]["location"] == "Indiranagar"
    assert int(out.iloc[0]["cnt"]) == 2