import re
from datetime import date

import pytest

from dist import bigquery_export as bq


def test_whole_weeks_stretches_to_monday_and_cuts_to_sunday():
    # Wednesday 2025-01-08 -> Monday 2025-01-06; Friday 2025-03-14 -> Sunday 2025-03-09
    assert bq.whole_weeks(date(2025, 1, 8), date(2025, 3, 14)) == (date(2025, 1, 6), date(2025, 3, 9))
    assert bq.whole_weeks(date(2025, 1, 6), date(2025, 1, 12)) == (date(2025, 1, 6), date(2025, 1, 12))
    with pytest.raises(ValueError):
        bq.whole_weeks(date(2025, 1, 7), date(2025, 1, 10))


def test_default_period_is_52_whole_weeks():
    start, end = bq.default_period(date(2026, 12, 8))
    assert (start.weekday(), end.weekday()) == (0, 6)
    assert (end - start).days == 52 * 7 - 1
    assert end <= date(2026, 12, 5)


def test_parse_date_accepts_iso_and_dutch_order():
    assert bq.parse_date("2025-01-06") == bq.parse_date("06-01-2025") == date(2025, 1, 6)
    with pytest.raises(ValueError):
        bq.parse_date("januari")


def test_brand_regex_matches_spacing_variants():
    pattern = re.compile(bq.brand_regex(["centraal beheer", "cb", "acme.com"]))
    for query in ("centraal beheer inloggen", "centraalbeheer", "centraal-beheer", "cb app", "acme.com"):
        assert pattern.search(query)
    assert not pattern.search("acmexcom")


def test_build_sql_with_brand_and_countries():
    sql = bq.build_sql("my-project.searchconsole", date(2025, 1, 6), date(2025, 3, 9), ["acme", "amce"], ["nld", "bra"])
    assert "FROM `my-project.searchconsole.searchdata_site_impression`" in sql
    assert "data_date BETWEEN '2025-01-06' AND '2025-03-09'" in sql
    assert "REGEXP_CONTAINS(query, r'acme|amce')" in sql
    assert "AS clicks_nl," in sql and "AS clicks_bra," in sql
    assert "country IN ('nld', 'bra')" in sql


def test_build_sql_without_brand_or_countries_fetches_everything():
    sql = bq.build_sql("my-project.searchconsole", date(2025, 1, 6), date(2025, 3, 9))
    assert "REGEXP_CONTAINS" not in sql and "country" not in sql
    for column in ("query", "week", "total_clicks", "total_impressions", "avg_position"):
        assert column in sql


def test_build_sql_rejects_bad_input():
    with pytest.raises(ValueError):
        bq.build_sql("searchconsole", date(2025, 1, 6), date(2025, 3, 9))
    with pytest.raises(ValueError):
        bq.build_sql("my-project.searchconsole", date(2025, 1, 6), date(2025, 3, 9), countries=["nl"])
    assert 'r"l\'oreal"' in bq.build_sql("p.d", date(2025, 1, 6), date(2025, 3, 9), ["l'oreal"])


def test_output_name():
    assert bq.output_name(date(2025, 1, 6), date(2025, 3, 9), ["centraal beheer"]) == (
        "branded-queries-centraal-beheer_2025-01-06_2025-03-09.csv")
    assert bq.output_name(date(2025, 1, 6), date(2025, 3, 9)) == "queries_2025-01-06_2025-03-09.csv"
