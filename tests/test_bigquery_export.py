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


def test_job_project_is_the_billing_project_or_else_the_project_of_the_dataset():
    assert bq.job_project("client-project.searchconsole") == "client-project"
    assert bq.job_project("client-project.searchconsole", "  ") == "client-project"
    assert bq.job_project("client-project.searchconsole", " my-project ") == "my-project"
    with pytest.raises(ValueError):
        bq.job_project("client-project.searchconsole", "my-project/queries")


class _Reply:
    def __init__(self, status, payload):
        self.status_code, self.ok, self._payload, self.text = status, status < 400, payload, str(payload)

    def json(self):
        return self._payload


def test_the_job_runs_in_the_billing_project_and_reads_the_client_dataset(monkeypatch, tmp_path):
    calls = []

    def request(method, url, json=None, params=None, **_):
        calls.append((method, url, json))
        if json and json.get("dryRun"):
            return _Reply(200, {"totalBytesProcessed": "2048"})
        return _Reply(200, {
            "jobComplete": True,
            "jobReference": {"projectId": "my-project", "jobId": "job_1", "location": "EU"},
            "schema": {"fields": [{"name": "query"}, {"name": "total_clicks"}]},
            "rows": [{"f": [{"v": "acme login"}, {"v": "12"}]}],
        })

    monkeypatch.setattr(bq.requests, "request", request)
    sql = bq.build_sql("client-project.searchconsole", date(2025, 1, 6), date(2025, 3, 9))
    project = bq.job_project("client-project.searchconsole", "my-project")
    path = tmp_path / "out.csv"

    assert bq.bytes_scanned(sql, project, "token") == 2048
    assert bq.run_to_csv(sql, project, "token", path) == 1

    assert [url for _, url, _ in calls] == [f"{bq.API}/my-project/queries"] * 2
    assert all("`client-project.searchconsole.searchdata_site_impression`" in body["query"] for _, _, body in calls)
    assert path.read_text(encoding="utf-8").splitlines() == ["query,total_clicks", "acme login,12"]


def test_missing_right_to_run_queries_points_to_the_billing_project(monkeypatch):
    denied = {"error": {"message": "Access Denied: Project client-project: User does not have "
                                   "bigquery.jobs.create permission in project client-project."}}
    monkeypatch.setattr(bq.requests, "request", lambda *a, **k: _Reply(403, denied))
    with pytest.raises(RuntimeError, match="Fill in a billing project"):
        bq.bytes_scanned("SELECT 1", "client-project", "token")

    other = {"error": {"message": "Access Denied: Table client-project:searchconsole.x: no permission"}}
    monkeypatch.setattr(bq.requests, "request", lambda *a, **k: _Reply(403, other))
    with pytest.raises(RuntimeError) as err:
        bq.bytes_scanned("SELECT 1", "my-project", "token")
    assert "billing project" not in str(err.value)
