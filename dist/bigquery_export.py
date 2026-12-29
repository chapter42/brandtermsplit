"""Fetch queries per week from the Search Console bulk export in BigQuery and save them as a CSV for the app.

Run it locally:  python dist/bigquery_export.py

It asks for the dataset, the period, the brand (optional) and the countries (optional), prints the query,
shows how much data it scans (a free dry run) and writes the result next to this file. The CSV loads in the
app as is: query, week, total_clicks, total_impressions, avg_position and clicks_<market> per country.

Needs `requests` (in requirements.txt) and the gcloud CLI, logged in (`gcloud auth login`). The query job runs
in the project of the dataset, unless you name a billing project: a project where your account may run queries.
Use that for a client dataset you may only read. Without gcloud it only prints the query: run that in the
BigQuery console and save the result as CSV.
"""

import csv
import re
import shutil
import subprocess
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

import requests

API = "https://bigquery.googleapis.com/bigquery/v2/projects"
PAGE_ROWS = 50_000
# Search Console uses three-letter country codes; the app's market columns use the short ones.
MARKET_NAMES = {"nld": "nl", "bel": "be", "deu": "de", "fra": "fr", "gbr": "uk", "usa": "us", "esp": "es",
                "ita": "it", "aut": "at", "che": "ch", "lux": "lu", "dnk": "dk", "swe": "se", "nor": "no",
                "pol": "pl", "prt": "pt", "irl": "ie"}


NO_JOB_RIGHTS = (" Your account may not run queries in this project. Fill in a billing project: a project "
                 "of your own where you may run queries. Reading the dataset is enough on the client side.")


def parse_date(text: str) -> date:
    """2025-01-06 or 06-01-2025."""
    for fmt in ("%Y-%m-%d", "%d-%m-%Y"):
        try:
            return datetime.strptime(text.strip(), fmt).date()
        except ValueError:
            continue
    raise ValueError(f"Not a date: {text!r}. Use YYYY-MM-DD.")


def whole_weeks(start: date, end: date) -> tuple[date, date]:
    """Stretch the start back to its Monday and cut the end to the last Sunday, so every week is complete."""
    start = start - timedelta(days=start.weekday())
    end = end - timedelta(days=(end.weekday() + 1) % 7)
    if end < start:
        raise ValueError("The period holds no complete week (Monday to Sunday).")
    return start, end


def default_period(today: date) -> tuple[date, date]:
    """The last 52 complete weeks; the export runs about two days behind."""
    end = today - timedelta(days=3)
    end = end - timedelta(days=(end.weekday() + 1) % 7)
    return end - timedelta(days=52 * 7 - 1), end


def split_list(text: str) -> list[str]:
    return [part.strip().lower() for part in text.split(",") if part.strip()]


def brand_regex(brands: list[str]) -> str:
    """Loose match on any brand term; a space also matches glued, dotted or hyphenated. The app does the exact split."""
    return "|".join(re.escape(b).replace(r"\ ", r"[\s.\-]*") for b in brands)


def _raw_string(text: str) -> str:
    if "'" not in text:
        return f"r'{text}'"
    if '"' not in text:
        return f'r"{text}"'
    raise ValueError("A brand name can't hold both ' and \".")


def build_sql(dataset: str, start: date, end: date, brands: list[str] | None = None,
              countries: list[str] | None = None) -> str:
    """BigQuery Standard SQL: one row per query per week (the Monday) from ``project.dataset``."""
    if not re.fullmatch(r"[A-Za-z0-9_\-]+\.[A-Za-z0-9_]+", dataset):
        raise ValueError(f"Dataset must look like project.dataset, got {dataset!r}.")
    countries = countries or []
    for code in countries:
        if not re.fullmatch(r"[a-z]{3}", code):
            raise ValueError(f"Country must be a three-letter code like nld, got {code!r}.")
    select = ["  query,", "  DATE_TRUNC(data_date, ISOWEEK) AS week,"]
    select += [f"  SUM(IF(country = '{c}', clicks, 0)) AS clicks_{MARKET_NAMES.get(c, c)}," for c in countries]
    where = [
        f"WHERE data_date BETWEEN '{start.isoformat()}' AND '{end.isoformat()}'",
        "  AND search_type = 'WEB'",
        "  AND NOT is_anonymized_query",
    ]
    if countries:
        where.append("  AND country IN (" + ", ".join(f"'{c}'" for c in countries) + ")")
    if brands:
        where.append(f"  AND REGEXP_CONTAINS(query, {_raw_string(brand_regex(brands))})")
    return "\n".join([
        "SELECT",
        *select,
        "  SUM(clicks) AS total_clicks,",
        "  SUM(impressions) AS total_impressions,",
        "  -- sum_top_position is zero-based",
        "  ROUND(SAFE_DIVIDE(SUM(sum_top_position), SUM(impressions)) + 1, 2) AS avg_position",
        f"FROM `{dataset}.searchdata_site_impression`",
        *where,
        "GROUP BY query, week",
    ])


def job_project(dataset: str, billing: str = "") -> str:
    """The project that runs and pays for the query job: ``billing``, or else the project of the dataset.

    Reading a dataset and running a query are separate rights. On a client dataset with read access only,
    the job has to run in a project where the account may create jobs.
    """
    project = billing.strip() or dataset.split(".")[0]
    if not re.fullmatch(r"[A-Za-z0-9_\-]+", project):
        raise ValueError(f"Billing project must be a project ID like my-project, got {project!r}.")
    return project


def output_name(start: date, end: date, brands: list[str] | None = None) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", brands[0]).strip("-") if brands else ""
    return f"{'branded-queries-' + slug if slug else 'queries'}_{start.isoformat()}_{end.isoformat()}.csv"


def _call(url: str, token: str, body: dict | None = None, params: dict | None = None) -> dict:
    try:
        response = requests.request("POST" if body is not None else "GET", url, json=body, params=params,
                                    headers={"Authorization": f"Bearer {token}"}, timeout=120)
    except requests.RequestException as err:
        raise RuntimeError(f"Could not reach BigQuery: {err}") from None
    if not response.ok:
        try:
            detail = response.json()["error"]["message"]
        except (ValueError, KeyError, TypeError):
            detail = response.text
        hint = NO_JOB_RIGHTS if response.status_code == 403 and "bigquery.jobs.create" in str(detail) else ""
        raise RuntimeError(f"BigQuery refused the request ({response.status_code}): {detail}{hint}")
    return response.json()


def bytes_scanned(sql: str, project: str, token: str) -> int:
    """A dry run: free, nothing is fetched."""
    reply = _call(f"{API}/{project}/queries", token, {"query": sql, "useLegacySql": False, "dryRun": True})
    return int(reply.get("totalBytesProcessed", 0))


def run_to_csv(sql: str, project: str, token: str, path: Path) -> int:
    """Run the query and write every row to ``path``. Returns the number of rows."""
    reply = _call(f"{API}/{project}/queries", token,
                  {"query": sql, "useLegacySql": False, "maxResults": PAGE_ROWS, "timeoutMs": 60_000})
    job = reply["jobReference"]
    params = {"maxResults": PAGE_ROWS, "timeoutMs": 60_000}
    if job.get("location"):
        params["location"] = job["location"]
    rows = 0
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer, header_done = csv.writer(fh), False
        while True:
            if reply.get("jobComplete"):
                if not header_done:
                    writer.writerow(field["name"] for field in reply["schema"]["fields"])
                    header_done = True
                for row in reply.get("rows", []):
                    writer.writerow("" if cell["v"] is None else cell["v"] for cell in row["f"])
                rows += len(reply.get("rows", []))
                print(f"\r  {rows:,} rows", end="", flush=True)
                if not reply.get("pageToken"):
                    break
                params["pageToken"] = reply["pageToken"]
            reply = _call(f"{API}/{job['projectId']}/queries/{job['jobId']}", token, params=params)
    print()
    return rows


def _gcloud(*args: str) -> str:
    done = subprocess.run(["gcloud", *args], capture_output=True, text=True)
    if done.returncode != 0:
        raise RuntimeError(done.stderr.strip() or f"gcloud {' '.join(args)} failed")
    return done.stdout.strip()


def _ask(question: str, default: str = "") -> str:
    answer = input(f"{question}{f' [{default}]' if default else ''}: ").strip()
    return answer or default


def _size(n: int) -> str:
    for unit in ("bytes", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.0f} {unit}" if unit == "bytes" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


def main() -> int:
    has_gcloud = shutil.which("gcloud") is not None
    project = ""
    if has_gcloud:
        try:
            project = _gcloud("config", "get-value", "project")
        except RuntimeError:
            pass
    first, last = default_period(date.today())

    print("Search Console bulk export -> CSV for the app. Enter keeps the value in [brackets].\n")
    try:
        dataset = _ask("BigQuery dataset (project.dataset)", f"{project}.searchconsole" if project else "")
        start, end = whole_weeks(parse_date(_ask("From", first.isoformat())), parse_date(_ask("To", last.isoformat())))
        brands = split_list(_ask("Brand name plus typos or variants, comma separated (empty = all queries)"))
        countries = split_list(_ask("Countries as three-letter codes, e.g. nld,bel (empty = all countries)"))
        sql = build_sql(dataset, start, end, brands, countries)
        project = job_project(dataset, _ask("Billing project, where the query runs (empty = the project of the dataset)")
                              if has_gcloud else "")
    except ValueError as err:
        print(f"\n{err}")
        return 1

    print(f"\nWhole weeks: {start.isoformat()} (Monday) to {end.isoformat()} (Sunday).\n\n{sql};\n")
    if not has_gcloud:
        print("gcloud not found. Run the query above in the BigQuery console and save the result as CSV.")
        return 0

    path = Path(__file__).resolve().parent / output_name(start, end, brands)
    try:
        token = _gcloud("auth", "print-access-token")
        print(f"This query scans {_size(bytes_scanned(sql, project, token))}. It runs in project {project}.")
        if _ask("Run it? (y/n)", "y").lower() not in ("y", "yes", "j", "ja"):
            return 0
        rows = run_to_csv(sql, project, token, path)
    except RuntimeError as err:
        print(f"\n{err}")
        return 1
    print(f"Saved {rows:,} rows to {path}")
    if rows == 0:
        print("No rows: check the brand, the countries and whether the export already ran in this period.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
