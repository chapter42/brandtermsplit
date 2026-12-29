# BUILDLOG

## 2026-10-03

**Built**
- `analysis.py`: CSV loader with column and market detection, brand regex with TLD/typo variants,
  brand/modifier/noise split, modifier position, market tag, rule-based themes, n-gram tables,
  head-term clustering, TF-IDF + k-means clustering, Pareto, co-occurrence, word context,
  CTR opportunities, near-brand tokens.
- `app.py`: Streamlit UI with 10 tabs (plotly charts, Dutch number formatting).
- Tests (21) in `tests/test_analysis.py`, ruff config in `pyproject.toml`.

**Broke / fixed**
- The practice set was filtered on a brand substring: 66% of queries were noise (other words containing it).
  Fixed with whole-word brand matching; noise is a separate, optional layer.
- `<brand> be` was swallowed as a brand variant; `nl`/`be` now only count as TLD with a dot or dash.
- Leftovers like `.vom`, `/sdd` after the brand: TLD typo list plus leading-punctuation cleanup.
- Co-occurrence matrix crashed on a read-only array and on duplicate index names.
- Head-term clustering let a unigram beat a dominant bigram; dominant bigrams now win.
- Brand is no longer hardcoded (public repo): the user enters it, defaults are empty.

**Round 2 (same day)**
- Sidebar focus filter: "Alleen product-zoektermen" switches off all service themes and pure brand;
  "Thema's uitsluiten" removes individual themes. A caption under the KPIs shows the share of the selection.
- Click-to-table: treemap/sunburst/icicle blocks, n-gram bars and bubbles, cluster bubbles, the semantic
  map (lasso/box) and table rows all feed a shared selection table (queries + top words).
- Sankeys are not clickable in Streamlit (plotly click events only come through for treemap/scatter-like
  traces), so they get filter dropdowns that narrow both the flow and the table.
- AppTest quirk: changing a widget's options between reruns in one AppTest session raises a KeyError;
  test scenarios each in a fresh AppTest.

**Round 3 (same day)**
- Removed the market comparison tab (not useful enough).
- New tab "CTR-afwijking": `an.ctr_deviation` compares each query with the median CTR of its group;
  group bar (vs. overall median), box plots of the spread, outliers below/above with click delta.
- New tab "Vertoningen vs klikken": log-log scatter with iso-CTR lines (0,5–20%) and the median line,
  colour = pp vs. median, selective labels, click/box/lasso selection drives the table + underlying queries.
- Kansen tab got an explanation of the method, how to read it and its limits (no position, overlapping n-grams).

**Round 4 (same day)**
- Tested a default GSC interface export (English headers, 1.000 rows): loads fine.
- Multi-word brands: a space in the brand now also matches glued/hyphenated (centraal beheer ->
  centraalbeheer, centraal-beheer); subdomains in front of the brand are allowed; trailing
  punctuation is stripped from modifiers. Near-brand candidates also search the glued form.

**Round 5 (same day)**
- Decided with Roy what counts as brand: typos are matched automatically (fuzzy, edit distance scaled
  to brand length, off below 5 characters), part of a multi-word brand counts when CTR >= threshold
  (default 20%), a parent brand (Achmea) stays a normal modifier.
- `split_brand` now matches in stages (exact -> manual list -> fuzzy -> part by CTR) and records
  `match_method`; the Ruis tab shows a breakdown per method plus review lists.
- GSC interface export (centraal beheer): noise from 55k to ~3k clicks.

**Round 6 (same day)**
- Loader: separator and encoding sniffing, all columns read as text (pandas read Dutch "1.200" as 1.2),
  more column aliases incl. the Dutch GSC export, manual column mapping in the sidebar.
- Small files broke three views (empty progress-bar max, empty boolean mask selecting columns in
  head-term clustering, int/float mix in a number input); all fixed, tiny-input test added.

**Round 7 (same day)**
- Search Console as a data source: `gsc.py` (REST via requests: list properties, paginated
  searchAnalytics with optional RE2 brand filter), `st.login` with Google OIDC and the access token
  exposed via `expose_tokens`. Cache keyed on the user's e-mail so users never share data.
- Average position (`avg_position`, impression-weighted) from GSC CSV exports and the API, shown in
  n-gram, Kansen, scatter, selection and export tables. Named avg_position because `position` is
  already the modifier position (before/after brand).
- Bug: column choices stuck when switching files (widget keys); keys now include the file's columns.
- New dependency: streamlit[auth] (Authlib). Secrets template in `.streamlit/secrets.toml.example`.

**Round 8 (same day)**
- Whole UI in English (labels, themes, query types, messages, number format 1,000.00); theme keyword
  lists now cover Dutch and English queries.
- Every view has a short "Why it matters" note; README rewritten around why the analysis matters.
- Caches for uploaded data expire after an hour and keep at most 20 entries.
- MIT license added.
- Running Streamlit server kept the old `analysis` module in memory after the rename; restart needed.

**Round 9 (same day)**
- Google login works locally and on https://brandtermsplit.streamlit.app. Cloud failure was a
  commented-out `redirect_uri` in the cloud secrets; the app now names missing auth keys itself.

## 2026-10-14

- New second tab "Themes over time": volume and share per theme per quarter, change vs. previous quarter
  and vs. same quarter a year earlier. Needs a quarter/date column (`an.period_table`, `an.to_quarter`);
  without one the tab shows `sql/branded_queries_by_quarter.sql` (BigQuery bulk export).
- Themes and filters come from per-query totals and are joined back to each quarter.
- SQL now per ISO week (`sql/branded_queries_by_week.sql`). The tab groups weeks by calendar
  (week/month/quarter) or 4-4-5 (week/period/quarter, 52-week years from a chosen Monday, no 53rd week)
  and flags periods with missing weeks.

**Refactor: deeper modules in `analysis.py`, no behaviour change**
- `summarise(df, by)`: the one place for queries/clicks/impressions/CTR/share/clicks per query/weighted
  position per group; replaced ~12 hand-rolled groupbys in `app.py` and `analysis.py`.
- `BrandConfig` + `enrich` (brand split + themes) and `Selection` + `select` (sidebar filters, now tested).
- `with_head_terms(..., exclude=)` plus `CLUSTER_OTHER/PURE/NOISE` instead of string sentinels in every tab.
- `Columns` + `load` -> `QueryData(queries, markets, weekly)`; `WeeklyVolumes.trend(themed, metric, Calendar)`
  -> `ThemeTrend`. Period helpers are private; tests go through `load` and `trend`.
- `queries_containing` and `rows_matching_any` map chart selections back to queries.
- Checked against the pre-refactor code with a snapshot of every table, metric and chart: 11 scenarios
  (sidebar filters, brand/typo/theme settings, semantic clusters, head-term scatter, CTR deviation groups)
  on the real CSV, a weekly file and a file with average position: identical. Not covered: chart clicks and
  table row selections (AppTest can't drive them; unit tests cover the mapping) and the Search Console path.

**Next**
- Numbers in tables use the browser locale (`format="localized"`); a Dutch browser shows 1.000, an English one 1,000.

- Phase 2: BigQuery bulk export as a source (bigquery.readonly scope, dry-run cost estimate).
- Optional: TypeSafe intent classification as an opt-in alternative to keyword themes.

## 2026-10-16

**Broke / fixed**
- Streamlit Cloud raised `AttributeError` on `an.Columns` after the deploy of 2a9d9d2: the cloud kept the old
  `analysis` module in memory. A reboot of the app fixed it; no code change.
- Search Console period picker: the range picker reran the app after the first click, closing the calendar
  before an end date could be picked. Replaced with separate "From" and "To" pickers plus a start ≤ end check.

## 2026-12-08

- `dist/bigquery_export.py`: local script that asks for dataset, period, brand (optional) and countries
  (optional), builds the weekly query on the Search Console bulk export, shows the bytes scanned (dry run)
  and writes the result as a CSV the app loads as is (week, average position, clicks per market).
  Uses the gcloud login and the BigQuery REST API through `requests`; no new dependency.
- Dates snap to whole weeks (start back to Monday, end back to Sunday). No `ORDER BY`: the app doesn't need
  it and it can exhaust memory on large results.

**Broke / fixed**
- `urllib` failed on the python.org build (no CA certificates); switched to `requests`.

**Standalone suite in `dist/`**
- `dist/` now runs on its own: `app.py`, `analysis.py`, `bigquery_export.py`, `requirements.txt`, a README and
  a Streamlit config that switches off usage statistics.
- `dist/app.py` is its own version: the Search Console login is gone (no `gsc.py`, no secrets, plain
  `streamlit` instead of `streamlit[auth]`) and the sidebar has two steps. Step 1 builds the BigQuery query
  from a form, shows the bytes scanned and saves the CSV in the folder; step 2 opens that file. The app starts
  on step 1 while the folder holds no CSV.
- `dist/analysis.py` is a copy; `tests/test_dist.py` fails when it differs from the root file.
- Checked in a copy of the folder outside the repo: step 1, dry run, a real export (1,078 rows, 9 weeks),
  then step 2 with all 12 tabs and Themes over time on the weekly data.

**Next**
- Changes to `app.py` in the root don't reach `dist/app.py` by themselves; port them by hand.

## 2026-12-29

- Billing project for read-only datasets: `bq.job_project(dataset, billing)` picks the project the query job
  runs in. Step 1 in `dist/app.py` and `dist/bigquery_export.py` got an optional "Billing project" field; empty
  keeps the old behaviour (the project of the dataset). The caption and the terminal name the project used.
- A 403 that names `bigquery.jobs.create` now ends with a hint to fill in the billing project.
- Tested with a faked BigQuery API: the job URL carries the billing project, the SQL still reads the client
  dataset. Not run against a real read-only client dataset.
