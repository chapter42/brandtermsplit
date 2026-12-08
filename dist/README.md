# Brand Term Split, standalone

This folder holds the whole suite. Copy it anywhere and run it from inside the folder; it only runs locally.

```bash
pip install -r requirements.txt
streamlit run app.py                # opens on http://localhost:8501
```

## How it works

1. **Make the CSV.** The app opens on this step while the folder holds no CSV. Fill in the dataset, the
   period, the brand (optional; empty fetches all queries) and the countries (optional). The app builds the
   BigQuery query on the Search Console bulk export, shows how much data it scans and saves the result as a
   CSV in this folder. The CSV holds one row per query per week, with the average position and the clicks
   per country, so every tab works, **Themes over time** included.
2. **Analyse the CSV.** The app opens the new file; enter the brand name in the sidebar. You can also
   upload any other query CSV.

`python bigquery_export.py` does step 1 from the terminal, with the same questions.

## What it connects to

- BigQuery, in step 1 only, through your own gcloud login (`gcloud auth login`). The query job runs in the
  project of the dataset. Without the gcloud CLI the app only shows the query: run it in the BigQuery
  console, save the result as CSV and upload it in step 2.
- Nothing else. There is no Google login in this version, the analysis runs on your machine and Streamlit's
  usage statistics are switched off in `.streamlit/config.toml`.

## Files

- `app.py`: this version of the app (BigQuery step first, no Search Console login).
- `bigquery_export.py`: builds and runs the query; used by the app and from the terminal.
- `analysis.py`: a copy of the file in the repo root. Change it there and copy it again;
  `tests/test_dist.py` fails when the two differ.
- CSV files stay out of git.
