# Brand Term Split, standalone

[English](#english) · [Nederlands](#nederlands)

## English

A local tool that shows what people type next to your brand name in Google. It fetches your branded search
queries from the Search Console bulk export in BigQuery, splits each query into brand, modifier and noise,
and shows where the volume sits, how it changes over time and where clicks are missed.

It runs on your own machine only. There is no Google login in the app and no hosted version.

### What you need

- Python 3.11 or newer.
- Optional: the [gcloud CLI](https://cloud.google.com/sdk/docs/install), logged in with `gcloud auth login`.
  With it the app runs the query for you. Without it the app shows the query and you run it yourself in the
  BigQuery console.
- The Search Console bulk export switched on for the property, so BigQuery holds a
  `searchdata_site_impression` table. The export has no backfill: weeks before it was switched on are missing.

### Dependencies

Python packages, all in `requirements.txt`:

| Package | Used for |
| --- | --- |
| `streamlit` 1.50 or newer | The app itself |
| `pandas` 2.2 or newer | Reading the CSV and all tables |
| `plotly` 6.0 or newer | The charts |
| `scikit-learn` 1.5 or newer | The semantic clusters (TF-IDF and k-means) |
| `scipy` | Needed by scikit-learn |
| `requests` | The calls to BigQuery in step 1 |

Outside Python: nothing required. The gcloud CLI is optional, and only used in step 1. No database, no API keys, no `.env` file.

### Start it

The first time:

```bash
git clone https://github.com/chapter42/brandtermsplit-standalone.git
cd brandtermsplit-standalone
python3 -m venv .venv && source .venv/bin/activate    # optional, keeps the packages apart
pip install -r requirements.txt
gcloud auth login                                     # optional, once: lets the app run the query
```

Every time after that, from inside the folder:

```bash
source .venv/bin/activate     # only if you made the .venv
streamlit run app.py
```

The app opens in your browser on http://localhost:8501. Stop it with Ctrl+C in the terminal.

### How it works

**Step 1: make the CSV.** The app opens on this step while the folder holds no CSV. You fill in:

| Field | Required | What it does |
| --- | --- | --- |
| BigQuery dataset | yes | `project.dataset` of the bulk export; your gcloud project plus `searchconsole` is filled in |
| Billing project | no | The project the query job runs in and is billed to. Empty runs it in the project of the dataset. Shown with the gcloud CLI only |
| From / To | yes | The period; the last 52 whole weeks are filled in. Dates move to whole weeks, Monday to Sunday |
| Brand name plus typos or variants | no | Comma-separated. Keeps only queries that contain one of these terms. Empty fetches all queries |
| Countries | no | Three-letter codes such as `nld, bel`. Gives a clicks column per country. Empty fetches all countries |

The app shows the query while you type. One button checks how much data the query scans, which is free.
The other runs it in BigQuery and saves the result as a CSV in this folder.

**Step 2: analyse the CSV.** The app opens the new file. Enter the brand name in the sidebar and the tabs
appear. You can also upload any other CSV with a query, clicks and impressions column, such as an export
from the Search Console interface.

`python bigquery_export.py` does step 1 from the terminal, with the same questions.

### What is in the CSV

One row per query per week:

| Column | Holds |
| --- | --- |
| `query` | The search query |
| `week` | The Monday of the week |
| `clicks_<country>` | Clicks per country, when you entered countries (`clicks_nl`, `clicks_be`, …) |
| `total_clicks` | Clicks |
| `total_impressions` | Impressions |
| `avg_position` | Average position, weighted by impressions |

Only web search, and no anonymised queries.

### What the app shows

| Tab | Shows |
| --- | --- |
| Overview | Share of brand, modifier and noise in queries, impressions and clicks; long-tail curve; brand variants |
| Themes over time | Volume and share per theme per week, month or quarter (calendar or 4-4-5), with the change vs. the previous period and a year earlier |
| N-grams | The words and word groups typed around the brand, with clicks, impressions and CTR |
| Where the volume is | Treemap, sunburst or icicle from theme to head term to query, and a Sankey |
| Clusters | Queries grouped by head term or by meaning |
| Word explorer | What people type before and after a word you pick |
| Co-occurrence | Which words appear together |
| CTR deviation | Each query against the median CTR of its own group, with missed clicks |
| Impressions vs clicks | Scatter for n-grams, head terms or queries |
| Opportunities | N-grams with many impressions and a CTR below the median |
| Noise & typos | How each query was recognised as brand, and what is left as noise |
| Data | The enriched dataset, with search and CSV download |

Click a block, bar or dot in a chart to see the queries behind it.

### What it connects to

- BigQuery, in step 1 only, through your own gcloud login. The query job runs in the project of the
  dataset, so your account needs the right to run queries there. For a dataset you may only read, such as
  a client's, fill in **Billing project**: a project of your own where you may run queries (the BigQuery
  Job User role). The job then runs and is billed there; on the client's dataset, read access (BigQuery
  Data Viewer) is enough.
- Nothing else. The analysis runs on your machine and Streamlit's usage statistics are switched off in
  `.streamlit/config.toml`.

Without the gcloud CLI everything else works the same. The app shows the query in step 1; run it in the
BigQuery console, save the result as CSV and upload it in step 2. The console downloads at most 10 MB to
your computer; save a larger result as CSV to Google Drive and download it from there.

### Files

| File | What it is |
| --- | --- |
| `app.py` | The app: step 1 (query to CSV) and step 2 (the analysis tabs) |
| `bigquery_export.py` | Builds and runs the query; used by the app and from the terminal |
| `analysis.py` | The analysis itself: brand split, themes, n-grams, clusters, periods |
| `requirements.txt` | The Python packages |
| `.streamlit/config.toml` | Switches off Streamlit's usage statistics |
| `.gitignore` | Keeps CSV files out of git, so client data never ends up in the repo |

### Limits

- A low CTR can mean a low ranking or a weak snippet; the *Opportunities* tab uses the average position to
  tell them apart.
- The brand filter in step 1 is a loose "contains" match. Typos that don't contain the brand name are only
  fetched when you enter them, or when you leave the brand empty.
- The theme rules cover Dutch and English keywords for e-commerce and services; change them in the sidebar.

---

## Nederlands

Een lokale tool die laat zien wat mensen in Google naast je merknaam typen. De tool haalt je branded
zoekopdrachten uit de bulkexport van Search Console in BigQuery, splitst elke zoekopdracht in merk,
toevoeging en ruis, en laat zien waar het volume zit, hoe dat in de tijd verandert en waar je klikken mist.

Alles draait op je eigen computer. De app heeft geen Google-login en er is geen gehoste versie.

### Wat je nodig hebt

- Python 3.11 of nieuwer.
- Optioneel: de [gcloud CLI](https://cloud.google.com/sdk/docs/install), ingelogd met `gcloud auth login`.
  Daarmee draait de app de query voor je. Zonder gcloud toont de app de query en draai je hem zelf in de
  BigQuery-console.
- De bulkexport van Search Console moet aanstaan voor de property, zodat er in BigQuery een tabel
  `searchdata_site_impression` staat. De export vult niets met terugwerkende kracht aan: weken van voor het
  aanzetten ontbreken.

### Dependencies

Python-pakketten, allemaal in `requirements.txt`:

| Pakket | Waarvoor |
| --- | --- |
| `streamlit` 1.50 of nieuwer | De app zelf |
| `pandas` 2.2 of nieuwer | Het inlezen van de CSV en alle tabellen |
| `plotly` 6.0 of nieuwer | De grafieken |
| `scikit-learn` 1.5 of nieuwer | De semantische clusters (TF-IDF en k-means) |
| `scipy` | Nodig voor scikit-learn |
| `requests` | De aanroepen naar BigQuery in stap 1 |

Buiten Python: niets verplicht. De gcloud CLI is optioneel en wordt alleen in stap 1 gebruikt. Geen database, geen API-sleutels, geen `.env`-bestand.

### Starten

De eerste keer:

```bash
git clone https://github.com/chapter42/brandtermsplit-standalone.git
cd brandtermsplit-standalone
python3 -m venv .venv && source .venv/bin/activate    # optioneel, houdt de pakketten apart
pip install -r requirements.txt
gcloud auth login                                     # optioneel, eenmalig: dan draait de app de query
```

Daarna elke keer, vanuit de map:

```bash
source .venv/bin/activate     # alleen als je de .venv hebt gemaakt
streamlit run app.py
```

De app opent in je browser op http://localhost:8501. Stoppen doe je met Ctrl+C in de terminal.
De schermteksten zijn Engels.

### Hoe het werkt

**Stap 1: de CSV maken.** De app opent op deze stap zolang er geen CSV in de map staat. Je vult in:

| Veld | Verplicht | Wat het doet |
| --- | --- | --- |
| BigQuery dataset | ja | `project.dataset` van de bulkexport; je gcloud-project plus `searchconsole` staat al ingevuld |
| Billing project | nee | Het project waarin de query draait en dat de kosten krijgt. Leeg draait de query in het project van de dataset. Alleen zichtbaar met de gcloud CLI |
| From / To | ja | De periode; de laatste 52 hele weken staan al ingevuld. Datums schuiven naar hele weken, maandag tot en met zondag |
| Brand name plus typos or variants | nee | Kommagescheiden. Houdt alleen zoekopdrachten over waar een van deze termen in zit. Leeg haalt alle zoekopdrachten op |
| Countries | nee | Drieletterige codes zoals `nld, bel`. Geeft per land een kolom met klikken. Leeg haalt alle landen op |

Terwijl je typt zie je de query. Met de ene knop controleer je hoeveel data de query scant; dat kost niets.
Met de andere draai je hem in BigQuery en komt het resultaat als CSV in deze map.

**Stap 2: de CSV analyseren.** De app opent het nieuwe bestand. Vul in de zijbalk de merknaam in en de tabs
verschijnen. Je kunt ook een andere CSV uploaden met een kolom voor zoekopdracht, klikken en vertoningen,
bijvoorbeeld een export uit de Search Console-interface.

`python bigquery_export.py` doet stap 1 vanaf de terminal, met dezelfde vragen.

### Wat er in de CSV staat

Eén rij per zoekopdracht per week:

| Kolom | Inhoud |
| --- | --- |
| `query` | De zoekopdracht |
| `week` | De maandag van de week |
| `clicks_<land>` | Klikken per land, als je landen hebt ingevuld (`clicks_nl`, `clicks_be`, …) |
| `total_clicks` | Klikken |
| `total_impressions` | Vertoningen |
| `avg_position` | Gemiddelde positie, gewogen naar vertoningen |

Alleen gewone webzoekopdrachten, en geen geanonimiseerde zoekopdrachten.

### Wat de app laat zien

| Tab | Laat zien |
| --- | --- |
| Overview | Aandeel van merk, toevoeging en ruis in zoekopdrachten, vertoningen en klikken; de longtail-curve; merkvarianten |
| Themes over time | Volume en aandeel per thema per week, maand of kwartaal (kalender of 4-4-5), met de verandering ten opzichte van de vorige periode en een jaar eerder |
| N-grams | De woorden en woordgroepen die mensen rond het merk typen, met klikken, vertoningen en CTR |
| Where the volume is | Treemap, sunburst of icicle van thema naar hoofdterm naar zoekopdracht, en een Sankey |
| Clusters | Zoekopdrachten gegroepeerd op hoofdterm of op betekenis |
| Word explorer | Wat mensen voor en na een gekozen woord typen |
| Co-occurrence | Welke woorden samen voorkomen |
| CTR deviation | Elke zoekopdracht tegen de mediane CTR van zijn eigen groep, met gemiste klikken |
| Impressions vs clicks | Spreidingsdiagram voor n-grams, hoofdtermen of zoekopdrachten |
| Opportunities | N-grams met veel vertoningen en een CTR onder de mediaan |
| Noise & typos | Hoe elke zoekopdracht als merk is herkend, en wat als ruis overblijft |
| Data | De verrijkte dataset, met zoeken en een CSV-download |

Klik in een grafiek op een blok, staaf of punt om de zoekopdrachten erachter te zien.

### Waar de tool verbinding mee maakt

- BigQuery, alleen in stap 1, via je eigen gcloud-login. De query draait in het project van de dataset;
  je account moet daar dus query's mogen draaien. Mag je een dataset alleen lezen, zoals die van een klant,
  vul dan **Billing project** in: een eigen project waarin je query's mag draaien (de rol BigQuery Job
  User). De query draait dan daar en de kosten komen daar terecht; op de dataset van de klant is leesrecht
  (BigQuery Data Viewer) genoeg.
- Verder nergens mee. De analyse draait op je eigen computer en de gebruiksstatistieken van Streamlit staan
  uit in `.streamlit/config.toml`.

Zonder de gcloud CLI werkt de rest precies hetzelfde. De app toont in stap 1 de query; draai die in de
BigQuery-console, sla het resultaat op als CSV en upload het in stap 2. De console downloadt maximaal 10 MB
naar je computer; sla een groter resultaat op als CSV in Google Drive en download het daar.

### Bestanden

| Bestand | Wat het is |
| --- | --- |
| `app.py` | De app: stap 1 (van query naar CSV) en stap 2 (de analysetabs) |
| `bigquery_export.py` | Bouwt en draait de query; gebruikt door de app en vanaf de terminal |
| `analysis.py` | De analyse zelf: merksplitsing, thema's, n-grams, clusters, periodes |
| `requirements.txt` | De Python-pakketten |
| `.streamlit/config.toml` | Zet de gebruiksstatistieken van Streamlit uit |
| `.gitignore` | Houdt CSV-bestanden buiten git, zodat klantdata nooit in de repo belandt |

### Beperkingen

- Een lage CTR kan door een lage positie komen of door een zwak zoekresultaat; de tab *Opportunities*
  gebruikt de gemiddelde positie om die twee uit elkaar te houden.
- Het merkfilter in stap 1 is een ruime "bevat"-match. Typfouten waar de merknaam niet in zit komen alleen
  mee als je ze zelf invult, of als je de merknaam leeg laat.
- De themaregels gebruiken Nederlandse en Engelse trefwoorden voor e-commerce en dienstverlening; pas ze aan
  in de zijbalk.
