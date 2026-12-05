# AI-Based Consumer Demand Shift Detection Using Concept Drift Algorithms

An end-to-end machine learning and retail analytics application built with **Python, River, Pandas, Plotly, and Streamlit** to detect and diagnose consumer purchasing demand shifts using online concept drift detection algorithms (**ADWIN** and **Page-Hinkley**).

## Key Capabilities

- **Real-World Retail Data Pipeline**: Loads and combines both sheets (`Year 2009-2010` and `Year 2010-2011`) of the **UCI Online Retail II** dataset (`1,067,371` raw transactions), validates schema, audits missing values, removes cancelled invoices (`C*`) and invalid quantities/prices, calculates revenue, and aggregates daily, weekly, product-wise, and country-wise demand series. Also supports direct **CSV** and **Excel (.xlsx/.xls)** uploads.
- **Online Concept Drift Detection (`river`)**:
  - **ADWIN (`river.drift.ADWIN`)**: Adaptive sliding windowing over sequential demand streams (`delta=0.002`, `clock=1` for weekly sensitivity).
  - **Page-Hinkley (`river.drift.PageHinkley`)**: Sequential change-point detection over causally baseline-standardized streams (`min_instances=15`, `delta=0.05`, `threshold=10.0`).
- **Evidence-Gated Shift Classification**: Distinguishes **Increasing**, **Decreasing**, and **Stable** demand as well as **Sudden Shifts** (step-jump ratio & z-score), **Gradual Shifts** (transition regression slope, $R^2$, p-value), and **Recurring Seasonal Patterns** (~52-week lag alignment).
- **Analytical Rigor**: Explicitly separates statistical drift detection from confirmed changes in underlying consumer preference, flagging seasonality, B2B bulk orders, and promotional artifacts for verification.
- **Synthetic Drift Benchmarks**: Controlled evaluation across five regimes (*No Drift*, *Sudden Increase*, *Sudden Decrease*, *Gradual Increase*, *Recurring Demand Pattern*) measuring **Detection Delay**, **False Positive Rate**, **Precision**, **Recall**, and **F1-Score**.
- **6-Page Enterprise Streamlit Dashboard**: Overview, Dataset Explorer, Demand Analytics, Concept Drift Detection, Algorithm Comparison, and Reports & Exports.

## Project Structure

```text
consumer-demand-drift/
├── app.py                     # Main Streamlit application & page router
├── requirements.txt           # Dependencies for local & Streamlit Cloud deployment
├── README.md                  # Documentation & deployment guide
├── .gitignore                 # Excludes raw/processed data caches and secrets
├── data_preprocessing.py      # Validation, cleaning audit, aggregations
├── drift_detection.py         # River ADWIN & Page-Hinkley, shift evidence, recommendations
├── evaluation.py              # Synthetic drift streams & benchmark metrics
├── data/
│   ├── raw/                   # Place online_retail_II.xlsx here (or auto-download in app)
│   └── processed/             # Auto-generated Parquet cache for sub-second reloads
├── components/
│   ├── sidebar.py             # Navigation & active dataset summary
│   ├── charts.py              # Interactive Plotly visualizations
│   └── metrics.py             # Enterprise KPI cards, badges, and alert banners
├── utils/
│   ├── data_loader.py         # UCI downloader, fast streaming Excel reader, CSV/Excel upload
│   └── helpers.py             # Relative paths, formatting, Markdown report builder
├── assets/
│   └── style.css              # Enterprise BI typography and layout styling
└── tests/
    └── test_pipeline.py       # Automated pytest suite
```

## Quickstart (Local)

1. **Install dependencies**:
   ```bash
   cd consumer-demand-drift
   pip install -r requirements.txt
   ```
2. **Run the application**:
   ```bash
   streamlit run app.py
   ```
   If `data/raw/online_retail_II.xlsx` is not yet present locally, the app provides a one-click **Download UCI Dataset Now** button as well as a **CSV/Excel Uploader**.
3. **Run automated tests**:
   ```bash
   pytest -v
   ```

## Deploying to Streamlit Community Cloud

1. Push the `consumer-demand-drift` directory to a GitHub repository (raw Excel files are ignored via `.gitignore` so the repository stays lightweight).
2. Sign in to [share.streamlit.io](https://share.streamlit.io) and click **New app**.
3. Select your GitHub repository, branch, and set **Main file path** to `app.py` (or `consumer-demand-drift/app.py` depending on repo root).
4. Ensure `requirements.txt` is at the app root; Streamlit Cloud installs all dependencies automatically (`river`, `openpyxl`, `plotly`, `scikit-learn`, `pandas`, `streamlit`).
5. Deploy. On first launch, click **Download UCI Dataset Now** (or upload a retail CSV/Excel file directly in the UI).
