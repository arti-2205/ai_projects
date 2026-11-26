# Advanced AI Projects

This workspace implements:

1. **Project 02 - Customer Churn Prediction & Retention Intelligence**
2. **Project 03 - Smart Property Price Estimator & Market Analytics**

Both projects are reproducible from Python scripts and generate cleaned data,
model comparisons, evaluation outputs, plots, saved models, and dashboard-ready
CSV exports. Generated files are written under each project's `outputs`
directory and are not tracked in Git. The dashboards are delivered as HTML
previews and Power BI import specifications because `.pbix` files require the
Power BI Desktop application and cannot be generated reliably in a headless
environment.

## Run

Requires Python 3.10 or later and an internet connection to download the datasets.
From the repository root, install the dependencies:

```powershell
python -m pip install -r requirements.txt
```

Then run either project:

```powershell
python project_02_churn/run_churn.py
python project_03_property/run_property.py
```

These commands work from Windows, macOS, and Linux when `python` points to your
Python 3 installation. On systems where the command is named `python3` or `py`,
use that command in its place. The scripts download the cited public datasets,
use fixed random seeds, and write deliverables under each project's `outputs`
directory.

## Data and responsible use

- Project 02 uses IBM's public Telco Customer Churn sample dataset.
- Project 03 uses the public California Housing dataset distributed by
  scikit-learn from the StatLib archive.
- Churn scores support prioritisation and must not be used for discriminatory
  decisions.
- Property estimates are analytical estimates, not certified valuations or
  financial advice.
# ai_projects
