# Advanced AI Projects

This workspace implements:

1. **Project 02 - Customer Churn Prediction & Retention Intelligence**
2. **Project 03 - Smart Property Price Estimator & Market Analytics**

Both projects are reproducible from Python scripts and include cleaned data, model
comparisons, evaluation outputs, plots, saved models, notebooks, and
dashboard-ready CSV exports. The dashboards are delivered as HTML previews and
Power BI import specifications because `.pbix` files require the Power BI Desktop
application and cannot be generated reliably in a headless environment.

## Run

```powershell
& 'C:\Users\artir\AppData\Local\Programs\Python\Python313\python.exe' project_02_churn\run_churn.py
& 'C:\Users\artir\AppData\Local\Programs\Python\Python313\python.exe' project_03_property\run_property.py
```

The scripts download the cited public datasets, use fixed random seeds, and
write all deliverables under each project's `outputs` directory.

## Data and responsible use

- Project 02 uses IBM's public Telco Customer Churn sample dataset.
- Project 03 uses the public California Housing dataset distributed by
  scikit-learn from the StatLib archive.
- Churn scores support prioritisation and must not be used for discriminatory
  decisions.
- Property estimates are analytical estimates, not certified valuations or
  financial advice.
# ai_projects
