# MarketPulse — Interactive Customer Intelligence

## Run on Windows
```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app.py
```
Open http://localhost:8501.

## Included
- Strict Demo Mode / Client Data Mode separation. Client mode never falls back to synthetic data.
- Incompatible uploads show missing required fields, explain that the customer's data needs mapping/customization, and stop before any demo KPIs appear.
- RFM sliders, Apriori-style product association analysis, interactive marketing simulator, and Customer Loss & Value financial scenario.
- Optional Churn Lab is separate and clearly identified as synthetic rule-based illustration.
- All charts are bar, line, or scatter charts; no pie/donut charts.

## Financial scenario limitations
Revenue at risk and revenue protected are assumption-based estimates using customer historical spend and user-selected churn/retention assumptions. Net contribution protected uses an assumed contribution margin and retention cost. These are not observed churn, causal impact, profit, or guaranteed savings.
