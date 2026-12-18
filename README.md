# RaisinSorter

Streamlit web app that classifies a raisin as **Besni** or **Kecimen** from seven size and shape measurements, using the GENML801 Group 5 RBF-SVM pipeline.

Authors: IRADUSUBIJE Ismael and UWIZEYIMANA Jean Claude
Data: [UCI Raisin dataset](https://archive.ics.uci.edu/dataset/850/raisin) (CC BY 4.0)

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy
Push to GitHub, then create the app at https://share.streamlit.io (main file: `app.py`).

## Layout
- `app.py` – the web app
- `model/raisin_svm_pipeline.joblib` – fitted pipeline (imputer + scaler + SVC)
- `model/raisin_reference.csv` – training data, used for input ranges and typical values
- `requirements.txt` – lists the libraries the app needs

## Notebook package
`notebook_package/` holds the original coursework answer files: `Group_5_GENML801.ipynb`, `raisin.csv`, the saved model, its own `requirements.txt` and `README.txt`. Run the notebook from inside that folder. The deployment files stay at the repo root so Streamlit Cloud finds `app.py` and `requirements.txt`.
