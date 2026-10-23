# Data Directory Guide

This folder contains raw and processed data for urban mobility flows and road networks.

## Directory Structure
- `data/raw/`: Store raw datasets here (e.g., `train.csv` from Porto Taxi).
- `data/processed/`: Cached road network graphs (GraphML), extracted edge-flow vectors, and boundary files.

## Downloading Porto Taxi Dataset (ECML/PKDD 2015)
1. **UCI Machine Learning Repository (Direct download):**
   - URL: [https://archive.ics.uci.edu/dataset/339/taxi+service+trajectory+prediction+challenge+ecml+pkdd+2015](https://archive.ics.uci.edu/dataset/339/taxi+service+trajectory+prediction+challenge+ecml+pkdd+2015)
2. **Kaggle Challenge:**
   - URL: [https://www.kaggle.com/c/pkdd-15-predict-taxi-service-trajectory-i/data](https://www.kaggle.com/c/pkdd-15-predict-taxi-service-trajectory-i/data)

Extract `train.csv` into `data/raw/train.csv`.
Then run:
```bash
python scripts/prepare_porto.py
```
