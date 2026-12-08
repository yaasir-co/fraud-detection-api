# Bank Account Fraud Detection REST API

Real-time imbalanced fraud scoring service built with LightGBM, FastAPI, Pydantic v2, and Docker, trained on the NeurIPS 2022 Bank Account Fraud (Base.csv) dataset.

## Quickstart
Build: docker build -t fraud-detection-api:1.0.0 .
Run: docker run -d --name fraud-api -p 8000:8000 fraud-detection-api:1.0.0
Docs: http://localhost:8000/docs
