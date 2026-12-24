"# CREDIT_RISK_ML

## Run the API

Use the project virtual environment so scikit-learn matches the version used when
the model was saved:

```powershell
cd "C:\Users\Naitik\Desktop\CREDIT RISK ASSESMENT SYSTEM"
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn main:app --reload
```

Open `http://127.0.0.1:8000/docs`. The `/predict` endpoint's 422 response is
FastAPI's normal request-validation response. It means a required field/type
was invalid or missing; a successful payload is handled with 200.

A 500 response can indicate an incompatible Python environment or model
loading/prediction failure. Check the terminal for the server-side traceback."
