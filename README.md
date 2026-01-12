# AI Business Builder: AI Chatbot


## Run (Windows PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

## Enable OpenAI generation (I added this as optional as it must be paid API Key)
```powershell
setx OPENAI_API_KEY "sk-xxxxx"
```
Restart terminal, rerun Streamlit.

## Notes
- This app uses online sources only (edit `DEFAULT_URLS` in `app.py`).
- If a source returns 403, replace it with another accessible source.
