# AI Business Builder: AI Chatbot


## Run (Windows PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

## Enable Google Gemini generation (Optional - requires API Key)

### Method 1: Using .env file (Recommended)
1. Create a `.env` file in the project root (already created)
2. Add your Gemini API key:
```
GEMINI_API_KEY=your-gemini-api-key-here
```
3. Optionally, specify a different model:
```
GEMINI_MODEL=gemini-2.0-flash-exp
```
4. Run Streamlit

### Method 2: Using environment variables
```powershell
setx GEMINI_API_KEY "your-gemini-api-key"
```
Restart terminal, rerun Streamlit.

Default model is `gemini-2.0-flash-exp`. You can use other models like `gemini-1.5-pro` or `gemini-1.5-flash`.

## Notes
- This app uses online sources only (edit `DEFAULT_URLS` in `app.py`).
- If a source returns 403, replace it with another accessible source.
