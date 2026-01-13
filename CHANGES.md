# Changelog - AI Business Chatbot Modifications

## Changes Made (January 13, 2026)

### 1. Switched from OpenAI to Google Gemini 2.5

**Reason:** To use Google's Gemini AI models instead of OpenAI for text generation.

**Files Modified:**
- `app.py`
- `requirements.txt`
- `README.md`

#### Changes in `app.py`:

**Import Statement:**
- **Before:** `from openai import OpenAI`
- **After:** `import google.generativeai as genai`

**Generation Function:**
- **Before:** `generate_with_openai()` - Used OpenAI's chat completion API
- **After:** `generate_with_gemini()` - Uses Google Generative AI API
  - Configures Gemini with API key from `GEMINI_API_KEY` environment variable
  - Default model: `gemini-2.0-flash-exp` (can be changed via `GEMINI_MODEL` env var)
  - Combines system and user prompts into a single prompt for Gemini
  - Uses temperature of 0.3 for consistent responses

**Error Messages:**
- Updated fallback messages to reference `GEMINI_API_KEY` instead of `OPENAI_API_KEY`

#### Changes in `requirements.txt`:

- **Removed:** `openai>=1.0.0`
- **Added:** `google-generativeai>=0.3.0`

#### Changes in `README.md`:

**Environment Variable Setup:**
- **Before:** `setx OPENAI_API_KEY "sk-xxxxx"`
- **After:** `setx GEMINI_API_KEY "your-gemini-api-key"`

**Added:**
- Instructions for optional model selection using `GEMINI_MODEL` environment variable
- List of available Gemini models: `gemini-2.0-flash-exp`, `gemini-1.5-pro`, `gemini-1.5-flash`

### 2. Updated Requirements File

Created a clean `requirements.txt` with:
- streamlit>=1.31
- requests>=2.31
- numpy>=1.24
- scikit-learn>=1.3
- trafilatura>=1.7.0
- sentence-transformers>=2.2.2
- google-generativeai>=0.3.0

### How to Get a Gemini API Key:

1. Visit [Google AI Studio](https://makersuite.google.com/app/apikey)
2. Sign in with your Google account
3. Click "Create API Key"
4. Copy the key and set it as an environment variable:
   ```powershell
   setx GEMINI_API_KEY "your-actual-api-key-here"
   ```
5. Restart your terminal and run the app

### Benefits of Using Gemini:

- **Cost-effective:** Gemini has competitive pricing and generous free tier
- **Performance:** Gemini 2.0 Flash is fast and efficient for chatbot applications
- **Features:** Supports long context windows and multimodal capabilities
- **Integration:** Simple API with good Python support

### Notes:

- The chatbot functionality remains the same from a user perspective
- All retrieval and embedding logic is unchanged
- Only the final generation step now uses Gemini instead of OpenAI
- If no API key is provided, the app still works in retrieval-only mode
