## Technologies
- Python
- Streamlit
- Groq API
- FAISS
- Sentence Transformers
- PyPDF

## Installation

1. Install Python 3.11.
2. From the project folder, create and activate a virtual environment:

   ```powershell
   py -3.11 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

3. Install the project dependencies into that environment:

   ```powershell
   python -m pip install -r requirements.txt
   ```

4. Copy `.env.example` to `.env` and set your `GROQ_API_KEY`.

## Start application

Run Streamlit from the activated environment:

```powershell
python -m streamlit run app.py
```

## Repair a broken virtual environment

If `pip` fails with an import error from `pip._internal`, recreate the
environment rather than trying to repair its mixed package files. From the
project folder, run these commands in PowerShell:

```powershell
deactivate
Rename-Item .venv .venv-broken
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The old environment is preserved as `.venv-broken` until you confirm the new
one works.

## Usage

1. Upload PDF files.
2. Click Process PDFs.
3. Ask questions.
4. View answers and sources.