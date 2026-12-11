# CASCADe

CASCADe is a workspace for SATB chorale harmonization and comparison of music-generation guardrail modes. It includes a FastAPI backend and a React/Vite frontend.

## Requirements

- Python with `venv` support
- Node.js and npm
- The trained model checkpoint at `backend/core/model/checkpoints/satb_transformer.pt`

The model checkpoint is intentionally excluded from Git. Obtain it from an authorized source and place it at the path above before starting the backend.

## First-time setup

### Backend

From the project root, create a virtual environment and install Python dependencies.

**Windows PowerShell**

```powershell
cd backend
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**macOS / Linux**

```sh
cd backend
python3 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Frontend

In a second terminal:

```sh
cd frontend
npm ci
```

## Start the application

Keep both processes running in separate terminals.

**Terminal 1 — backend API**

From the project root:

```powershell
cd backend
.\.venv\Scripts\python.exe -m uvicorn api.main:app --reload --host 127.0.0.1 --port 8000
```

On macOS / Linux:

```sh
cd backend
. .venv/bin/activate
python -m uvicorn api.main:app --reload --host 127.0.0.1 --port 8000
```

**Terminal 2 — frontend**

From the project root:

```sh
cd frontend
npm run dev -- --host 127.0.0.1
```

Open the frontend at <http://127.0.0.1:5173/>. The API documentation is at <http://127.0.0.1:8000/docs>.

## Data and publishing safety

The root `.gitignore` excludes local environment files and credentials, local datasets and databases, model checkpoints, generated experiment outputs, development dependencies, and build/cache artifacts. Keep private datasets, access tokens, keys, and credentials out of source files and commits. Use `.env.example` for placeholder variable names only—never put real values in it.


