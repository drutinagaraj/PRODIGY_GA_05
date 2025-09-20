# NST Project

Neural Style Transfer: classic (Gatys) and fast (Johnson) with CLI, REST API, and Web UI.

## Quickstart (API)

- Install uv using Powershell"

```bash
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

- Initialize uv environment:

```bash
uv venv
```

- Activate uv environment:

```bash
.venv\Scripts\activate
```

- Install dependencies:

```bash
uv sync
```

- Run the API server:

```bash
uvicorn api.main:app --reload
```

- Open Swagger UI at:

```bash
http://127.0.0.1:8000/docs
```
