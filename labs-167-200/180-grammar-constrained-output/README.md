# Grammar-Constrained Output

Project 180 · Author: Girish Vuyyuru · MIT License

Finite token grammar and JSON validation.

## Scope

This runnable learning prototype uses reproducible synthetic inputs to demonstrate the named algorithm. It is not a production service or a representation of paid work.

Finite grammar-constrained token selection with JSON validation. Not a general JSON Schema decoder or an LLM inference API.

## Actual technology

Python standard library only, HTML/CSS, local HTTP/JSON API, unittest, GitHub Actions.

Possible future integration (not used by this version): Outlines, Guidance.

## Run and test

```powershell
python -m unittest -v
python app.py
```

Visit http://127.0.0.1:8501/. Select a scenario to recompute. Results API: `/api/results?scenario=2`.

Export static HTML and JSON: `python app.py --export demo --scenario 2`.

## Architecture

Seeded data fixture → project-specific computation (`engine.py`) → computed metrics and observation rows → dashboard / JSON API (`app.py`). Unit tests cover deterministic scenario results, rendering and a project invariant. The export is generated from the same computation, not mock numbers.

## Computed scenario 2

| Metric | Value | Context |
|---|---|---|
| Schema validity | 100.0% | Finite token grammar |
| Unconstrained validity | 0.0% | Argmax without grammar |
| Invalid choices blocked | 144 | Token masks |
| Attempts | 36 | Synthetic scores |

These are computed on synthetic fixtures and are not real-world performance claims.

## Screenshots

Capture the actual browser dashboard by running `python batch.py --capture` from the batch root, or manually save PNGs as below. The links resolve after capture.

![Overview](screenshots/dashboard.png)

![Run details](screenshots/analytics.png)

## Files

- `engine.py` algorithm and seeded fixture
- `app.py` scenario UI, API and export
- `test_app.py` automated tests
- `demo/` generated HTML and results JSON
- `screenshots/` browser captures when generated
- `BUILD_SPEC.md` scope and limitations
- `LICENSE` MIT license
