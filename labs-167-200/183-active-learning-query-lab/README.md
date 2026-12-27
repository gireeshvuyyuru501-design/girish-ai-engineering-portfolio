# Active Learning Query Lab

Project 183 · Author: Girish Vuyyuru · MIT License

Uncertainty sampling and equal-budget random query comparison.

## Scope

This runnable learning prototype uses reproducible synthetic inputs to demonstrate the named algorithm. It is not a production service or a representation of paid work.

Real logistic regression fit and uncertainty sampling on synthetic separable data; oracle labels are simulated, no annotation service.

## Actual technology

Python standard library only, HTML/CSS, local HTTP/JSON API, unittest, GitHub Actions.

Possible future integration (not used by this version): modAL, scikit-learn.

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
| Initial labels | 12 | Shared seed set |
| Label budget | 60 | 6 per round |
| Active accuracy | 99.4% | Uncertainty queries |
| Random accuracy | 95.0% | Equal label budget |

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
