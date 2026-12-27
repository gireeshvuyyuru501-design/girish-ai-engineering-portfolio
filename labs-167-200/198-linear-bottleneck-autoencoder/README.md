# Linear Bottleneck Autoencoder

Project 198 · Author: Girish Vuyyuru · MIT License

Train two-dimensional bottleneck with manual backpropagation.

## Scope

This runnable learning prototype uses reproducible synthetic inputs to demonstrate the named algorithm. It is not a production service or a representation of paid work.

Actual linear encoder/decoder parameters trained with manual backpropagation. A tiny reconstruction lab, not VAE, generative model or framework.

## Actual technology

Python standard library only, HTML/CSS, local HTTP/JSON API, unittest, GitHub Actions.

Possible future integration (not used by this version): PyTorch, Keras.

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
| Input dimensions | 4 | Correlated synthetic vectors |
| Latent dimensions | 2 | Linear bottleneck |
| Initial test MSE | 0.28133 | Before training |
| Final test MSE | 0.00029 | Reconstruction loss |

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
