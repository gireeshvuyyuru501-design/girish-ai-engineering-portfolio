# 227 · Ensemble Vote

**Girish Vuyyuru** · AI evaluation · [MIT](LICENSE)

Combine independent positive-class probabilities by adding log odds. Clip extreme inputs to avoid infinities.

## Run

Open `index.html` in a modern browser. Start replay advances every 700 ms. Step advances one event. Append a manual reading to pause replay. Export CSV saves the current window and recalculates each prefix starting at observation four.

## Data and method

- Input — Probability %, from 0 through 100 (integer).
- Output — Posterior %. The calculation uses up to 60 observations in arrival order.
- Example — four readings of 50 produce approximately 50 Posterior %.
- The browser starts with 24 deterministic synthetic readings. The 90-event sequence repeats. No external system is connected. Sampling units describe simulated time.
- [Calculation](metric.js) · [Sample](sample.json) · [Tests](test.js)

## Tools

Python 3.10+ serves live readings through HTTP and Server-Sent Events.

JavaScript, HTML, CSS, SVG, browser timers and Blob downloads. Optional tests use Node.js 18+ and built-in assertions. Run `node test.js` here. No install or API key required.

## Screenshots

![Initial dashboard](overview.png)

![Manual observation](manual.png)

## Limits

Local demonstration only. Refresh clears changes. Results depend on the sample window and assumptions above. Validate with representative data before operational use.

## Live local events

Run `python live.py` with Python 3.10+ and open http://127.0.0.1:8787/ in your browser. Wait for LISTENING. In another PowerShell terminal run

```powershell
Invoke-RestMethod -Uri http://127.0.0.1:8787/event -Method Post -ContentType application/json -Body '1'
```

Change 1 to a reading in the range above. Each POST sends one JSON number over Server-Sent Events to connected dashboards. The first reading pauses synthetic replay. Initial samples remain until displaced by 60 new readings. Each subscriber buffers 100 events and drops the oldest on overflow. No persistence or authentication. Use only with trusted programs on your own computer. Stop with Ctrl+C.
