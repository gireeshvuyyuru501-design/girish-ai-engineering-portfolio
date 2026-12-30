# Stream Labs · Projects 202–251

Girish Vuyyuru · MIT · Python, HTTP, Server-Sent Events, JavaScript and SVG

Each project has a standalone dashboard, local input server, tests and two screenshots. Open index.html for synthetic replay or start python live.py for local input. These demos use no third-party data feeds.

- [202 · GPU Transfer Monitor](https://github.com/gireeshvuyyuru501-design/202-gpu-transfer-monitor) — Estimate effective throughput for 64 MiB host transfers from median duration.
- [203 · Batch Sizer](https://github.com/gireeshvuyyuru501-design/203-batch-sizer) — Find how many equal activations fit in 12 GiB using peak observed memory.
- [204 · Token Stream](https://github.com/gireeshvuyyuru501-design/204-token-stream) — Estimate serial decode speed from average inter-token delay.
- [205 · Queue Drain](https://github.com/gireeshvuyyuru501-design/205-queue-drain) — Estimate time to clear 600 requests assuming 12 new arrivals per second. A zero indicates no spare capacity.
- [206 · Replica Planner](https://github.com/gireeshvuyyuru501-design/206-replica-planner) — Size a pool for peak demand at 80 requests per second per replica with 20% headroom.
- [207 · Tail Latency](https://github.com/gireeshvuyyuru501-design/207-tail-latency) — Track nearest-rank p95 response time as slow requests arrive.
- [208 · Cache Replay](https://github.com/gireeshvuyyuru501-design/208-cache-replay) — Simulate a four-entry least recently used cache and measure hit rate.
- [209 · Retry Budget](https://github.com/gireeshvuyyuru501-design/209-retry-budget) — Simulate exponential backoff after consecutive failed calls. One means success and zero means failure.
- [210 · Worker Balance](https://github.com/gireeshvuyyuru501-design/210-worker-balance) — Assign arriving jobs to the least loaded of three workers and report makespan.
- [211 · Quota Bucket](https://github.com/gireeshvuyyuru501-design/211-quota-bucket) — Track remaining credits in a 100-unit token bucket replenished by 10 per tick. Reject oversized requests.
- [212 · Drift Beacon](212-drift-beacon/) — Detect a shift in sensor level using a one-sided cumulative sum with reference 52.
- [213 · Robust Outlier](213-robust-outlier/) — Measure the latest deviation from the historical median in scaled MAD units with a noise floor of one.
- [214 · Trend Forecaster](214-trend-forecaster/) — Predict the next observation by least-squares regression on time. Clamp predictions at zero.
- [215 · Adaptive Filter](215-adaptive-filter/) — Smooth noisy range measurements with a scalar Kalman filter using process variance 1 and measurement variance 9.
- [216 · Online Centroids](216-online-centroids/) — Learn two vibration regimes with incremental k-means initialized at 20 and 80. Report the center gap.
- [217 · Next State](217-next-state/) — Estimate the probability of the next state being one using observed binary transitions and Laplace smoothing.
- [218 · Defect Posterior](218-defect-posterior/) — Estimate a defect probability with a Beta(1,19) prior. One denotes a defect.
- [219 · Surprise Meter](219-surprise-meter/) — Calculate Shannon entropy of observed discrete event codes.
- [220 · Lag Finder](220-lag-finder/) — Measure lag-one autocorrelation using a shared sample mean. Constant series return zero.
- [221 · Forecast Audit](221-forecast-audit/) — Score the last-value forecast using mean absolute one-step error.
- [222 · Retrieval Rank](222-retrieval-rank/) — Measure mean reciprocal rank of the first relevant result. Zero indicates a miss.
- [223 · Search Coverage](223-search-coverage/) — Measure the fraction of queries with at least one relevant hit in the top five. Zero indicates no match.
- [224 · Context Packer](224-context-packer/) — Pack retrieved chunks in relevance order into 4096 tokens. Skip chunks that do not fit.
- [225 · Inference Spend](225-inference-spend/) — Accumulate hypothetical output cost at 8 dollars per million tokens.
- [226 · Confidence Gate](226-confidence-gate/) — Calculate the share of model outputs routed for human review below 85 percent confidence.
- [227 · Ensemble Vote](227-ensemble-vote/) — Combine independent positive-class probabilities by adding log odds. Clip extreme inputs to avoid infinities.
- [228 · Prompt Compression](228-prompt-compression/) — Estimate token savings when each prompt is truncated to 512 tokens.
- [229 · Agent Cycle](229-agent-cycle/) — Report the shortest repeated suffix length for an agent tool sequence. Zero indicates no immediate loop.
- [230 · Evaluation Floor](230-evaluation-floor/) — Compute the lower endpoint of a 95 percent Wilson interval for binary test passes.
- [231 · Loss Tracker](231-loss-tracker/) — Quantify relative change from the first positive loss to the latest. Positive means improvement.
- [232 · LED Power Desk](232-led-power-desk/) — Estimate billboard energy for one-minute frames using a 2 kW idle load and 18 kW variable load.
- [233 · Battery Buffer](233-battery-buffer/) — Simulate storage starting at 50 kWh with 20 kWh hourly generation and 100 kWh capacity.
- [234 · Demand Charge](234-demand-charge/) — Estimate a tariff of 12 dollars per kW on the highest complete three-sample rolling average.
- [235 · Ramp Watch](235-ramp-watch/) — Find the largest upward change in wind generation between consecutive minutes.
- [236 · Solar Utilization](236-solar-utilization/) — Calculate capacity factor against a 200 kW nameplate at equally spaced intervals.
- [237 · EV Charge Window](237-ev-charge-window/) — Estimate minutes to deliver 36 kWh from the harmonic mean of positive charging rates. Zero means unavailable.
- [238 · Cooling Load](238-cooling-load/) — Accumulate cooling degree-hours above a baseline fixed at 22 degrees for this demo.
- [239 · Leak Balance](239-leak-balance/) — Estimate unexplained water loss across minute readings given constant inflow of 100 liters per minute.
- [240 · Pump Stability](240-pump-stability/) — Compute coefficient of variation of pump flow. Return zero for no flow.
- [241 · Peak Shaver](241-peak-shaver/) — Calculate storage discharge needed to cap quarter-hour load at 80 kW ignoring efficiency losses.
- [242 · Factory Takt](242-factory-takt/) — Estimate hourly assembly output for a serial line using the slowest station time.
- [243 · Stock Trigger](243-stock-trigger/) — Set a three-day reorder point using mean daily demand and a 1.65 standard deviation safety allowance.
- [244 · Dock Backlog](244-dock-backlog/) — Track unprocessed cartons after a dock clears 60 cartons per shift.
- [245 · Carton Fit](245-carton-fit/) — Use first-fit decreasing to repack parcels into 100 kg bins. Each parcel must fit one bin.
- [246 · Shipment Spread](246-shipment-spread/) — Estimate transit time dispersion using the difference between nearest-rank quartiles.
- [247 · Route Detour](247-route-detour/) — Measure excess travel relative to the best trip on a repeated route.
- [248 · Service Streak](248-service-streak/) — Track the longest consecutive run of deliveries completed in 30 minutes or less.
- [249 · Inventory Aging](249-inventory-aging/) — Estimate remaining stock after one percent spoilage per day followed by daily additions.
- [250 · Parts Pareto](250-parts-pareto/) — Count the fewest suppliers accounting for at least 80 percent of total defective parts.
- [251 · Line Recovery](251-line-recovery/) — Track the maximum drawdown from an earlier production peak in the current window.