<div align="center">

# StockoutZero AI

### Probabilistic Demand Forecasting Under Stockouts

**Sales are observable. Customer demand is not always observable.**

A research-driven inventory decision-support system that estimates latent demand from stock-constrained sales, quantifies uncertainty, and recommends case-pack-aligned replenishment.

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB)
![FastAPI](https://img.shields.io/badge/FastAPI-API-009688)
![SciPy](https://img.shields.io/badge/SciPy-Statistical%20Inference-8CAAE6)
![Pyodide](https://img.shields.io/badge/Pyodide-Browser%20Python-306998)
![Status](https://img.shields.io/badge/Status-Research%20Prototype-555555)

[Interactive browser demo](https://dinesh0401.github.io/StockoutZero-AI/) · [System design](docs/SYSTEM_DESIGN.md) · [Research protocol](docs/RESEARCH_PROTOCOL.md) · [Phase 2B closeout](docs/PHASE2B_CLOSEOUT.md)

</div>

## 01 — The problem

Retail sales data becomes a biased proxy for demand when products are unavailable. A store with six units in stock may sell six units even when ten customers want to buy one unit each. The four unmet units are invisible in the sales record. A forecasting system trained naively on these observations can underestimate demand and perpetuate stockouts.

StockoutZero AI investigates the following question:

> Can stock-aware probabilistic inference recover a useful estimate of latent demand from incomplete sales observations, quantify uncertainty, and support replenishment decisions without forcing recommendations when evidence is insufficient?

The project targets independent grocery and household-goods retailers as a research prototype, not a validated commercial inventory platform.

## 02 — What is implemented

| Capability | Merged implementation |
|---|---|
| Stockout-aware inference | Stationary censored Poisson maximum likelihood |
| Uncertainty | P10, P50, P90 predictive quantiles and approximate 90% profile-likelihood interval for the mean |
| Evidence-aware behavior | Explicit abstention for unidentifiable histories; no reorder at near-zero boundary estimates |
| Inventory decisions | Lead-time demand target, on-hand adjustment, whole-case rounding |
| Local application | FastAPI, Pydantic request schemas and HTML dashboard |
| Browser demonstration | GitHub Pages with Python/SciPy via Pyodide and Web Worker |
| Research | Six-baseline synthetic evaluation and sequential inventory policy simulation |
| Engineering quality | Pytest, Ruff, mypy and GitHub Actions gates |

## 03 — System architecture

~~~mermaid
flowchart LR
    U["Retail operator / researcher"] --> I["Sales + available stock"]
    I --> L["Local dashboard / FastAPI"]
    I --> W["GitHub Pages / Python Web Worker"]
    L --> M["Censored Poisson engine"]
    W --> P["Same engine snapshot / Pyodide"]
    M --> R["Demand estimate + uncertainty"]
    P --> R
    R --> G{"Eligible estimate?"}
    G -->|Yes| Q["Lead-time P90 / case-pack reorder"]
    G -->|No| A["Abstain / explain insufficient evidence"]
    Q --> H["Human review"]
    subgraph Research["Separate offline research"]
      S["Seeded synthetic inventory histories"] --> B["Six forecasting baselines"]
      B --> E["Forecast errors / inventory costs / coverage"]
    end
~~~

The local service executes the canonical Python model through FastAPI. The static browser demo runs a copy of the same engine using a pinned Pyodide runtime and SciPy, without a remote FastAPI server. The first visit requires network access for runtime assets. The demo is not a merchant deployment.

See the [complete system design](docs/SYSTEM_DESIGN.md) for execution boundaries, sequence diagrams, input/output contracts, statistical flow and research architecture.

## 04 — Mathematical formulation

### Observation model

Let $D_t$ denote latent demand, $A_t$ known sellable inventory and $S_t$ observed sales for day $t$.

$$
S_t = \min(D_t,A_t),\qquad D_t\sim\operatorname{Poisson}(\lambda)
$$

| Observation | Information used by the model |
|---|---|
| $S_t<A_t$, with positive known stock | Exact demand count |
| $S_t=A_t>0$ | Right-censored demand: $D_t\geq A_t$ |
| $A_t=0$ | No information about latent demand |
| Unknown $A_t$ | Excluded from censored likelihood fitting |
| $S_t>A_t$ for known stock | Invalid input |

For usable uncensored rows $U$ and censored rows $C$, the log likelihood is

$$
\ell(\lambda)=\sum_{t\in U}\log P_\lambda(D_t=S_t)
+\sum_{t\in C}\log P_\lambda(D_t\geq A_t).
$$

The engine maximizes this likelihood using bounded scalar optimization with SciPy. Stable log-PMF and log-survival functions represent exact and censored observations respectively.

~~~python
if sales < available:
    total += float(poisson.logpmf(sales, mean))
else:
    total += float(poisson.logsf(available - 1, mean))
~~~

Source: [backend/app/forecast.py](backend/app/forecast.py).

If every usable observation is censored, there is no finite identifiable maximum-likelihood mean under this stationary model. The engine reports insufficient information rather than fabricating a point forecast.

### Two different forms of uncertainty

- **Predictive quantiles:** P10, P50 and P90 of a Poisson distribution evaluated at the fitted mean. These describe modeled daily demand variability.
- **Parameter uncertainty:** an approximate 90% profile-likelihood interval for the fitted mean, using a chi-square likelihood-ratio cutoff.

These outputs are not interchangeable. Neither establishes calibrated prediction coverage on live merchant data.

### Replenishment decision

For supplier lead time $L$, the baseline assumes independent stationary daily Poisson counts. The lead-time demand target is the 90th percentile:

$$
T=F^{-1}_{\operatorname{Poisson}(L\hat\lambda)}(0.90)
$$

With current stock $I$ and case-pack size $k$:

$$
Q=k\left\lceil\frac{\max(0,T-I)}{k}\right\rceil.
$$

The implementation uses the rounded returned mean when computing this target. The rule is a heuristic decision-support baseline, not a proof of cost-optimal purchasing. The operational recommendation does not account for outstanding purchase orders; the separate inventory simulator does. No purchases are performed automatically.

## 05 — Run the interactive demo

Open [StockoutZero AI on GitHub Pages](https://dinesh0401.github.io/StockoutZero-AI/).

Once the browser runtime has loaded, select an example and click **Estimate & recommend**.

| Scenario | Expected behavior |
|---|---|
| Mixed availability | Estimate latent demand and recommend a case-aligned reorder |
| Uncensored history | Fit demand close to the observed sample mean |
| All censored | Return insufficient information and no reorder |
| Invalid sales above known stock | Reject input |
| Change case-pack size | Recompute a whole-case recommendation |

Use fictitious observations. Deployment status and runtime behavior should be checked independently before relying on the public demo. No confidential merchant records are needed.

## 06 — Run locally

Prerequisites: Python 3.11-compatible environment and Git.

~~~powershell
git clone https://github.com/Dinesh0401/StockoutZero-AI.git
cd StockoutZero-AI/backend
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pytest -q
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
~~~

On Linux/macOS, use python3 -m venv .venv and source .venv/bin/activate instead.

- Dashboard: http://127.0.0.1:8000/
- Swagger UI: http://127.0.0.1:8000/docs
- Health: http://127.0.0.1:8000/health

### API contract

| Method | Route | Purpose |
|---|---|---|
| GET | / | Local dashboard |
| GET | /health | Service health |
| POST | /estimate | Fit censored demand |
| POST | /forecast | Alias of estimation |
| POST | /recommend | Demand estimation and reorder |

Example POST /recommend body (fictitious observations):

~~~json
{
  "observations": [
    {"sales": 20, "available_stock": 25},
    {"sales": 10, "available_stock": 10},
    {"sales": 0, "available_stock": 0},
    {"sales": 22, "available_stock": 30}
  ],
  "lead_time_days": 7,
  "on_hand": 10,
  "case_pack": 6
}
~~~

Responses include status, estimated_daily_demand, p10/p50/p90, mean_interval_90, usable and censored counts, warning, and suggested_units. A null recommendation indicates abstention. See the [system design](docs/SYSTEM_DESIGN.md#4-data-contracts) for details.

## 07 — Research methodology and evidence

### Forecasting baselines

1. Historical sales mean
2. Moving average
3. Croston
4. Teunter–Syntetos–Babai (TSB)
5. Uncensored Poisson
6. Censored Poisson

The Phase 2B benchmark uses seeded synthetic demand with separate historical and future windows.

| Experimental dimension | Design |
|---|---|
| History length | 30 and 90 days |
| Future evaluation | Separate 14-day window |
| Demand process | Poisson and Negative Binomial |
| Demand conditions | Low, medium, high; intermittent and non-intermittent |
| Availability | Ample, mixed and severe censoring |
| Smoke matrix | 72 configurations for one seed |
| Forecast measures | MAE, successful-fit coverage, failure rates and bootstrap uncertainty |
| Inventory measures | Purchase, holding and stockout costs; fill rate; fallback and abstention |

The simulator tracks supplier lead time and outstanding purchase orders. Rolling forecasts receive historical observations only, while future latent demand remains evaluator-only. Comparisons use shared cases and paired bootstrap intervals.

The [research protocol](docs/RESEARCH_PROTOCOL.md) specifies the experimental design. The [Phase 2B closeout](docs/PHASE2B_CLOSEOUT.md) records the reviewed implementation, 49 passing Pytest tests at that milestone, and outstanding scientific limitations. This is a historical verification result, not a new test execution or a guarantee of field performance.

No numerical superiority claim is made without a corresponding reproducible experiment.

### Reproduce experiments

From the backend directory:

~~~powershell
python -m research.simulate
python -m research.benchmark
~~~

### Engineering checks

~~~powershell
python -m pytest -q
python -m ruff format --check app research tests
python -m ruff check app research tests
python -m mypy app research
~~~

## 08 — Repository organization

~~~text
StockoutZero-AI/
├── .github/                  # CI configuration
├── backend/
│   ├── app/
│   │   ├── main.py           # FastAPI service and schemas
│   │   ├── forecast.py       # Statistical inference and reorder policy
│   │   └── static/           # Local HTML dashboard
│   ├── research/             # Synthetic experiments and inventory simulation
│   ├── tests/                # Automated verification
│   └── requirements.txt
├── docs/
│   ├── index.html            # GitHub Pages demo
│   ├── demo-worker.js        # Browser Python execution
│   ├── forecast.py           # Published engine snapshot
│   ├── SYSTEM_DESIGN.md      # Architecture and contracts
│   ├── PRODUCT_SPEC.md
│   ├── RESEARCH_PROTOCOL.md
│   ├── PHASE2B_CLOSEOUT.md
│   └── PHASE3_TECHNICAL_DESIGN.md
├── pyproject.toml
└── README.md
~~~

## 09 — Research boundaries and roadmap

The merged model assumes stationary Poisson demand with known availability for usable observations. It does not model seasonal demand, promotions, substitutions, uncertain inventory balances, or hierarchical store/product effects. Sparse and heavily censored data require particular caution.

The [Phase 3 research branch](https://github.com/Dinesh0401/StockoutZero-AI/tree/research/phase-3-hierarchical-demand) and [PR #4](https://github.com/Dinesh0401/StockoutZero-AI/pull/4) contain separate extensions. They are not part of the merged operational forecasting demo.

Future validation includes independent reference comparisons, larger multi-seed experiments, predictive calibration, uncertain-stock inference, calibrated inventory decision policies, POS integration and consented merchant pilots.

**Status:** research prototype with an interactive demonstration. Not production-validated, not a purchasing system, and not a guarantee of zero stockouts.

## 10 — Author and documentation

Dinesh S J — [GitHub profile](https://github.com/Dinesh0401)

- [Product specification](docs/PRODUCT_SPEC.md)
- [System design](docs/SYSTEM_DESIGN.md)
- [Research protocol](docs/RESEARCH_PROTOCOL.md)
- [Phase 2B closeout](docs/PHASE2B_CLOSEOUT.md)
- [Phase 3 technical design](docs/PHASE3_TECHNICAL_DESIGN.md)
