# StockoutZero AI — System Design

**Scope:** merged Phase 2B forecasting engine and GitHub Pages browser demonstration. Phase 3 research is tracked separately in [PR #4](https://github.com/Dinesh0401/StockoutZero-AI/pull/4).

## 1. Architecture and execution boundaries

The forecasting engine is a stateless numerical service. A request contains historical daily observations and optional replenishment constraints. The engine estimates one stationary latent demand mean and returns uncertainty, warnings and (when eligible) a suggested reorder. No database, merchant identity, purchasing integration or background model-training service is required by this merged implementation.

The local and browser demos use the same Python algorithm, but have different execution paths.

~~~mermaid
flowchart LR
    U["Store operator / researcher"]
    subgraph Local["Local application — Python server"]
      L["HTML dashboard / Swagger UI"] -->|"HTTP JSON"| API["FastAPI + Pydantic"]
      API --> F["forecast.py"]
      F --> S["SciPy optimization and Poisson statistics"]
      S --> F
      F --> API
      API -->|"JSON result"| L
    end
    subgraph Browser["GitHub Pages — visitor browser"]
      P["Static HTML dashboard"] -->|"Validated JSON message"| W["Web Worker"]
      CDN["Pinned Pyodide 0.27.7 CDN"] -->|"Runtime + SciPy"| W
      W --> B["forecast.py snapshot"]
      B -->|"Calculated result"| W
      W -->|"Result message"| P
    end
    U --> L
    U --> P
    F -. "Source snapshot" .-> B
~~~

The browser demonstration does not call FastAPI. It downloads the Python runtime and SciPy, then evaluates user inputs locally in a worker. The copied source is based on commit a440b21052cae048f5e81a8921f3d675559e2fd5. Keep it synchronized and verify numerical parity if the canonical model changes.

## 2. Functional requirements

| Requirement | Current behavior |
|---|---|
| Input contract | Nonnegative integer sales; known nonnegative integer availability or null |
| Validation | Reject sales exceeding known availability |
| Censoring | Distinguish exact counts, positive-stock sell-outs, and uninformative rows |
| Estimation | Fit stationary Poisson mean using censored likelihood |
| Uncertainty | P10/P50/P90 predictive quantiles and approximate 90% profile-likelihood mean interval |
| Decision support | Lead-time P90 target minus on-hand stock, rounded up to case packs |
| Abstention | No reorder for non-estimated status, including all-censored and near-zero boundary estimates |
| User interaction | Local dashboard/API or browser-hosted demo; human review of recommendation |

## 3. Request and inference sequence

~~~mermaid
sequenceDiagram
    actor Operator
    participant UI as Dashboard
    participant Runtime as FastAPI or browser worker
    participant Model as Censored Poisson engine
    Operator->>UI: Enter observations and inventory constraints
    UI->>Runtime: Submit estimation request
    Runtime->>Model: Validate and classify observations
    alt No usable exact observation
        Model-->>Runtime: insufficient_information
        Runtime-->>UI: No reorder recommendation
    else Identifiable history
        Model->>Model: Optimize censored log likelihood
        Model->>Model: Calculate quantiles and mean interval
        Model->>Model: Evaluate status and reorder eligibility
        Model-->>Runtime: Estimates, diagnostics and recommendation
        Runtime-->>UI: Display result and warnings
    end
    UI-->>Operator: Review decision manually
~~~

## 4. Data contracts

Example request for POST /recommend (fictitious data):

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

| Response field | Interpretation |
|---|---|
| status | estimated, boundary_estimate or insufficient_information |
| estimated_daily_demand | Fitted mean, rounded to two decimal places, or null |
| p10, p50, p90 | Integer predictive quantiles at the fitted mean |
| mean_interval_90 | Approximate profile-likelihood interval for the mean; not a predictive interval |
| usable_observations | Known positive-stock rows |
| censored_observations | Positive-stock rows with sales equal to available stock |
| warning | Sparse history, censoring or insufficient-information diagnostic |
| suggested_units | Case-aligned nonnegative quantity, or null on abstention |

Local API returns HTTP 422 for caught input ValueErrors; unexpected numerical failures are not evidence of a valid forecast. The browser demo has input size limits, load/request timeouts and explicit runtime failure states.

## 5. Statistical computation and decision flow

~~~mermaid
flowchart TD
    A["Daily sales and available stock"] --> V{"Valid counts?"}
    V -->|No| E["Reject invalid input"]
    V -->|Yes| C["Exclude zero or unknown stock"]
    C --> I{"At least one uncensored usable row?"}
    I -->|No| X["Abstain: insufficient information"]
    I -->|Yes| L["Combine exact log-PMF and censored log-survival"]
    L --> M["Bounded scalar likelihood optimization"]
    M --> Q["Predictive quantiles + profile likelihood interval"]
    Q --> B{"Status is estimated?"}
    B -->|No| X2["Return diagnostics; no reorder"]
    B -->|Yes| T["Lead-time demand P90 target"]
    T --> R["Subtract on-hand stock; round shortage to case packs"]
    R --> H["Recommendation for human review"]
~~~

See [README](../README.md#mathematical-formulation) for the likelihood and decision equations.

## 6. Separate research evaluation architecture

~~~mermaid
flowchart LR
    G["Seeded Poisson / Negative Binomial generator"] --> C["Sales censored by simulated availability"]
    C --> H["30 / 90 day historical observations"]
    H --> B["Six baseline estimators"]
    G --> F["Separate 14-day latent future demand"]
    B --> E["Paired forecasting evaluation"]
    F --> E
    B --> I["Sequential inventory policy simulator"]
    I --> O["Costs, fill rate, fallback and abstention"]
    E --> R["MAE, coverage, failures, bootstrap intervals"]
~~~

Future latent demand is evaluator-only, not a feature available to forecasters. Inventory-policy simulations track outstanding orders and lead times. They are distinct from the simpler operational P90 reorder rule.

## 7. Engineering and deployment constraints

- Local development: Python 3.11-compatible tooling, FastAPI, Uvicorn, NumPy, SciPy and Pydantic.
- GitHub Pages: static docs directory; no hosted Python API. CDN access, WebAssembly support and browser resources are required.
- Data handling: the merged model does not persist inputs. Browser demo loads third-party runtime assets; use fictitious observations only.
- Numerical limitations: bounded optimization, near-zero estimates, heavy censoring and model misspecification require further robustness checks.
- Production hardening remains open: request limits at the server, authentication, tenant isolation, operational monitoring, integration with POS/supplier systems, independent model validation and actual merchant pilots.
- The Phase 3 branch is not the deployed Phase 2B engine. Its hierarchical and uncertain-inventory work must not be advertised as operational functionality.

## 8. Verification and reproduction

See [research protocol](RESEARCH_PROTOCOL.md), [Phase 2B closeout](PHASE2B_CLOSEOUT.md), and [README](../README.md) for commands and evidence boundaries. The closeout documents 49 passing tests at that milestone, not a fresh run for this documentation commit.

For browser acceptance: verify runtime loading, mixed and uncensored input, all-censored abstention, invalid sales rejection, case-pack alignment, and browser/native numerical parity. A GitHub Pages deployment record alone does not verify these behaviors.
