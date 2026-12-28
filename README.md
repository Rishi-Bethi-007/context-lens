# context-lens

Tells you **where** your LLM agent's memory breaks, **at what token count**, and **how to fix it**.

```
pip install reguliq-diagnostics
```

![209 tests passing](https://img.shields.io/badge/tests-209%20passing-brightgreen) ![MIT](https://img.shields.io/badge/license-MIT-blue)

---

## Key finding: Claude Haiku is anchored to the beginning

The common picture of long-context failure is "lost in the middle": models recall the start and the end, and miss the middle. When I probed Claude Haiku with context-lens, I got a different shape.

| Needle position in context | Retrieval accuracy |
|---|---|
| 10–15% | **83%** |
| Every other position tested | 25% or less |

**How it was measured:** needle-in-a-haystack probes planted across a grid of positions and context lengths, each answer scored against the expected value (see `context_lens/engine/measurement.py`).

**What it means for agent builders:** with this model, anything the agent must not forget (instructions, key facts, tool results it relies on) belongs near the start of the context, not at the end. context-lens flags this pattern as `beginning_anchored` and suggests where to move things.

---

## Quickstart

```python
from context_lens.engine.measurement import measure_context_health
from context_lens.reporter import Reporter

# 1. Probe your agent's context window
result = measure_context_health(
    agent_name="my-rag-agent",
    haystack=my_background_text,
    needle="The Q3 revenue was $4.2M",
    question="What was Q3 revenue?",
    expected="4.2M",
)

# 2. Run all 6 classifiers
report = Reporter().run(result)

# 3. View results
report.summary()            # terminal output
report.save("report.html")  # open in a browser
```

---

## What it finds

| Pattern | What it means | Severity |
|---|---|---|
| `beginning_anchored` | Model retrieves facts only from the first 15% of the context | HIGH |
| `cliff_detector` | Accuracy drops more than 20% between adjacent token counts | HIGH |
| `distractor_confusion` | Near-miss facts in the context cause wrong answers | HIGH |
| `tool_burial` | Accuracy collapses after the 3rd+ sequential tool call | MEDIUM |
| `instruction_drift` | System-prompt constraints weaken over conversation turns | MEDIUM |
| `recency_bias` | Model ignores everything except the last 20% of the context | MEDIUM |

---

## Demo

### RegulIQ (production LangGraph agent): healthy

> Instrumented with real LangGraph callbacks. Peak context: 965 tokens.
> At that scale, Claude retrieves with 100% accuracy.

```
context-lens: ReguliQ
  score: A  |  mean accuracy: 100.0%  |  5 classifiers run
  no patterns detected, context health looks good
```

[View reguliq_report.html](examples/reguliq_report.html)

### Synthetic unhealthy agent: degradation detected

> Beginning-anchored retrieval plus a cliff at 30K tokens.

```
context-lens: my-rag-agent (synthetic)
  score: F  |  mean accuracy: 35.0%  |  5 classifiers run
  cliff: 30,000 tokens
  4 pattern(s) detected:
    [MEDIUM] beginning_anchored  conf=0.50
    [MEDIUM] cliff_detector      conf=0.58
    [HIGH  ] tool_burial         conf=0.62
    [HIGH  ] instruction_drift   conf=0.62
```

[View unhealthy_report.html](examples/unhealthy_report.html)

---

## How it works

```mermaid
flowchart TD
    G[Your LangGraph agent] --> I[LangGraphInstrumentor<br/>captures token counts per node]
    I --> M[measure_context_health<br/>plants probes at each position × token count]
    M --> R[MeasurementResult<br/>accuracy by position and by token count]
    R --> C[Reporter.run<br/>6 classifiers + A–F grade]
    C --> H[report.html<br/>self-contained, no CDN]
```

### Code layout

```
context_lens/
├── engine/
│   ├── probes.py          # needle-in-a-haystack probe injection
│   ├── measurement.py     # sweeps positions × token counts → MeasurementResult
│   └── snapshots.py       # ContextSnapshot capture for live agents
├── classifiers/           # 6 pattern detectors, each with detect() + recommend()
├── instrumentation/
│   └── langgraph.py       # LangGraphInstrumentor: wraps any compiled graph
├── reporter.py            # Reporter.run() → ReportData (score + recommendations)
└── report/
    ├── renderer.py        # ReportData → self-contained HTML
    └── template.html      # SVG charts, no external dependencies
```

---

## Installation

```bash
pip install reguliq-diagnostics                  # core: probes, classifiers, HTML report
pip install "reguliq-diagnostics[langgraph]"     # LangGraph instrumentation
pip install "reguliq-diagnostics[dev]"           # development
```

> The import name is `context_lens`.

---

## Running the demos

```bash
python examples/unhealthy_agent_demo.py          # synthetic, no API key needed
python examples/reguliq_demo.py                  # needs API keys + the RegulIQ repo
python examples/reguliq_demo.py --synthetic      # RegulIQ baseline, no API calls
```

---

## Development

```bash
uv venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
uv pip install -e ".[dev,langgraph]"

pytest tests/ -v --cov=context_lens
uv build
```

---

## License

MIT
