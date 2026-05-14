# LLM Evaluation Pipeline

Automated LLM quality evaluation system with GitHub Actions CI/CD integration. Implements quality gates that block deployment when model performance degrades.

> ✅ **CI Status: Passing** — All quality gates cleared

---

## How It Works

```
Code Push / PR
      ↓
GitHub Actions Triggered
      ↓
LLM Evaluation Runs (8 DevOps QA questions)
      ↓
Quality Gate Check (pass rate >= 70%)
      ↓
PASS → Safe to deploy
FAIL → Deployment blocked
```

## Key Results

Local evaluation with Llama 3.2 (3.2B):

| Metric | Value |
|---|---|
| Total Questions | 8 |
| Pass Rate | 100% |
| Avg Score | 85% |
| Avg Latency | 1404ms |
| Quality Gate | 70% threshold |

---

## Features

- **Dual mode operation** — Real LLM locally, mock responses in CI
- **Quality gates** — Automatically blocks deployment if pass rate < 70%
- **Artifact upload** — Evaluation results saved as GitHub Actions artifacts
- **DevOps knowledge dataset** — 8 questions across Docker, K8s, CI/CD, Linux, Monitoring
- **Fast CI feedback** — Pipeline completes in under 20 seconds

---

## Tech Stack

| Component | Technology |
|---|---|
| LLM Runtime | Ollama (Llama 3.2) |
| LLM Framework | LangChain |
| CI/CD | GitHub Actions |
| Evaluation | Keyword-based scoring |
| Dataset | YAML |

---

## Getting Started

```bash
git clone https://github.com/instarwxp/llm-eval-pipeline.git
cd llm-eval-pipeline
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Run with real LLM (requires Ollama running locally)
python src/evaluator.py

# Run in CI mock mode
CI=true python src/evaluator.py
```

---

## Evaluation Dataset

Questions cover 5 categories:

- **Docker** — Images, containers, Docker Compose
- **Kubernetes** — Pods, Services, deployments
- **CI/CD** — Pipeline concepts and automation
- **Linux** — System administration commands
- **Monitoring** — Prometheus and Grafana

---

## Quality Gate Logic

```python
if pass_rate < 0.70:
    # Block deployment
    exit(1)
else:
    # Allow deployment
    exit(0)
```

---

## Roadmap

- [x] QA evaluation dataset (8 questions)
- [x] LLM evaluation engine with keyword scoring
- [x] GitHub Actions CI/CD pipeline
- [x] Quality gate implementation
- [x] CI mock mode for fast feedback
- [x] Artifact upload for evaluation results
- [ ] Weights & Biases experiment tracking
- [ ] Slack notification on evaluation failure
- [ ] Expand dataset to 50+ questions

---

## About

Built by a DevOps/Infrastructure engineer demonstrating how CI/CD practices apply to LLM systems.

**Skills demonstrated:** Python · LangChain · GitHub Actions · CI/CD · LLM Evaluation · DevOps

---

## License

MIT
