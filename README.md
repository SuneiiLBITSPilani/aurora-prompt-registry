# Aurora Retail Order-Issue Prompt Registry (PCAM ZG516, Assignment 2, Part B)

A versioned prompt registry with Pydantic-validated I/O, a 26-case golden set, and cross-model evaluation on open-weight models.

## Use case
Omnichannel customer care at a masked retailer ("Aurora Retail"): messages about order issues arrive from web, app, store, marketplace and call centre. Four chained prompts turn each message into a decision and a reply:
`order_issue_extractor -> issue_classifier -> resolution_policy_validator -> customer_reply_writer`.

## Setup
```
pip install -r requirements.txt
export OPENROUTER_API_KEY=your_key      # Colab: os.environ["OPENROUTER_API_KEY"] = "..."
```

## Reproduce the evaluation (ONE command per model)
```
python evaluate.py --model gpt-oss-20b --classifier-version 1.1.0
python evaluate.py --model qwen3-14b --classifier-version 1.1.0
python evaluate.py --model deepseek-r1-distill-qwen-14b --classifier-version 1.1.0
python evaluate.py --model qwen3-14b --classifier-version 1.0.0     # version comparison
python token_count.py                                               # proves >=4,000 tokens
```
Fixed settings: temperature 0 (reply writer 0.2), seed 42. Results go to `eval/results/` (per-case JSONL + summary CSV). `--model mock` is an offline smoke test only; do not report it.

## Registry API
```
from registry import registry
spec = registry.get("issue_classifier", version="1.1.0", model="qwen3-14b")
prompt = spec.render(message="...", channel="web", customer_tier="gold", days_since_delivery=2)
spec.params   # default_params merged with the model variant
```

## Layout
registry/prompts/*.yaml (5 files: 4 prompts, classifier has 1.0.0 and 1.1.0), registry/registry.py, schemas/models.py, data/golden_set.jsonl, data/DATA_STATEMENT.md, eval/, models/config.yaml, token_count.py.

## AI-assistant declaration
An AI assistant was used to generate boilerplate code and a first draft of the prompts and golden cases. The author reviewed, edited and is responsible for the business rules, golden set and analysis.
