# Aurora Retail Order-Issue Prompt Registry (PCAM ZG516, Assignment 2, Part B)

A versioned prompt registry with Pydantic-validated I/O, a 28-case golden set, and cross-model evaluation on open-weight models.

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
python evaluate.py --model deepseek-v3 --classifier-version 1.1.0
python evaluate.py --model qwen3-14b --classifier-version 1.0.0     # version comparison
python token_count.py                                               # proves >=4,000 tokens
```
Fixed settings: temperature 0 (reply writer 0.2), seed 42. Results go to `eval/results/` (per-case JSONL + summary CSV). `--model mock` is an offline smoke test only; do not report it.


## Models
All inference is through OpenRouter hosted endpoints (provider default quantisation, no local hardware): gpt-oss-20b (OpenAI), qwen3-14b (Qwen) and deepseek-v3 (`deepseek/deepseek-chat-v3-0324`, DeepSeek). The originally planned DeepSeek-R1-Distill-Qwen-14b was retired by OpenRouter during the project and was replaced by DeepSeek-V3. See `models/config.yaml`.

## Results on the 28-case golden set (classifier v1.1.0)
| Metric | gpt-oss-20b | qwen3-14b | deepseek-v3 |
|---|---|---|---|
| Extractor field match | 0.988 | 0.976 | 0.982 |
| Classifier category accuracy | 1.000 | 1.000 | 0.964 |
| Classifier severity accuracy | 0.857 | 0.643 | 0.857 |
| Policy action accuracy | 1.000 | 0.929 | 0.964 |
| Policy approval accuracy | 0.893 | 0.893 | 0.857 |
| Reply rubric pass | 0.952 | 0.940 | 0.988 |
| First-pass schema validity (all prompts) | 1.000 | 1.000 | 1.000 |

Classifier version comparison on qwen3-14b: v1.0.0 category 0.929, severity 0.714; v1.1.0 category 1.000, severity 0.643.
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
An AI assistant was used to generate boilerplate code and a first draft of the prompts and golden cases. The author reviewed all golden cases, rewrote five customer messages (G01, G06, G11, G12, G19) and added two cases (G27, G28). The author is responsible for the business rules, golden set and analysis.
