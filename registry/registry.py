"""File-based prompt registry. Usage: registry.get("issue_classifier", version="1.1.0", model="qwen3-14b")"""
import importlib, json, pathlib
import yaml
from jinja2 import Environment, StrictUndefined

PROMPT_DIR = pathlib.Path(__file__).parent / "prompts"
_env = Environment(undefined=StrictUndefined, trim_blocks=False, lstrip_blocks=False)


def _semver(v):
    return tuple(int(x) for x in v.split("."))


def _load_class(path):
    mod, cls = path.rsplit(".", 1)
    return getattr(importlib.import_module(mod), cls)


class PromptSpec:
    def __init__(self, data, model=None):
        self.data = data
        self.model = model
        for k in ("id", "version", "owner", "description", "task_type", "default_params", "changelog", "created_at"):
            setattr(self, k, data[k])
        self.input_model = _load_class(data["input_schema"])
        self.output_model = _load_class(data["output_schema"])
        self.template = data["template"]
        self.few_shots = data.get("few_shots", [])

    @property
    def params(self):
        """default_params merged with the model-specific variant (if any)."""
        p = dict(self.data["default_params"])
        variant = self.data.get("model_variants", {}).get(self.model, {}) if self.model else {}
        p.update(variant)
        return p

    def output_schema_json(self):
        return json.dumps(self.output_model.model_json_schema(), separators=(",", ":"))

    def render(self, **variables):
        ctx = dict(variables)
        ctx.setdefault("few_shots", self.few_shots)
        ctx.setdefault("output_json_schema", self.output_schema_json())
        return _env.from_string(self.template).render(**ctx)


def list_prompts():
    out = {}
    for f in sorted(PROMPT_DIR.glob("*.yaml")):
        d = yaml.safe_load(f.read_text(encoding="utf-8"))
        out.setdefault(d["id"], []).append(d["version"])
    return {k: sorted(v, key=_semver) for k, v in out.items()}


def get(prompt_id, version=None, model=None):
    versions = list_prompts().get(prompt_id)
    if not versions:
        raise KeyError(f"unknown prompt id: {prompt_id}")
    version = version or versions[-1]
    path = PROMPT_DIR / f"{prompt_id}__{version}.yaml"
    if not path.exists():
        raise KeyError(f"{prompt_id} has no version {version}; available: {versions}")
    return PromptSpec(yaml.safe_load(path.read_text(encoding="utf-8")), model=model)
