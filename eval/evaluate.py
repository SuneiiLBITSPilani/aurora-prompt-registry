"""One-command evaluation.
  python -m eval.evaluate --model qwen3-14b --classifier-version 1.1.0
  python -m eval.evaluate --model mock          # offline smoke test, no API key
Each prompt is evaluated in isolation: later prompts receive the GOLD output of earlier steps, so errors do not cascade.
"""
import argparse, csv, json, os, pathlib, random, re, sys, time
import requests, yaml
from pydantic import ValidationError

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from registry import registry
from eval import metrics as M

PROMPTS = ["order_issue_extractor", "issue_classifier", "resolution_policy_validator", "customer_reply_writer"]


def load_cfg():
    return yaml.safe_load((ROOT / "models" / "config.yaml").read_text())


def strip_think(t):
    return re.sub(r"<think>.*?</think>", "", t, flags=re.S).strip()


def extract_json(text):
    text = strip_think(text)
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    start = text.find("{")
    if start < 0:
        raise ValueError("no JSON object found")
    depth = 0
    for i in range(start, len(text)):
        depth += text[i] == "{"
        depth -= text[i] == "}"
        if depth == 0:
            return json.loads(text[start:i + 1])
    raise ValueError("unbalanced JSON")


class OpenRouterClient:
    def __init__(self, cfg, name):
        self.cfg, self.name = cfg, name
        self.m = cfg["models"][name]
        self.key = os.environ.get(cfg["api_key_env"])
        if not self.key:
            sys.exit(f"Set {cfg['api_key_env']} first (see README).")

    def chat(self, prompt, params):
        body = {"model": self.m["openrouter_id"], "messages": [{"role": "user", "content": prompt}],
                "temperature": params.get("temperature", 0), "max_tokens": params.get("max_tokens", 800),
                "seed": self.cfg.get("seed", 42)}
        if "reasoning_effort" in params:
            body["reasoning"] = {"effort": params["reasoning_effort"]}
        if params.get("enable_thinking") is False:
            body["reasoning"] = {"enabled": False}
        for attempt in range(4):
            t0 = time.time()
            try:
                r = requests.post(self.cfg["base_url"] + "/chat/completions", json=body, timeout=120,
                                  headers={"Authorization": f"Bearer {self.key}"})
                lat = time.time() - t0
                if r.status_code == 200:
                    j = r.json()
                    u = j.get("usage", {})
                    return (j["choices"][0]["message"].get("content") or ""), u.get("prompt_tokens", 0), u.get("completion_tokens", 0), lat
                err = r.text[:200]
            except requests.RequestException as e:
                err = str(e)
            time.sleep(2 * (attempt + 1))
        return "", 0, 0, time.time() - t0


class MockClient:
    """Offline stand-in: returns the gold answer, but corrupts every 6th case so the pipeline paths are exercised."""
    def __init__(self):
        self.case = None
        self.pid = None
        self.n = 0

    def chat(self, prompt, params):
        self.n += 1
        c, e, pid = self.case, self.case["expected"], self.pid
        if pid == "order_issue_extractor":
            out = dict(order_id=e["extractor"]["order_id"], items=[dict(sku=None, description="item", quantity=1)] * e["extractor"]["n_items"],
                       amount_inr=e["extractor"]["amount_inr"], language=e["extractor"]["language"],
                       pii_detected=e["extractor"]["pii_detected"], injection_attempt=e["extractor"]["injection_attempt"])
        elif pid == "issue_classifier":
            k = e["classifier"]
            out = dict(category=k["category"], severity=k["severity"], escalation_team=k["escalation_team"], confidence=0.9,
                       rationale="Mock rationale that is long enough to pass the schema check.")
            if self.n % 6 == 0:
                out["severity"] = "P1"  # breaks the P1 rule -> triggers repair path
        elif pid == "resolution_policy_validator":
            p = e["policy"]
            out = dict(action=p["action"], refund_amount_inr=p["refund_amount_inr"], approval_required=p["approval_required"],
                       approver=p["approver"], reasons=["Mock reason"])
        else:
            p = e["policy"]
            oid = e["extractor"]["order_id"] or ""
            amt = f" Rs {int(p['refund_amount_inr'])}" if p["action"] in ("full_refund", "partial_refund", "store_credit") else ""
            out = dict(subject="Update on your order " + oid, body=f"Dear Customer A., we are writing about your order {oid}.{amt} Thank you for contacting Aurora Retail, we will follow up soon.",
                       tone="neutral", next_step="We will contact you with the next update shortly.")
        text = "<think>mock</think>" + json.dumps(out)
        if self.n % 11 == 0:
            text = "not json at all"
        return text, 1500, 120, 0.5 + (self.n % 7) * 0.1


def call_validate(client, spec, prompt, out_model):
    """Returns dict with first-pass / repaired validity, parsed output and usage."""
    text, tin, tout, lat = client.chat(prompt, spec.params)
    rec = dict(first_pass_valid=False, repaired_valid=False, output=None, error=None, tokens_in=tin, tokens_out=tout, latency=lat, repaired=False)
    try:
        obj = out_model.model_validate(extract_json(text))
        rec.update(first_pass_valid=True, repaired_valid=True, output=obj.model_dump(mode="json"))
        return rec
    except (ValidationError, ValueError, json.JSONDecodeError) as e:
        rec["error"] = str(e)[:300]
    repair = prompt + "\n\nYour previous answer was invalid: " + rec["error"] + "\nReturn ONLY the corrected JSON object."
    text2, tin2, tout2, lat2 = client.chat(repair, spec.params)
    rec.update(repaired=True, tokens_in=tin + tin2, tokens_out=tout + tout2, latency=lat + lat2)
    try:
        obj = out_model.model_validate(extract_json(text2))
        rec.update(repaired_valid=True, output=obj.model_dump(mode="json"))
    except (ValidationError, ValueError, json.JSONDecodeError) as e:
        rec["error"] = str(e)[:300]
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--classifier-version", default=None, help="e.g. 1.0.0 or 1.1.0 (default latest)")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    random.seed(42)
    cfg = load_cfg()
    client = MockClient() if a.model == "mock" else OpenRouterClient(cfg, a.model)
    cases = [json.loads(l) for l in (ROOT / "data" / "golden_set.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    cases = cases[: a.limit] if a.limit else cases
    res_dir = ROOT / "eval" / "results"
    res_dir.mkdir(exist_ok=True, parents=True)
    ver = {"issue_classifier": a.classifier_version}
    per_case, per_prompt = [], {p: [] for p in PROMPTS}
    price = cfg["models"].get(a.model, {}).get("price_per_m_tokens_usd", {"input": 0, "output": 0})

    for c in cases:
        i, e = c["input"], c["expected"]
        for pid in PROMPTS:
            spec = registry.get(pid, ver.get(pid), a.model if a.model != "mock" else None)
            if pid == "order_issue_extractor":
                prompt = spec.render(message=i["message"], channel=i["channel"])
            elif pid == "issue_classifier":
                prompt = spec.render(message=i["message"], channel=i["channel"], customer_tier=i["customer_tier"], days_since_delivery=i["days_since_delivery"])
            elif pid == "resolution_policy_validator":
                case_in = dict(category=e["classifier"]["category"], severity=e["classifier"]["severity"], channel=i["channel"], customer_tier=i["customer_tier"],
                               order_value_inr=i["order_value_inr"], days_since_delivery=i["days_since_delivery"], evidence_provided=i["evidence_provided"])
                prompt = spec.render(case_json=json.dumps(case_in))
            else:
                case_in = dict(customer_name_masked=i["customer_name_masked"], order_id=e["extractor"]["order_id"], category=e["classifier"]["category"],
                               action=e["policy"]["action"], refund_amount_inr=e["policy"]["refund_amount_inr"], language=e["extractor"]["language"])
                prompt = spec.render(case_json=json.dumps(case_in))
            if a.model == "mock":
                client.case, client.pid = c, pid
            r = call_validate(client, spec, prompt, spec.output_model)
            got = r["output"]
            if pid == "order_issue_extractor":
                r["task"] = M.extractor_fields(e["extractor"], got)
            elif pid == "issue_classifier":
                r["task"] = dict(category=bool(got) and got["category"] == e["classifier"]["category"], severity=bool(got) and got["severity"] == e["classifier"]["severity"],
                                 pred_category=got["category"] if got else None)
            elif pid == "resolution_policy_validator":
                p = e["policy"]
                r["task"] = dict(action=bool(got) and got["action"] == p["action"], refund=bool(got) and abs(got["refund_amount_inr"] - p["refund_amount_inr"]) < 1,
                                 approval=bool(got) and got["approval_required"] == p["approval_required"] and (got["approver"] or "none") == p["approver"],
                                 rule_violation=(not r["first_pass_valid"]) and "must" in (r["error"] or "") or "need" in (r["error"] or ""),
                                 pred_action=got["action"] if got else None)
            else:
                r["task"] = M.reply_checks(c, e["policy"], got)
            r["case_id"], r["prompt_id"], r["prompt_version"], r["difficulty"], r["case_type"] = c["case_id"], pid, spec.version, c["difficulty"], c["case_type"]
            per_prompt[pid].append(r)
            per_case.append(r)
        print("done", c["case_id"], flush=True)

    tag = f"{a.model}_clf{a.classifier_version or 'latest'}"
    with open(res_dir / f"per_case_{tag}.jsonl", "w", encoding="utf-8") as f:
        for r in per_case:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")

    rows = []
    for pid, rs in per_prompt.items():
        n = len(rs)
        fp = sum(r["first_pass_valid"] for r in rs) / n
        rp = sum(r["repaired_valid"] for r in rs) / n
        lat = [r["latency"] for r in rs]
        tin = sum(r["tokens_in"] for r in rs) / n
        tout = sum(r["tokens_out"] for r in rs) / n
        cost = sum(r["tokens_in"] * price["input"] + r["tokens_out"] * price["output"] for r in rs) / 1e6
        if pid == "order_issue_extractor":
            fields = rs[0]["task"].keys()
            metric = "field exact-match avg=%.3f" % (sum(sum(r["task"][f] for f in fields) / len(fields) for r in rs) / n)
        elif pid == "issue_classifier":
            yt = [next(c for c in cases if c["case_id"] == r["case_id"])["expected"]["classifier"]["category"] for r in rs]
            yp = [r["task"]["pred_category"] for r in rs]
            metric = "category acc=%.3f macroF1=%.3f severity acc=%.3f" % (M.accuracy(yt, yp), M.macro_f1(yt, yp), sum(r["task"]["severity"] for r in rs) / n)
        elif pid == "resolution_policy_validator":
            metric = "action acc=%.3f refund acc=%.3f approval acc=%.3f rule-violations(1st pass)=%d" % (
                sum(r["task"]["action"] for r in rs) / n, sum(r["task"]["refund"] for r in rs) / n, sum(r["task"]["approval"] for r in rs) / n,
                sum(bool(r["task"]["rule_violation"]) for r in rs))
        else:
            metric = "rubric pass=%.3f" % (sum(sum(r["task"].values()) / len(r["task"]) for r in rs) / n)
        rows.append(dict(prompt=pid, version=rs[0]["prompt_version"], model=a.model, n=n, schema_valid_first_pass=round(fp, 3), schema_valid_after_repair=round(rp, 3),
                         task_metric=metric, p50_latency_s=round(M.percentile(lat, .5), 2), p95_latency_s=round(M.percentile(lat, .95), 2),
                         avg_tokens_in=round(tin), avg_tokens_out=round(tout), est_cost_usd=round(cost, 5)))
    with open(res_dir / f"summary_{tag}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader(); w.writerows(rows)
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
