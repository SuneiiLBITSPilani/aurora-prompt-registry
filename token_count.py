"""Counts tokens per prompt (template + few-shots, with input placeholders empty). Proves >= 4,000 total and >= 500 each.
Uses the Qwen3 tokenizer if available (pip install transformers); falls back to tiktoken, then to a words*1.35 estimate."""
import sys
from registry import registry

def make_counter():
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-14B")
        return "Qwen/Qwen3-14B tokenizer", lambda s: len(tok.encode(s))
    except Exception:
        pass
    try:
        import tiktoken
        enc = tiktoken.get_encoding("o200k_base")
        return "tiktoken o200k_base (gpt-oss family)", lambda s: len(enc.encode(s))
    except Exception:
        return "estimate (words x 1.35)", lambda s: int(len(s.split()) * 1.35)

DUMMY = dict(message="", channel="web", customer_tier="standard", days_since_delivery=0, case_json="")

if __name__ == "__main__":
    name, count = make_counter()
    print("Tokenizer:", name)
    latest_total, rows = 0, []
    for pid, versions in registry.list_prompts().items():
        for v in versions:
            n = count(registry.get(pid, v).render(**DUMMY))
            rows.append((pid, v, n))
    print(f"{'prompt':32s}{'version':10s}tokens")
    for pid, v, n in rows:
        print(f"{pid:32s}{v:10s}{n}")
    latest = {}
    for pid, v, n in rows:
        latest[pid] = n
    print("Total (latest version of each prompt):", sum(latest.values()))
    print("Total (all versions):", sum(n for _, _, n in rows))
    ok = sum(latest.values()) >= 4000 and all(n >= 500 for n in latest.values())
    print("PASS (>=4000 total, each >=500)" if ok else "FAIL")
    sys.exit(0 if ok else 1)
