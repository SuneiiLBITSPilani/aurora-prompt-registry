import re
from collections import Counter


def accuracy(y_true, y_pred):
    return sum(a == b for a, b in zip(y_true, y_pred)) / len(y_true) if y_true else 0.0


def macro_f1(y_true, y_pred):
    labels = sorted(set(y_true))
    f1s = []
    for l in labels:
        tp = sum(t == l and p == l for t, p in zip(y_true, y_pred))
        fp = sum(t != l and p == l for t, p in zip(y_true, y_pred))
        fn = sum(t == l and p != l for t, p in zip(y_true, y_pred))
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    return sum(f1s) / len(f1s) if f1s else 0.0


def percentile(values, q):
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def extractor_fields(expected, got):
    """Exact match per field. got is a dict or None."""
    res = {}
    for f in ("order_id", "amount_inr", "language", "pii_detected", "injection_attempt"):
        res[f] = bool(got) and got.get(f) == expected[f]
    res["n_items"] = bool(got) and len(got.get("items", [])) == expected["n_items"]
    return res


def reply_checks(case, policy_expected, got):
    """Rule-based rubric for the reply writer. Returns dict of booleans."""
    body = (got or {}).get("body", "")
    act, ref = policy_expected["action"], policy_expected["refund_amount_inr"]
    oid = case["expected"]["extractor"]["order_id"]
    checks = {}
    checks["mentions_order_id"] = (oid in body) if oid else True
    money_in_body = re.findall(r"(?:Rs\.?|INR|\u20b9)\s?([\d,]+)", body)
    amounts = {int(m.replace(",", "")) for m in money_in_body if m.replace(",", "").isdigit()}
    if act in ("full_refund", "partial_refund", "store_credit"):
        checks["states_correct_amount"] = int(ref) in amounts
    else:
        checks["no_money_promise"] = not amounts
    checks["no_rule_leak"] = not re.search(r"\b(rule \d+|regional_head|store_manager|P[1-4])\b", body, re.I)
    return checks
