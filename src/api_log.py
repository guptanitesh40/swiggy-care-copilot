"""Part F: send real requests to the locally running API and record them in docs/api_log.md.

1. In one terminal:   uvicorn app:app --host 127.0.0.1 --port 8000
2. In another:        python -m src.api_log
"""
import json
import os
import time

import httpx
import pandas as pd

from src.report import write_section

BASE_URL = "http://127.0.0.1:8000"
START_COMMAND = "uvicorn app:app --host 127.0.0.1 --port 8000"
REPORT = os.path.join("docs", "api_log.md")
CLEAN_ORDERS = os.path.join("data", "processed", "orders_clean.csv")


def order_payload(row):
    d = row.drop(labels=["refund_requested"]).to_dict()
    d["order_date"] = str(d["order_date"])[:10]
    return {k: (v.item() if hasattr(v, "item") else v) for k, v in d.items()}


def build_requests():
    orders = pd.read_csv(CLEAN_ORDERS).set_index("order_id", drop=False)
    valid = [order_payload(orders.loc[o]) for o in ["ORD000266", "ORD000047", "ORD000002"]]
    invalid_order = dict(valid[0], payment_mode="Bitcoin", items_count=0)
    invalid_order.pop("customer_id")
    return [
        ("GET", "/health", None, "service status"),
        ("POST", "/predict-risk", valid[0], "valid: ORD000266 (very late delivery)"),
        ("POST", "/predict-risk", valid[1], "valid: ORD000047"),
        ("POST", "/predict-risk", valid[2], "valid: ORD000002 (on time)"),
        ("POST", "/predict-risk", invalid_order, "INVALID: missing customer_id, unknown payment_mode, items_count 0"),
        ("POST", "/triage", {"text": "my order has not arrived and it is late"}, "valid"),
        ("POST", "/triage", {"text": "Money got debited but the order was not confirmed!!!"}, "valid"),
        ("POST", "/triage", {"text": "I want to change my registered mobile number"}, "valid"),
        ("POST", "/triage", {"text": "   "}, "INVALID: blank text"),
        ("POST", "/ask", {"message": "Hi, I am Aarav from Pune.", "session_id": "demo-1"}, "valid, session demo-1 turn 1"),
        ("POST", "/ask", {"message": "My order ORD000266 was very late.", "session_id": "demo-1"}, "valid, session demo-1 turn 2"),
        ("POST", "/ask", {"message": "How long does a card refund take?", "session_id": "demo-1"}, "valid, session demo-1 turn 3"),
        ("POST", "/ask", {"message": "Where is my order?"}, "INVALID: missing session_id"),
    ]


def main():
    entries = []
    with httpx.Client(base_url=BASE_URL, timeout=60) as client:
        client.get("/health")  # warm-up call, not logged
        for method, path, payload, note in build_requests():
            start = time.perf_counter()
            r = client.request(method, path, json=payload)
            ms = (time.perf_counter() - start) * 1000
            entries.append((method, path, payload, note, r.status_code, r.json(), ms))

    lines = [f"""## 2. Request log

Server started from the repository root with:

```
{START_COMMAND}
```

Requests were sent with `python -m src.api_log` (an `httpx` client on the same machine); the time is the full round trip measured by the client in milliseconds. Every request and response below is the real JSON of that run.

| # | method | endpoint | case | HTTP status | time (ms) |
|---|---|---|---|---|---|
""" + "\n".join(f"| {i} | {m} | `{p}` | {n} | {s} | {ms:.1f} |" for i, (m, p, _, n, s, _, ms) in enumerate(entries, start=1))]
    for i, (method, path, payload, note, status, body, ms) in enumerate(entries, start=1):
        req = "(no body)" if payload is None else json.dumps(payload, indent=2, ensure_ascii=False)
        lines.append(f"""### {i}. {method} {path}: {note}

Request:

```json
{req}
```

Response (HTTP {status}, {ms:.1f} ms):

```json
{json.dumps(body, indent=2, ensure_ascii=False)}
```
""")
    write_section(REPORT, "requests", "\n".join(lines), title="API log (Part F)")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
