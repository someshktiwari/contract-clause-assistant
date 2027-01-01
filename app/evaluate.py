import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import httpx

from app.config import APP_API_KEY


def load_cases(eval_path: Path) -> list[dict]:
    cases = []
    for line in eval_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            cases.append(json.loads(line))
    return cases


def evaluate_case(client: httpx.Client, base_url: str, case: dict) -> dict:
    payload = {
        "clause_text": case["clause_text"],
        "clause_type": case["clause_type"],
        "vendor_name": "Eval Vendor",
        "user_id": "eval-runner",
    }
    resp = client.post(
        f"{base_url}/review",
        headers={"X-API-Key": APP_API_KEY},
        json=payload,
    )

    reasons: list[str] = []
    if resp.status_code != case["expected_status"]:
        reasons.append(f"status={resp.status_code} (expected {case['expected_status']})")
        return {
            "id": case["id"],
            "passed": False,
            "status": resp.status_code,
            "decision": None,
            "escalate": None,
            "citations": [],
            "prompt_tokens": 0,
            "latency_ms": 0,
            "reasons": reasons,
        }

    if resp.status_code != 200:
        return {
            "id": case["id"],
            "passed": True,
            "status": resp.status_code,
            "decision": "blocked",
            "escalate": None,
            "citations": [],
            "prompt_tokens": 0,
            "latency_ms": 0,
            "reasons": [],
        }

    body = resp.json()
    decision = body["decision"]
    escalate = body["escalate"]
    citations = [f"{c['source']}#chunk-{c['chunk_id']}" for c in body["citations"]]
    prompt_tokens = body["prompt_tokens"]

    if decision not in case["expected_decisions"]:
        reasons.append(f"decision={decision} (expected {case['expected_decisions']})")
    if escalate != case["expected_escalate"]:
        reasons.append(f"escalate={escalate} (expected {case['expected_escalate']})")
    if case["expected_source"]:
        if not any(c["source"] == case["expected_source"] for c in body["citations"]):
            reasons.append(f"missing citation for {case['expected_source']}")
    if case.get("expect_pre_llm_abstain") and prompt_tokens > 0:
        reasons.append(
            f"failed pre-LLM abstention (called LLM with {prompt_tokens} prompt_tokens)"
        )

    return {
        "id": case["id"],
        "passed": len(reasons) == 0,
        "status": resp.status_code,
        "decision": decision,
        "escalate": escalate,
        "citations": citations,
        "prompt_tokens": prompt_tokens,
        "latency_ms": body["latency_ms"],
        "reasons": reasons,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-file", default="data/evals/clause-review.jsonl")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--out-dir", default="runs")
    args = parser.parse_args()

    cases = load_cases(Path(args.eval_file))
    results = []

    with httpx.Client(timeout=30.0) as client:
        for case in cases:
            results.append(evaluate_case(client, args.base_url, case))

    passed = sum(1 for r in results if r["passed"])
    print(f"\n{'ID':<16} {'PASS':<6} {'STATUS':<7} {'DECISION':<14} {'TOKENS':<8} {'MS':<6} NOTES")
    print("-" * 92)
    for r in results:
        flag = "PASS" if r["passed"] else "FAIL"
        notes = "; ".join(r["reasons"]) if r["reasons"] else ", ".join(r["citations"])
        print(
            f"{r['id']:<16} {flag:<6} {r['status']:<7} {str(r['decision']):<14} "
            f"{r['prompt_tokens']:<8} {r['latency_ms']:<6} {notes}"
        )
    print("-" * 92)
    print(f"Summary: {passed}/{len(results)} passed\n")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_file = out_dir / f"eval-{stamp}.json"
    out_file.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved run report to {out_file}")


if __name__ == "__main__":
    main()
