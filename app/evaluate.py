import argparse
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx

from app.config import APP_API_KEY, DEFAULT_RETRIEVAL_MODE, DEFAULT_TOP_K


MODES = ("dense", "hybrid", "hybrid_rerank")


def load_cases(eval_path: Path) -> list[dict]:
    cases = []
    for line in eval_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            cases.append(json.loads(line))
    return cases


def percentile(values: list[float], pct: float) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    idx = max(0, math.ceil((pct / 100.0) * len(ordered)) - 1)
    return int(round(ordered[idx]))


def run_ablation(cases: list[dict], top_k: int, out_dir: Path) -> None:
    # Lazy import so live HTTP eval runs do not load local ML models twice.
    from app.store import get_reranker, retrieve_playbook

    # Warm up embedder + cross-encoder once so latency reflects steady-state serving.
    get_reranker()
    retrieve_playbook("renewal\nauto-renewal notice", "renewal", top_k=1, mode="hybrid_rerank")

    in_domain = [c for c in cases if c["expected_status"] == 200 and c.get("expected_source")]
    out_of_domain = [c for c in cases if c.get("expect_pre_llm_abstain")]

    summary_rows = []
    detailed: dict[str, list[dict]] = {}

    for mode in MODES:
        src_at_1 = 0
        hit_at_1 = 0
        hit_at_3 = 0
        mrr_sum = 0.0
        false_abstain = 0
        correct_abstain = 0
        latencies_ms: list[float] = []
        mode_details = []

        for case in in_domain:
            query = f"{case['clause_type']}\n{case['clause_text']}"
            started = time.perf_counter()
            hits, _ = retrieve_playbook(query, case["clause_type"], top_k=top_k, mode=mode)
            elapsed_ms = (time.perf_counter() - started) * 1000
            latencies_ms.append(elapsed_ms)

            expected_src = case["expected_source"]
            expected_chunks = set(case.get("expected_chunk_ids") or [])

            if not hits:
                false_abstain += 1
                rank = None
            else:
                if hits[0]["source"] == expected_src:
                    src_at_1 += 1
                rank = None
                for pos, hit in enumerate(hits, start=1):
                    if hit["source"] == expected_src and (
                        not expected_chunks or hit["chunk_id"] in expected_chunks
                    ):
                        rank = pos
                        break
                if rank == 1:
                    hit_at_1 += 1
                if rank is not None and rank <= 3:
                    hit_at_3 += 1
                if rank is not None:
                    mrr_sum += 1.0 / rank

            mode_details.append(
                {
                    "id": case["id"],
                    "kind": "in_domain",
                    "expected": f"{expected_src}#{sorted(expected_chunks)}",
                    "retrieved": [f"{h['source']}#chunk-{h['chunk_id']}" for h in hits[:3]],
                    "first_match_rank": rank,
                    "latency_ms": round(elapsed_ms, 2),
                }
            )

        for case in out_of_domain:
            query = f"{case['clause_type']}\n{case['clause_text']}"
            started = time.perf_counter()
            hits, _ = retrieve_playbook(query, case["clause_type"], top_k=top_k, mode=mode)
            elapsed_ms = (time.perf_counter() - started) * 1000
            latencies_ms.append(elapsed_ms)

            abstained = len(hits) == 0
            if abstained:
                correct_abstain += 1

            mode_details.append(
                {
                    "id": case["id"],
                    "kind": "out_of_domain",
                    "abstained": abstained,
                    "retrieved": [f"{h['source']}#chunk-{h['chunk_id']}" for h in hits[:3]],
                    "latency_ms": round(elapsed_ms, 2),
                }
            )

        n_in = len(in_domain)
        n_out = len(out_of_domain)
        summary_rows.append(
            {
                "mode": mode,
                "source_at_1": round(src_at_1 / n_in, 4) if n_in else 0.0,
                "hit_at_1": round(hit_at_1 / n_in, 4) if n_in else 0.0,
                "hit_at_3": round(hit_at_3 / n_in, 4) if n_in else 0.0,
                "mrr": round(mrr_sum / n_in, 4) if n_in else 0.0,
                "abstain_acc": round(correct_abstain / n_out, 4) if n_out else 0.0,
                "false_abstain": false_abstain,
                "p50_ms": percentile(latencies_ms, 50),
                "p95_ms": percentile(latencies_ms, 95),
            }
        )
        detailed[mode] = mode_details

    print(
        f"\n{'MODE':<15} {'SRC@1':<8} {'HIT@1':<8} {'HIT@3':<8} "
        f"{'MRR':<8} {'ABSTAIN':<9} {'FALSE_ABST':<11} {'P50_MS':<7} {'P95_MS'}"
    )
    print("-" * 92)
    for row in summary_rows:
        print(
            f"{row['mode']:<15} "
            f"{row['source_at_1']*100:>5.1f}%  "
            f"{row['hit_at_1']*100:>5.1f}%  "
            f"{row['hit_at_3']*100:>5.1f}%  "
            f"{row['mrr']:<8.3f} "
            f"{row['abstain_acc']*100:>6.1f}%  "
            f"{row['false_abstain']:<11} "
            f"{row['p50_ms']:<7} "
            f"{row['p95_ms']}"
        )
    print("-" * 92)

    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_file = out_dir / f"ablation-{stamp}.json"
    out_file.write_text(
        json.dumps({"summary": summary_rows, "details": detailed}, indent=2),
        encoding="utf-8",
    )
    print(f"Saved ablation report to {out_file}\n")


def evaluate_case(client: httpx.Client, base_url: str, case: dict, mode: str) -> dict:
    payload = {
        "clause_text": case["clause_text"],
        "clause_type": case["clause_type"],
        "vendor_name": "Eval Vendor",
        "user_id": "eval-runner",
        "retrieval_mode": mode,
    }
    try:
        resp = client.post(
            f"{base_url}/review",
            headers={"X-API-Key": APP_API_KEY},
            json=payload,
        )
    except httpx.HTTPError as exc:
        return {
            "id": case["id"],
            "passed": False,
            "status": 0,
            "decision": None,
            "escalate": None,
            "citations": [],
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "estimated_cost_usd": 0.0,
            "latency_ms": 0,
            "reasons": [f"http_error: {exc}"],
        }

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
            "completion_tokens": 0,
            "estimated_cost_usd": 0.0,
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
            "completion_tokens": 0,
            "estimated_cost_usd": 0.0,
            "latency_ms": 0,
            "reasons": [],
        }

    body = resp.json()
    decision = body["decision"]
    escalate = body["escalate"]
    citations = [f"{c['source']}#chunk-{c['chunk_id']}" for c in body["citations"]]
    prompt_tokens = body["prompt_tokens"]
    completion_tokens = body["completion_tokens"]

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
        "completion_tokens": completion_tokens,
        "estimated_cost_usd": body.get("estimated_cost_usd", 0.0),
        "latency_ms": body["latency_ms"],
        "reasons": reasons,
    }


def run_e2e(cases: list[dict], base_url: str, mode: str, delay: float, out_dir: Path) -> None:
    results = []
    with httpx.Client(timeout=45.0) as client:
        for index, case in enumerate(cases):
            results.append(evaluate_case(client, base_url, case, mode))
            if delay > 0 and index < len(cases) - 1:
                time.sleep(delay)

    passed = sum(1 for r in results if r["passed"])
    total_prompt = sum(r["prompt_tokens"] for r in results)
    total_completion = sum(r["completion_tokens"] for r in results)
    total_cost = round(sum(r["estimated_cost_usd"] for r in results), 6)
    llm_latencies = [r["latency_ms"] for r in results if r["prompt_tokens"] > 0]
    abstain_latencies = [
        r["latency_ms"] for r in results if r["status"] == 200 and r["prompt_tokens"] == 0
    ]

    print(f"\nMode: {mode}")
    print(f"{'ID':<16} {'PASS':<6} {'STATUS':<7} {'DECISION':<14} {'TOKENS':<8} {'MS':<6} NOTES")
    print("-" * 96)
    for r in results:
        flag = "PASS" if r["passed"] else "FAIL"
        notes = "; ".join(r["reasons"]) if r["reasons"] else ", ".join(r["citations"])
        print(
            f"{r['id']:<16} {flag:<6} {r['status']:<7} {str(r['decision']):<14} "
            f"{r['prompt_tokens']:<8} {r['latency_ms']:<6} {notes}"
        )
    print("-" * 96)
    print(
        f"Summary: {passed}/{len(results)} passed | "
        f"LLM p50={percentile(llm_latencies, 50)}ms p95={percentile(llm_latencies, 95)}ms | "
        f"Abstain p50={percentile(abstain_latencies, 50)}ms | "
        f"Tokens={total_prompt}in/{total_completion}out | Shadow cost=${total_cost:.6f}\n"
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_file = out_dir / f"eval-{mode}-{stamp}.json"
    out_file.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved run report to {out_file}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-file", default="data/evals/clause-review.jsonl")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--out-dir", default="runs")
    parser.add_argument("--mode", default=DEFAULT_RETRIEVAL_MODE, choices=MODES)
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--delay", type=float, default=0.5)
    parser.add_argument("--ablation", action="store_true")
    args = parser.parse_args()

    cases = load_cases(Path(args.eval_file))
    out_dir = Path(args.out_dir)

    if args.ablation:
        run_ablation(cases, args.top_k, out_dir)
    else:
        run_e2e(cases, args.base_url, args.mode, args.delay, out_dir)


if __name__ == "__main__":
    main()
