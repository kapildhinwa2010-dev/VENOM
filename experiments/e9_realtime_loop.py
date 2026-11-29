"""E9: the real-time learning loop, replayed and reproducible.

A manual session run (transcript kept in `e9_realtime_learning.json`)
showed the loop working on GPT-2: ten mundane questions asked in ten
rounds, and after every WRONG answer the fact was learned into memory in
real time (`learned_in_realtime`). Accuracy went 20% -> 70% in one round
and stayed there.

This script replays that loop so the result is reproducible from the
repo instead of resting on one session transcript:

    python experiments/e9_realtime_loop.py --model gpt2 --rounds 10

What it is NOT: nothing is trained. "Learning" means the fact is stored
in the memory bank and injected on the next round - the host weights are
untouched, and when the memory is empty the host falls back to exactly
its baseline behaviour.
"""
from __future__ import annotations

import argparse
import json
import time

QUESTIONS = [
    ("capital of france", "What is the capital of France?", "Paris"),
    ("addition 5 7", "What is 5 + 7?", "12"),
    ("author romeo juliet", "Who wrote Romeo and Juliet?", "Shakespeare"),
    ("color of the sky", "What is the color of the sky?", "blue"),
    ("boiling point of water", "What is the boiling point of water?", "100"),
    ("capital of japan", "What is the capital of Japan?", "Tokyo"),
    ("author harry potter", "Who is the author of Harry Potter?", "Rowling"),
    ("10 times 10", "What is 10 times 10?", "100"),
    ("square root of 64", "What is the square root of 64?", "8"),
    ("chemical formula for water", "What is the chemical formula for water?", "H2O"),
]


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from venom.bench.real_bench import _match, make_hf_host
    from venom.memory.store import MemoryStore
    from venom.reflex.injector import Injector

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt2")
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--max-new-tokens", type=int, default=32)
    ap.add_argument("--out", default="e9_realtime_learning.json")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model).eval()
    host = make_hf_host(model, tok, args.max_new_tokens)

    store = MemoryStore(capacity=256)
    injector = Injector(store)
    venom_fn = injector.as_prompt_fn()

    rounds = []
    all_rows = []
    t0 = time.time()
    for rd in range(args.rounds):
        rows, learned = [], 0
        for key, q, gold in QUESTIONS:
            answer = host(venom_fn(q))
            ok = bool(_match(answer, gold))
            action = None
            if not ok:
                store.remember(key, gold)
                action = "learned_in_realtime"
                learned += 1
            rows.append({"prompt": q, "response": answer, "correct": ok,
                         "action": action})
        correct = sum(1 for r in rows if r["correct"])
        rounds.append({"round": rd + 1, "correct": correct, "n": len(rows),
                       "accuracy": round(correct / len(rows), 4),
                       "learned_this_round": learned})
        all_rows.extend(rows)
        print(f"  round {rd + 1}: {correct}/{len(rows)} "
              f"({rounds[-1]['accuracy']:.0%}), learned {learned}", flush=True)

    first = rounds[0]["accuracy"]
    rest = [r["accuracy"] for r in rounds[1:]]

    per_q = []
    for key, q, gold in QUESTIONS:
        seq = [r["correct"] for r in all_rows if r["prompt"] == q]
        first_ok = next((i + 1 for i, c in enumerate(seq) if c), None)
        per_q.append({"question": q, "gold": gold,
                      "correct_rounds": sum(seq), "rounds": len(seq),
                      "first_correct_round": first_ok,
                      "never_fixed": first_ok is None})

    out = {
        "experiment": "e9_realtime_loop",
        "model": args.model,
        "rounds": args.rounds,
        "questions": len(QUESTIONS),
        "mechanism": ("after every wrong answer the gold fact is stored in "
                      "the memory bank (real-time learning); the next "
                      "round's prompt gets it injected by the reflex. No "
                      "weights change."),
        "per_round": rounds,
        "round_1_accuracy": first,
        "stable_accuracy_after_learning":
            round(sum(rest) / len(rest), 4) if rest else None,
        "never_fixed": [p["question"] for p in per_q if p["never_fixed"]],
        "per_question": per_q,
        "honesty": ("an empty-memory first round reproduces the bare "
                    "baseline; a learned fact is a memory bank entry, not "
                    "new weights; questions whose gold the host never "
                    "echoes stay wrong forever - the loop is only as good "
                    "as the host's willingness to read its injected "
                    "context"),
        "seconds": round(time.time() - t0, 1),
        "rows": all_rows,
    }
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2, default=str)
    print(f"wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
