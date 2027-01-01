"""Prompts for the parallel-prompt synthetic EU-12 arm (transfer ablation, layer 2).

Takes the translated arm's prompts: for each of the 12 languages the rows that r13
(Excellent 75% + translated EU-12) draws from `pools/translated/{lang}`, in r13's own
order (the fixed shuffle `build_mixes.order` with key `translated/{lang}`), followed by
the next rows of the same shuffle as a margin for the judge / dedupe / 4k-token losses.
Only the first user turn is kept (r13 trains on the rows as they are, 96% of them are
single-turn). Output, one file per language:

    datasets/prelude_ratio_study/parallel_prompts/{lang}.jsonl
    {"id": "<lang>:<dolci id>", "lang": lang, "rank": i, "in_r13": bool, "generated_prompt": str}

`generated_prompt` is the key synthgen's `generate --mode response` reads.
Usage (MN5 login node, or anywhere with PRS_ROOT set):
    python3 export_parallel_prompts.py [--margin 1.5] [--langs de fr] [--limit N] [--out DIR]
"""
import argparse
import json
import os

import pyarrow.parquet as pq

import build_mixes as bm

EU12 = ["cs", "de", "el", "es", "fi", "fr", "it", "nl", "pl", "ro", "sv", "uk"]
R13_ROWS = 1_936_222
R13_EN = round(R13_ROWS * 0.75)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--margin", type=float, default=1.5, help="rows exported per language = margin x r13 share")
    ap.add_argument("--langs", nargs="*", default=EU12)
    ap.add_argument("--limit", type=int, default=None, help="cap rows per language (smoke)")
    ap.add_argument("--out", default=f"{bm.OUT}/parallel_prompts")
    a = ap.parse_args()
    alloc = bm.split_even(R13_ROWS - R13_EN, EU12)
    os.makedirs(a.out, exist_ok=True)
    summary = {}
    for lang in a.langs:
        t = pq.read_table(f"{bm.OUT}/pools/translated/{lang}.parquet", columns=["id", "messages"])
        share = alloc[lang]
        n_want = min(len(t), round(share * a.margin))
        if a.limit:
            n_want = min(n_want, a.limit)
        idx = bm.order(len(t), f"translated/{lang}")[:n_want]   # r13's rows are idx[:share]
        ids, msgs = t.column("id").to_pylist(), t.column("messages").to_pylist()
        kept = dropped = 0
        with open(f"{a.out}/{lang}.jsonl", "w") as f:
            for rank, i in enumerate(idx):
                users = [m["content"] for m in msgs[i] if m["role"] == "user"]
                if not users or not users[0].strip():
                    dropped += 1
                    continue
                f.write(json.dumps({"id": ids[i], "lang": lang, "rank": rank, "in_r13": rank < share,
                                    "generated_prompt": users[0]}, ensure_ascii=False) + "\n")
                kept += 1
        summary[lang] = {"pool": len(t), "r13_share": share, "exported": kept, "dropped_no_user_turn": dropped}
        print(f"{lang}: pool {len(t):,}, r13 share {share:,}, exported {kept:,}, dropped {dropped}", flush=True)
    json.dump(summary, open(f"{a.out}/_summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
