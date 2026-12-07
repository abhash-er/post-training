"""Build one extra mix of the Prelude ratio study: Excellent-Instruct 75% +
synthetic EU over the 35-language set WITHOUT Georgian (34 languages).

Reuses the pools and the nested sampling of build_mixes.py, so every language
takes a prefix of the same fixed shuffle as the 35-language mix (r12); only
the per-language allocation grows from 1/35 to 1/34 of the EU part.
The Dolci 75% + synthetic 12-language mix (r02) has no Georgian, so it is
reused as is. Run inside the training container (see build_mix_no_georgian.slurm).
"""
import glob
import os
import sys

import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_mixes as bm  # noqa: E402

DROP = {"ka"}


def main():
    eu35 = sorted(os.path.basename(d) for d in glob.glob(f"{bm.ROOT}/hf_release/synthgen-35lang-if/data/*"))
    assert len(eu35) == 35 and "ka" in eu35, eu35
    eu34 = [lang for lang in eu35 if lang not in DROP]
    cap = min(bm.ENGLISH_CAP, pq.read_metadata(f"{bm.OUT}/pools/dolci_en.parquet").num_rows)
    name = "prelude-base-sft_en-excellent-instruct-75pct_eu-synthetic-34lang-noka"
    if os.path.exists(f"{bm.OUT}/mixes/{name}.parquet"):
        print(f"{name}: already built", flush=True)
        return
    print(f"cap = {cap:,}; languages ({len(eu34)}): {' '.join(eu34)}", flush=True)
    print(bm.build_mix((name, "excellent_instruct", 0.75, "synthetic", eu34, cap)), flush=True)


if __name__ == "__main__":
    main()
