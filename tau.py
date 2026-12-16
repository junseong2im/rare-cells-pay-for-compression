"""Noise threshold tau of the methods section (sec:stats), computed from the result files.

tau is the 90th percentile (NumPy's default linear interpolation) of |D(seed 0) - D(seed 1)| within each split,
taken over the nine rare-type contrasts of Table loss and the first 17 contrasts of Table paired:
26 contrasts x 3 splits = 78 values per atlas. The script checks that the rounded values equal paper_tables.TAU
and also prints tau without the two added RQ norm variants. It writes nothing.
Usage (WSL): ~/ieee-venv/bin/python -I tau.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I drops the script dir
import paper_tables as T  # noqa: E402

EXTRAS = ("rq", "scgpt", "extra", "fix", "scann", "resid", "scim", "rrscann", "lut256", "floatlut", "floatlut8",
          "review", "rev2")  # same add-on files as paper_tables.main
ADDED_RQ_NORMS = ("RQ Ncqint8", "RQ Nfloat")


def seed_gaps(rs: dict, a: str, b: str) -> list[float]:
    """Per split, how much the rare-type difference a - b changes between the two seeds."""
    def diff(split: int, seed: int) -> float:
        t = rs[(split, seed)]
        rare = t[t.bin == T.RARE]
        return rare[f"{a}|acc"].mean() - rare[f"{b}|acc"].mean()
    return [abs(diff(s, 0) - diff(s, 1)) for s in range(3)]


def main() -> None:
    loss = [(f"{sp}|{m}|{b}", T.EXACT[sp]) for sp, m, b in T.LOSS]
    pairs = T.PAIRS[:17]
    assert len(loss) == 9 and len(pairs) == 17
    no_rq = [p for p in pairs if not any(n in p[0] for n in ADDED_RQ_NORMS)]
    for atlas, cfg in T.ATLASES.items():
        rs = T.scmap_fix(T.runs(cfg["c3"], "c3", EXTRAS))
        gaps = [g for a, b in loss + pairs for g in seed_gaps(rs, a, b)]
        gaps_no_rq = [g for a, b in loss + no_rq for g in seed_gaps(rs, a, b)]
        assert len(gaps) == 78, len(gaps)
        tau = float(np.quantile(gaps, 0.9))
        print(f"{atlas}: tau = {tau:.4f} over {len(gaps)} values; "
              f"without the added RQ norms {np.quantile(gaps_no_rq, 0.9):.4f} over {len(gaps_no_rq)}")
        assert round(tau, 3) == T.TAU[atlas], f"{atlas}: computed {tau:.4f}, paper_tables.TAU {T.TAU[atlas]}"
    print("rounded tau matches paper_tables.TAU")


if __name__ == "__main__":
    main()
