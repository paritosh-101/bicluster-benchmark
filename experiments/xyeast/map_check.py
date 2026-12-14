"""PREREG 8 A5 stop rule: share of yeast ORF names that map to the SGD GAF (symbol or synonym column).

Usage: PYTHONPATH=src $PY -m experiments.xyeast.map_check   -> results/xyeast/orf_mapping.csv
"""
import gzip
import os

import pandas as pd

from experiments.e1.common import ROOT

YEAST_DIR = os.path.join(os.path.dirname(ROOT), "biclustlib", "biclustlib", "datasets", "data", "yeast_benchmark")
GAF = os.path.join(ROOT, "data", "go", "sgd.gaf.gz")


def gaf_names(aspect=None):
    """Every GAF symbol (col 3) and synonym (col 11) on lines of the given aspect (None = all)."""
    out = set()
    with gzip.open(GAF, "rt") as fh:
        for line in fh:
            if line.startswith("!"):
                continue
            c = line.rstrip("\n").split("\t")
            if aspect is None or c[8] == aspect:
                out |= {c[2]} | set(c[10].split("|"))
    return out


def main():
    names, bp = gaf_names(), gaf_names("P")
    rows, every = [], set()
    for f in sorted(os.listdir(YEAST_DIR)):
        df = pd.read_csv(os.path.join(YEAST_DIR, f), sep=r"\s+", header=0, index_col=[0, 1])
        orfs = [str(o).strip() for o in df.index.get_level_values(1)]
        every |= set(orfs)
        rows.append(dict(dataset=f.split(".")[0], n=len(orfs), mapped=sum(o in names for o in orfs),
                         mapped_bp=sum(o in bp for o in orfs)))
    t = pd.DataFrame(rows)
    t.loc[len(t)] = dict(dataset="ALL_ROWS", n=t.n.sum(), mapped=t.mapped.sum(), mapped_bp=t.mapped_bp.sum())
    t.loc[len(t)] = dict(dataset="ALL_UNIQUE", n=len(every), mapped=sum(o in names for o in every),
                         mapped_bp=sum(o in bp for o in every))
    t["frac"], t["frac_bp"] = t.mapped / t.n, t.mapped_bp / t.n
    t.to_csv(os.path.join(ROOT, "results", "xyeast", "orf_mapping.csv"), index=False)
    print(t.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
