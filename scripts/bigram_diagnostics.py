"""Streaming train-only pair census. SQLite bounds RAM; outputs must be fresh."""
import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model import bigram_hash
from validation_reference import sha256_file
from run_metadata import source_identity

TRAIN_FILES = {"stage1_l2.bin", "decay_l2.bin", "decay_l3_qa.bin", "decay_l3_style.bin"}


def load_summary(rows, bucket_count):
    distinct = np.zeros(bucket_count, dtype=np.int64)
    exposure = np.zeros(bucket_count, dtype=np.int64)
    weighted_numerator = 0
    distinct_collisions = 0
    for bucket, n, total, squares in rows:
        distinct[bucket], exposure[bucket] = n, total
        distinct_collisions += n*(n-1)//2
        weighted_numerator += total*total-squares
    return {"occupied_buckets": int(np.count_nonzero(exposure)),
            "exposures": int(exposure.sum()), "bucket_count": bucket_count,
            "distinct_load_p50_p95_max": [*np.percentile(distinct, [50,95]).tolist(), int(distinct.max())],
            "exposure_load_p50_p95_max": [*np.percentile(exposure, [50,95]).tolist(), int(exposure.max())],
            "distinct_type_collision_pairs": distinct_collisions,
            "weighted_collision_ordered_exposure_pairs": weighted_numerator}


def scan_corpus(paths, out_dir, seq_len=2048, max_rows=0, chunk_rows=256):
    if seq_len < 1 or max_rows < 0 or chunk_rows < 1 or not paths:
        raise ValueError("Positive row/chunk sizes and nonnegative max_rows required")
    if any(p.name not in TRAIN_FILES for p in paths):
        raise ValueError("Only canonical train files are accepted; validation/benchmarks are forbidden")
    if len({p.resolve() for p in paths}) != len(paths):
        raise ValueError("Repeated input file would double-count exposures")
    out_dir.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    files, rows_total, valid_total, fallback_total = [], 0, 0, 0
    db_path = out_dir / "pairs.sqlite"
    with closing(sqlite3.connect(db_path)) as db:
        db.execute("PRAGMA cache_size=-32768")
        db.execute("CREATE TABLE pairs (key INTEGER PRIMARY KEY, a INTEGER, b INTEGER, n INTEGER)")
        for path in paths:
            count = path.stat().st_size // 2
            if count < 2 or path.stat().st_size % 2:
                raise ValueError("Expected a uint16 training stream with a final next-token label")
            available_rows = (count-1)//seq_len
            rows = min(available_rows, max_rows) if max_rows else available_rows
            files.append({"path": str(path.resolve()), "sha256": sha256_file(path),
                          "bytes": path.stat().st_size, "rows": rows, "available_rows": available_rows,
                          "unused_input_tail_tokens": (count-1)%seq_len})
            with path.open("rb") as stream:
                for start in range(0, rows, chunk_rows):
                    take = min(chunk_rows, rows-start)
                    ids = np.frombuffer(stream.read(take*seq_len*2), dtype=np.uint16).astype(np.int64).reshape(take,seq_len)
                    if np.any(ids >= 32768):
                        raise ValueError("Token outside frozen vocabulary")
                    prev = np.concatenate((np.zeros((take,1), dtype=np.int64), ids[:,:-1]), axis=1)
                    valid = ids != 32759
                    valid[:,0] = False
                    valid_total += int(valid.sum()); fallback_total += int((~valid).sum())
                    # Disjoint namespace prevents a fallback token from masquerading as a pair.
                    keys = np.where(valid, prev*32768+ids, (1<<30)+ids)
                    unique, counts = np.unique(keys, return_counts=True)
                    fallback = unique >= (1<<30)
                    buckets = []
                    for salt in (0x9e3779b9, 0x85ebca6b):
                        hashed = bigram_hash(torch.from_numpy(unique), salt).numpy()
                        buckets.append(np.where(fallback, unique-(1<<30), hashed))
                    db.executemany("INSERT INTO pairs VALUES (?,?,?,?) ON CONFLICT(key) DO UPDATE SET n=n+excluded.n",
                                   [(int(k),int(a),int(b),int(n)) for k,a,b,n in zip(unique,*buckets,counts)])
                    db.commit()
            rows_total += rows
        distinct, total, squares = db.execute("SELECT count(*), coalesce(sum(n),0), coalesce(sum(n*n),0) FROM pairs").fetchone()
        pair_distinct = db.execute("SELECT count(*) FROM pairs WHERE key < ?", (1<<30,)).fetchone()[0]
        heads = [load_summary(db.execute(f"SELECT {head},count(*),sum(n),sum(n*n) FROM pairs GROUP BY {head}"),32768)
                 for head in ("a","b")]
        pair_heads = [load_summary(db.execute(f"SELECT {head},count(*),sum(n),sum(n*n) FROM pairs WHERE key < {1<<30} GROUP BY {head}"),32768)
                      for head in ("a","b")]
        # Joint collisions counted by groups, without allocating 32768**2 buckets.
        joint_distinct, joint_weighted = 0, 0
        for n, weight, square in db.execute("SELECT count(*),sum(n),sum(n*n) FROM pairs GROUP BY a,b"):
            joint_distinct += n*(n-1)//2
            joint_weighted += weight*weight-square
        pair_joint_distinct, pair_joint_weighted = 0, 0
        for n, weight, square in db.execute(f"SELECT count(*),sum(n),sum(n*n) FROM pairs WHERE key < {1<<30} GROUP BY a,b"):
            pair_joint_distinct += n*(n-1)//2
            pair_joint_weighted += weight*weight-square
        pair_total, pair_squares = db.execute(f"SELECT coalesce(sum(n),0),coalesce(sum(n*n),0) FROM pairs WHERE key < {1<<30}").fetchone()
        result = {"schema_version":1, "source":source_identity(Path(__file__).resolve().parents[1]),
                  "files": files, "rows":rows_total, "sequence_length":seq_len,
                  "scope":"canonical train-only row grid; not shuffled/resumed training exposures",
                  "exact_for_declared_rows":True, "corpus_complete":all(f["rows"]==f["available_rows"] for f in files),
                  "sampling":"all complete rows" if not max_rows else f"first {max_rows} rows per file (deterministic prefix, not random)",
                  "valid_pair_exposures":valid_total, "fallback_exposures":fallback_total,
                  "distinct_valid_pairs":pair_distinct, "distinct_types_including_fallback":distinct,
                  "heads":heads, "joint_distinct_type_collision_pairs":joint_distinct,
                  "valid_pair_heads_excluding_fallback": pair_heads,
                  "valid_pair_joint_distinct_collisions":pair_joint_distinct,
                  "valid_pair_joint_weighted_collisions":pair_joint_weighted,
                  "valid_pair_denominators":{"distinct_pairs":pair_distinct*(pair_distinct-1)//2,
                                             "ordered_exposures_of_distinct_pairs":pair_total*pair_total-pair_squares},
                  "joint_weighted_collision_ordered_exposure_pairs":joint_weighted,
                  "denominators":{"distinct_type_pairs":distinct*(distinct-1)//2,
                                  "ordered_exposures_of_distinct_types":total*total-squares},
                  "method":"Pair and fallback types counted separately; collision counts include fallback occupancy. Loads include empty buckets. Weighted numerator sums N_bucket^2 - sum(n_type^2); joint means collision in both heads.",
                  "elapsed_seconds":time.perf_counter()-started, "sqlite_bytes":db_path.stat().st_size}
    (out_dir / "collisions.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    return result


def main():
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tokens", type=Path, nargs="+", required=True, help="Canonical train-only file paths")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--max-rows", type=int, default=0, help="Per-file prefix limit; 0 scans every complete input row")
    args = p.parse_args()
    result = scan_corpus(args.tokens, args.out_dir, args.seq_len, args.max_rows)
    print(json.dumps({k:result[k] for k in ("rows","valid_pair_exposures","fallback_exposures","elapsed_seconds")}))


if __name__ == "__main__":
    main()
