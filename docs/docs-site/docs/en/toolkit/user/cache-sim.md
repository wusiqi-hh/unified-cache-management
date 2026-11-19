# cache-sim

The `cache-sim` tool replays KV-cache block-access traces against pluggable
eviction policies. Use it to measure how much of a workload's block reuse a
given cache capacity can absorb, to compare policies, and to plan how much
cache to provision for a target hit rate.

It is pure Python standard library: no accelerator, no UCM native backend, and
no third-party packages are required to run it.

## Use cases

- **Measure reuse before sizing a deployment.** `analyze` reports the reuse
  ratio, byte reuse ratio, cold-reference count, and the reuse-distance
  distribution. A cache of capacity `c` blocks hits every reference whose reuse
  distance is `< c`, so the reuse-distance histogram is a policy-agnostic
  sizing guide.
- **Choose an eviction policy.** `simulate` replays the same trace against LRU,
  FIFO, ARC, LIRS-style frequency policies, GDSF, and the optimal offline
  oracle, so you can see which policy best matches your workload's recency and
  frequency structure.
- **Find the capacity for a target hit rate.** `plan` sweeps capacities to
  build hit-rate curves, marks the knee (diminishing returns), and — with
  `--target-hit-rate` — reports the smallest capacity that reaches it.

## Trace formats

A trace is a sequence of block-access records. Four formats are supported and
auto-detected by extension; `--format` overrides.

| Format   | Example |
| --- | --- |
| `jsonl`  | `{"block_id": "blk-000042", "kind": "read", "size": 180224, "timestamp": 1}` |
| `csv`    | header row `block_id,kind,size,timestamp` |
| `blocks` | one block id per line (implicit READ of size 1) |
| `ucm`    | `1 read blk-000042 180224` |

Field aliases are accepted for the key columns: `block_id`/`hash`/`id`/`key`,
`kind`/`op`/`type` (`read`/`load`/`get`, `write`/`dump`/`store`, `prefetch`,
`delete`), `size`/`bytes`, `timestamp`/`ts`/`time`.

## Commands

### analyze

```bash
ucm-toolkit run cache-sim analyze trace.jsonl
ucm-toolkit run cache-sim analyze trace.jsonl --json
```

### simulate

```bash
ucm-toolkit run cache-sim simulate trace.jsonl --policy lru --policy arc --capacity 4096
```

`--policy` and `--capacity` may repeat. Without `--capacity`, the default is
half the working set. `--byte-level` switches from block-level (every block =
1 unit) to byte-level (capacity is bytes, using each record's `size`).

### plan

```bash
ucm-toolkit run cache-sim plan trace.jsonl --policy lru --policy arc \
  --steps 32 --target-hit-rate 0.9
ucm-toolkit run cache-sim plan trace.jsonl --policy lru --csv -o curve.csv
```

### gen

```bash
ucm-toolkit run cache-sim gen zipf -o trace.jsonl blocks=4096 accesses=100000 skew=1.1
ucm-toolkit run cache-sim gen prefix-reuse -o conv.jsonl conversations=500
```

Generators: `zipf`, `working-set`, `prefix-reuse`, `scan`, `mixed`.

### list-policies

```bash
ucm-toolkit run cache-sim list-policies
```

## Policies

`lru`, `fifo`, `clock`, `random`, `slru`, `2q`, `arc`, `lfu`, `lfuda`,
`gdsize`, `gdsf`, and `belady` (Bélády's optimal offline oracle, an upper
bound). All policies are exact in block-level mode. In `--byte-level` mode,
`arc`, `2q` and `slru` budget their internal segments by block count, so prefer
the size-aware policies (`lru`, `fifo`, `lfu`, `lfuda`, `gdsize`, `gdsf`,
`belady`) when block sizes vary.
