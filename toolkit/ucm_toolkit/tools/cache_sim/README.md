# cache-sim

Trace-driven KV-cache reuse and capacity-planning simulator for UCM.

`cache-sim` replays a block-access trace — the sequence of KV-cache block hashes
an inference engine looks up and dumps to the unified cache — to answer three
questions before you size or tune a deployment:

1. **How much reuse does my workload have?** (`analyze`)
2. **Which eviction policy gives the best hit rate?** (`simulate`)
3. **How much cache do I need to hit a target hit rate?** (`plan`)

It is pure Python standard library, so it runs anywhere a trace file can be
produced: no accelerator, no UCM native backend, no third-party packages.

## Install / run

`cache-sim` is mounted as a top-level `ucm-toolkit` tool:

```sh
ucm-toolkit run cache-sim --help
ucm-toolkit run cache-sim list-policies
```

The package is `ucm_toolkit.tools.cache_sim`, importable directly:

```python
from ucm_toolkit.tools.cache_sim.cli import main
raise SystemExit(main(["analyze", "trace.jsonl"]))
```

## Trace formats

A trace is a sequence of block-access records. Four formats are supported and
auto-detected by extension; `--format` overrides.

| Format   | Example |
| --- | --- |
| `jsonl`  | `{"block_id": "blk-000042", "kind": "read", "size": 180224, "timestamp": 1}` |
| `csv`    | header row `block_id,kind,size,timestamp` |
| `blocks` | one block id per line (implicit READ of size 1) |
| `ucm`    | `1 read blk-000042 180224` |

Recognised keys/aliases: `block_id`/`hash`/`id`/`key`, `kind`/`op`/`type`
(`read`/`load`/`get`, `write`/`dump`/`store`, `prefetch`, `delete`),
`size`/`bytes`, `timestamp`/`ts`/`time`.

## Commands

### analyze

```sh
ucm-toolkit run cache-sim analyze trace.jsonl
ucm-toolkit run cache-sim analyze trace.jsonl --json
```

Reports accesses, unique blocks (working set), reuse ratio, byte reuse ratio,
cold references, mean/median/p90/max reuse distance and a reuse-distance
histogram. Reuse distance is the raw material for cache sizing: a cache of
capacity `c` hits every reference whose reuse distance is `< c`.

### simulate

```sh
ucm-toolkit run cache-sim simulate trace.jsonl --policy lru --policy arc --capacity 4096
```

Replays the trace against the listed policies and prints hit rate, byte hit
rate, and hit/miss counts. `--capacity` may repeat to compare sizes, or be
omitted to default to half the working set. `--byte-level` uses record byte
sizes (capacity is bytes) instead of block-level (every block = 1 unit).

### plan

```sh
ucm-toolkit run cache-sim plan trace.jsonl --policy lru --policy arc \
  --steps 32 --target-hit-rate 0.9
ucm-toolkit run cache-sim plan trace.jsonl --policy lru --csv -o curve.csv
```

Sweeps capacity from 1 up to the working set (geometric grid), prints a
hit-rate curve per policy with the knee (point of diminishing returns) marked,
and — with `--target-hit-rate` — the smallest capacity that reaches it.

### gen

```sh
ucm-toolkit run cache-sim gen zipf -o trace.jsonl blocks=4096 accesses=100000 skew=1.1
ucm-toolkit run cache-sim gen prefix-reuse -o conv.jsonl conversations=500
```

Generates a deterministic synthetic trace. Generators: `zipf`, `working-set`,
`prefix-reuse`, `scan`, `mixed`. Generator parameters are passed as
`key=value` pairs; the schema (names, types, defaults) is
`ucm_toolkit.tools.cache_sim.synthetic.generator_schema("<kind>")`.

### list-policies

```sh
ucm-toolkit run cache-sim list-policies
```

## Policies

`lru`, `fifo`, `clock`, `random`, `slru`, `2q`, `arc`, `lfu`, `lfuda`,
`gdsize`, `gdsf`, and `belady` (Bélády's offline OPT oracle, used as an upper
bound). `belady` requires the full trace, so `simulate`/`plan` construct it
with look-ahead automatically.

All policies are exact in block-level mode (the default — KV-cache blocks are
uniform size). In `--byte-level` mode, `arc`, `2q` and `slru` treat capacity as
a block count for their internal segment budgeting, so prefer the size-aware
policies (`lru`, `fifo`, `lfu`, `lfuda`, `gdsize`, `gdsf`, `belady`) when block
sizes vary.