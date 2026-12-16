"""Rebuild the DAWG tabulations and run index from the repository archives (Python 3.9+)."""

import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, stdev
from short_codes import short_codes, SOURCE
from tradeoffs import frontier, tradeoffs
from confirmation import confirmation, confirmation_sources, BLOCKS, DENSE
from decoder_studies import decoder_studies

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
DATA = HERE.parents[1] / "results"
EXT = DATA / "dawg_ext"
ORIG = DATA / "dawg_original"
runs = [json.loads(x) for x in (EXT / "runs.jsonl").read_text().splitlines()]
data = {}
ledger = defaultdict(Counter)
tags = defaultdict(set)
tex = []
seeds = (7, 1234, 2025)
for r in runs:
    key = (r["scale"] + "_" + r["label"], r["seed"])
    assert key not in data and r["name"] == f"{key[0]}__s{key[1]}"
    data[key] = r
    if r["status"] == "done":
        if r["steps"] == 6104:
            assert r["full_val"]["tokens"] == 999424 and r["summary"]["last"]["step"] == 6104
            assert r["full_val"]["checkpoint"].endswith("/final.pt")
            category = "full"
        else:
            assert r["steps"] == r["summary"]["last"]["step"] == 20
            category = "probe"
    else:
        category = r["failure"]["reason"]
        assert category in ("nonfinite", "deferred")
    ledger[r["config"]["model"]["layers"]][category] += 1
    r["outcome"] = category

assert len({k[0] for k in data}) == 171
totals = Counter(r["outcome"] for r in runs)
assert totals == {
    "full": 220,
    "probe": 3,
    "nonfinite": 24,
    "deferred": 4,
}
hashes = {
    tuple(
        r["config"]["data_provenance"]["splits"][s]["sha256_uint16_le"] for s in ("train", "val")
    )
    for r in runs
    if r["outcome"] == "full"
}
assert len(hashes) == 1
print("SHA256 train, validation:", *hashes.pop())


def tab(name, rows):
    tex.append("\\newcommand{\\" + name + "}{%")
    for row in rows:
        tex.append(row if isinstance(row, str) else " & ".join(map(str, row)) + r" \\")
    tex.append("}")


def get(tag, key, seed=1234):
    r = data[key, seed]
    tags[r["name"]].add(tag)
    return r


def loss(tag, key, seed=1234):
    return get(tag, key, seed)["full_val"]["val_nll"]


def losses(tag, key, ss=seeds):
    return [loss(tag, key, s) for s in ss]


def paired(x, y):
    assert len(x) == len(y)
    return [a - b for a, b in zip(x, y)]


def estimate(x):
    return f"{mean(x):.4f}" + (rf" $\pm$ {stdev(x):.4f}" if len(x) > 1 else "")


def interval(x):
    assert len(x) == 3
    h = 4.30265273 * stdev(x) / math.sqrt(3)
    return mean(x) - h, mean(x) + h


def counts(key, tag):
    return get(tag, key)["config"]["counts"]


def table_split(c):
    local = c["low_rank_parameters"] + c["decoder_residual_parameters"]
    shared = c["generator_parameters"] - c["decoder_residual_parameters"]
    assert c["seed_parameters"] + local + shared == c["stored_blocks"]
    return c["seed_parameters"], shared, local


main = "s24_dawg_dr07"
base = main + "_recurrent"
tuned = main + "_lr6e4_all2x"
best = main + "_lr6e4_glr2e-2_alr2e-2"
tie = "s24_tied_lr16"
control = tie + "_lr6e4"
small = "s24_dawg_sub1_recurrent"
small_tuned = "s24_dawg_sub1_lr6e4_all2x"
generator = "s24_share_iso_d64_r0_nores_gfp32"
generator16 = "s24_dawg_d16_r0_b8"
dense = "s24_dense"
narrow = "s24_dense_w448_lr6e4"
hybrid = "s12_dawg_d32_r16_b8"
pure = "s12_dawg_d56_r0_b8"
wide = "s24_share_iso_d48_r12"
mid = "s24_share_iso_d32_r21"
tab(
    "OutcomeRows",
    [
        (
            k,
            v["full"],
            v["probe"],
            v["nonfinite"],
            v["deferred"],
            sum(v.values()),
        )
        for k, v in sorted(ledger.items())
    ],
)

tab(
    "OutcomeTotal",
    [
        (
            r"\textbf{Total}",
            *(totals[k] for k in ("full", "probe", "nonfinite", "deferred")),
            len(runs),
        )
    ],
)
budgets = []
for label, key in [
    ("12, hybrid", hybrid + "_recurrent"),
    ("12, no adapters", pure + "_recurrent"),
    ("24, main", base),
    ("24, compact", small),
    ("24, wider codes", wide),
    ("24, generator only", generator),
]:
    c = counts(key, "budget")
    z, shared, local = table_split(c)
    budgets.append(
        (
            label,
            f"{z:,}",
            f"{shared:,}",
            f"{local:,}",
            f"{c['stored_blocks']:,}",
            f"{100 * local / c['stored_blocks']:.1f}",
        )
    )
tab("BudgetRows", budgets)

rows = []
for item in [
    ("Dense", dense, seeds),
    ("Tied", "s24_tied", seeds),
    ("DAWG, generator only", generator, [1234]),
    ("Tied + LoRA, rank 8", "s24_tied_lr8", seeds),
    ("Tied + LoRA, rank 16", tie, seeds),
    ("DAWG, main", base, seeds),
    ("DAWG, compact", small, seeds),
    None,
    ("Tied, higher base rate", "s24_tied_lr6e4", [1234]),
    ("Tied + LoRA, rank 8", "s24_tied_lr8_lr6e4", [1234]),
    ("Tied + LoRA, rank 16", control, seeds),
    (r"\textbf{DAWG, main}", tuned, seeds),
    ("DAWG, compact", small_tuned, [1234]),
    ("Narrow dense, width 448", narrow, [1234]),
]:
    if item is None:
        rows.append(r"\midrule")
        continue
    model, key, ss = item
    c = counts(key, "comparison")
    rows.append(
        (
            model,
            f"{c['stored_blocks'] / 1e6:.2f}",
            f"{c['stored'] / 1e6:.2f}",
            f"{c['stored_blocks'] / 12596224:.2f}",
            len(ss),
            estimate(losses("comparison", key, ss)),
        )
    )
tab("ComparisonRows", rows)
x, y, z = [losses("paired", key) for key in (tuned, control, dense)]
delta = paired(y, x)
print(
    "Main difference, SD, t, CI:",
    mean(delta),
    stdev(delta),
    mean(delta) * math.sqrt(3) / stdev(delta),
    interval(delta),
)
default_delta = paired(losses("paired", tie), losses("paired", base))
tab(
    "SeedRows",
    [(s, *(f"{v:.5f}" for v in row)) for s, *row in zip(seeds, x, y, delta, default_delta, z)],
)
for key1, key2 in [(tie, base), ("s24_tied_lr8", base), ("s24_tied", small), (tuned, dense)]:
    d = paired(losses("paired", key1), losses("paired", key2))
    print(key1, key2, mean(d), stdev(d), d)

# Tag the d=16 generator-only control reported in Section 4 and the tutorial.
assert round(loss("comparison", generator16), 4) == 4.4691
assert counts(generator16, "comparison")["stored_blocks"] == 3_294_656
# Ensure the d=64 generator-only control keeps its storage tag in run-index.csv.
counts(generator, "storage")

ablation = []
for label, prefix in [
    ("12, hybrid", hybrid),
    ("12, no adapters", pure),
    ("24, main", main),
    ("24, compact", "s24_dawg_sub1"),
]:
    rec, direct, none = [
        losses("transition", prefix + "_" + m) for m in ("recurrent", "direct", "none")
    ]
    diff = paired(direct, rec)
    ablation.append(
        (
            label,
            *(f"{mean(v):.4f}" for v in (rec, direct, none)),
            estimate(paired(none, rec)),
            estimate(diff),
        )
    )
    print(label, "direct minus recurrent CI", interval(diff))
tab("AblationRows", ablation)

adj_rows = []
for label, key in [
    ("Dense", dense),
    ("DAWG, 16-value generator", generator16),
    ("DAWG, 64-value generator", generator),
    ("DAWG, compact, constant", "s24_dawg_sub1_none"),
    ("DAWG, compact", small),
    ("Tied + LoRA, rank 16, tuned", control),
    ("DAWG, main, tuned", tuned),
]:
    stats = get("adjacent", key)["depth_stats"][1:]
    assert len(stats) == 23
    cos = [f"{mean(row[p + '_w_cos'] for row in stats):.4f}" for p in ("attn", "qkv", "up", "down")]
    step = f"{mean(row['attn_w_rel_change'] for row in stats):.4f}"
    adj_rows.append((label, *cos, step))
tab("AdjacentRows", adj_rows)

rows = []
for label, k, t in [
    ("16, (32,32,30)", base, tuned),
    ("32, 21", mid, mid + "_lr6e4_all2x"),
    ("48, 12", wide, wide + "_lr6e4_all2x"),
    ("64, 2", "s24_share_iso_d64_r2", None),
    ("64, 0", "s24_share_iso_d64_r0", None),
]:
    c = counts(k, "exchange")
    z, shared, local = table_split(c)
    rows.append(
        (
            label,
            f"{c['stored_blocks'] / 1e6:.2f}",
            f"{z / 1e6:.2f}",
            f"{local / 1e6:.2f}",
            f"{100 * local / c['stored_blocks']:.1f}",
            estimate(losses("exchange", k, (7, 1234))),
            f"{loss('exchange', t):.4f}" if t else "---",
        )
    )
tab("ExchangeRows", rows)

rows = []
for a, b in [
    (hybrid + "_wn_lr6e4_glr2e-2", "s12_tied_lr16_lr1e3"),
    (tuned, control),
    ("s36_dawg_dr07_lr6e4_all2x", "s36_tied_lr16_lr6e4"),
    (pure + "_recurrent", "s12_tied"),
    (pure + "_L24_gfp32", "s12_tied_L24"),
    (pure + "_L48_wn_fp32", "s12_tied_L48"),
]:
    r = get("depth", a)
    m = r["config"]["model"]
    da, tb = loss("depth", a), loss("depth", b)
    rows.append(
        (
            m["layers"],
            m["width"],
            f"{r['config']['counts']['stored_blocks']:,}",
            f"{da:.4f}",
            f"{tb:.4f}",
            f"{tb - da:+.4f}",
        )
    )
    if len(rows) == 3:
        rows.append(r"\midrule")
tab("DepthRows", rows)

# Seed 1234, recurrent main architecture only. Include retries in the count.
search = [
    k
    for k, s in data
    if s == 1234
    and k.startswith(main + "_")
    and not k.endswith(("_direct", "_none", "_attnonly_r82", "_mlponly_r49"))
]
rows = []


def rate_order(key):
    cfg = data[key, 1234]["config"]
    rates = {g["name"]: g["lr"] for g in cfg["optimizer_groups"]}
    return (
        bool(cfg["model"].get("weight_norm")),
        rates["base"],
        rates["seed_decoder"],
        rates["low_rank"],
        rates["transition"],
        bool(cfg["model"].get("generator_fp32")),
    )


for key in sorted(search, key=rate_order):
    r = get("rates", key)
    g = {u["name"]: u["lr"] for u in r["config"]["optimizer_groups"]}
    m = r["config"]["model"]
    assert (m["qkv_low_rank"], m["attn_low_rank"], m["mlp_low_rank"]) == (32, 32, 30)
    rows.append(
        (
            *(f"{1000 * g[n]:g}" for n in ("base", "seed_decoder", "low_rank", "transition")),
            "yes" if m.get("weight_norm") else "no",
            "yes" if m.get("generator_fp32") else "no",
            f"{loss('rates', key):.4f}" if "full_val" in r else "halt",
        )
    )
tab("RateRows", rows)
print("Number of main recipe variants:", len(rows))
for key in [k for k, s in data if s == 1234 and k.startswith(("s24_tied", "s24_dense"))]:
    get("baseline search", key)
for key in [
    "s24_share_d32_r4",
    "s24_share_d32_r4_lr6e4_all2x",
    "s24_share_iso_d64_r0_nores_wn",
    "s12_dense_lr6e4",
    "s12_dense_w384_lr1e3",
    "s12_dawg_d56_r0_b1_recurrent",
]:
    get("supplement", key)
for key in (hybrid + "_recurrent", "s12_tied_lr16", "s12_dense", "s24_share_d32_r4"):
    print(key, estimate(losses("supplement", key, seeds if key.startswith("s12") else (7, 1234))))
rows = []
for label, key in [
    ("Tile attention", pure + "_attn"),
    ("Wider transition ($H=392$)", pure + "_recurrent_h392"),
    ("Depth attention", pure + "_dattn"),
    ("Key--value memory (256)", pure + "_kv256"),
    ("32 decoder banks", "s12_dawg_d56_r0_b32"),
    ("Shared factors, learned diagonal", "s12_dawg_d56_sdiag64"),
    ("Cyclic sharing, width 720", "s24_share_cyc2_w720"),
    ("Sequential sharing, width 720", "s24_share_seq2_w720"),
    ("MLP adapters only", main + "_mlponly_r49"),
    ("Attention adapters only", main + "_attnonly_r82"),
]:
    ss = seeds if key.startswith("s12") else (1234,)
    rows.append(
        (
            key[1:3],
            label,
            f"{counts(key, 'probes')['stored_blocks'] / 1e6:.2f}",
            len(ss),
            estimate(losses("probes", key, ss)),
        )
    )
tab("ProbeRows", rows)

# Use a single checkpoint's loss, GPU, timing and peak together.
rows = []
for label, key in [
    ("Dense, 355M", dense),
    ("Tied + LoRA, 355M", tie),
    ("DAWG, 355M", base),
    ("DAWG, 774M", "s36_dawg_dr07_lr6e4_all2x"),
    ("Dense, 774M", "s36_dense"),
    ("DAWG, 1.31B", "s1p3b_dawg_d16_r32_b8_mlp_wn_gfp32"),
]:
    r = get("hardware", key)
    cfg = r["config"]
    assert "4090" in cfg["device_info"]["name"] and r["batch"] == 8 and r["accum"] == 2
    s = r["summary"]["last"]
    rows.append(
        (
            label,
            f"{cfg['counts']['stored'] / 1e6:.2f}",
            f"{s['peak_cuda_bytes'] / 1e9:.2f}",
            f"{s['wall_tokens_per_s']:,.0f}",
            f"{r['full_val']['val_nll']:.4f}",
        )
    )
tab("HardwareRows", rows)

with (EXT / "quant.csv").open() as f:
    quant = {(x["run"], int(x["bits"])): x for x in csv.DictReader(f)}
assert len(quant) == 245 and len({k[0] for k in quant}) == 35
models = [
    ("DAWG", best, "gen"),
    ("Tied + LoRA", control, "tie"),
    ("Narrow dense", narrow, "narrow"),
    ("Dense", dense, "full"),
]
qrows = []
for name, key, style in models:
    run = get("quantization", key)["name"]
    for b in {"gen": [16, 6, 5, 4], "tie": [5], "narrow": [5, 4], "full": [3, 4]}[style]:
        q = quant[run, b]
        qrows.append((name, b, f"{float(q['block_MiB']):.2f}", q["total_MiB"], q["val_nll"]))
tab("QuantRows", qrows)
for suffix, field in [("Block", "block_MiB"), ("Total", "total_MiB")]:
    plots = []
    for name, key, style in models:
        points = []
        for b in (3, 4, 5, 6, 8, 16):
            q = quant[key + "__s1234", b]
            if float(q["val_nll"]) < 4.23:
                points.append("(" + q[field] + "," + q["val_nll"] + ")")
        plots.append(r"\addplot[" + style + r"line] coordinates {" + " ".join(points) + "};")
    tab("Plot" + suffix, plots)

original = []


def old(path, tag):
    original.append((tag, str(path.relative_to(DATA)), "archived"))
    return json.loads(path.read_text())


short = {}
for key in ["dense", "tied", "tied_lr16", "l32_lr16"]:
    short[key] = [
        old(ORIG / "gpt2s_seeds_10m" / f"{key}__s{s}" / "full_val.json", "screen")["val_nll"]
        for s in seeds
    ]
    print("10M", key, estimate(short[key]))
print("10M margin", estimate(paired(short["tied_lr16"], short["l32_lr16"])))
rows = []
for k, label in [
    ("gpt3m_355m_100m/m355_100m_05_dawg_asym04_d32_a16_m0_b8", "(16,16,0)"),
    ("gpt3m_355m_100m_decres/m355_100m_dr06_zffn_add_d32_a16_m0_mlp", "(16,16,0)"),
    ("gpt3m_355m_100m_decres/m355_100m_dr05_zffn_iso_d32_q10_a12_m0_mlp", "(10,12,0)"),
]:
    path = ORIG / k
    val = old(path / "full_val.json", "residual")
    stats = old(path / "depth_stats.json", "residual")[1:]
    cfg = old(path / "config.json", "residual")
    assert cfg["train"]["seed"] == 1234 and len(stats) == 23
    rows.append(
        (
            label,
            ("MLP" if cfg["model"].get("decoder_residual") == "mlp" else "None"),
            f"{val['stored_block_params'] / 1e6:.2f}",
            f"{val['val_nll']:.4f}",
            *(
                f"{mean(row[k] for row in stats):.4f}"
                for k in ("up_w_cos", "up_w_rel_change", "down_w_cos")
            ),
        )
    )
tab("ResidualRows", rows)
path = ORIG / "vram_wall_4090" / "vram_wall_summary.csv"
with path.open() as f:
    probes = {row["run"]: row for row in csv.DictReader(f)}
for key, q in probes.items():
    if q["status"] == "CUDA_OOM":
        original.append(("memory", str(path.relative_to(DATA)) + "#" + key, q["status"]))
rows = []
for ckpt, tied in [
    ("vram_1p3b_02_dawg_d16_r32_b8", "v1p3b_tied_lr16"),
    ("vram_2p7b_02_dawg_d16_r32_b8", "v2p7b_tied_lr16"),
    ("vram_6p7b_01_dawg_d16_r32_b2", "v6p7b_tied_lr16"),
]:
    q = probes[ckpt]
    original.append(("memory", str(path.relative_to(DATA)) + "#" + ckpt, q["status"]))
    r = get("memory", tied)
    last = r["summary"]["last"]
    assert r["steps"] == 20 and r["batch"] == int(q["batch"])
    rows.append(
        (
            q["layers"],
            q["width"],
            q["batch"],
            q["stored_total_M"],
            f"{float(q['peak_cuda_GB']):.2f}",
            f"{float(q['overall_tok_per_s']):,.0f}",
            f"{r['config']['counts']['stored'] / 1e6:.2f}",
            f"{last['peak_cuda_bytes'] / 1e9:.2f}",
            f"{last['wall_tokens_per_s']:,.0f}",
        )
    )
tab("MemoryRows", rows)
short, names = short_codes(DATA)
original.extend(("short codes", SOURCE + "#" + name, "full") for name in names)
tab("ShortCodeRows", [
    (t["width"], "MLP" if t["hidden"] else "Linear", f"{t['block']:,}",
     *(f"{x:.4f}" for x in t["nll"]), estimate(t["nll"]))
    for t in sorted(short["trials"], key=lambda t: (t["width"], t["hidden"]))
])
decoders, sources, _, ranks = tradeoffs(DATA, short)
tab("RankRows", [
    (r["width"], f'{r["targets"]}M', r["seed"], f'{r["nll"]:.4f}', f'{r["rank"]:,}',
     *(r["stacks"] or ["--"]*3))
    for r in ranks
])
original.extend(sources)
long = confirmation(DATA)
original.extend(confirmation_sources(DATA, names))
attempts = [(src, outcome) for _, src, outcome in original if src.startswith("dawg_v4/")]
assert len(attempts) == len({src for src, _ in attempts})
assert Counter(status for _, status in attempts) == {"full": 196, "failed": 7, "stopped": 1}
tab("ConfirmationRows", [
    (r["width"], r["banks"] or "--", r["label"], f'{r["block"]/1e6:.3f}',
     rf'{BLOCKS/r["block"]:.2f}$\times$', f'{r["macs"]/1e9:.2f}',
     *(f"{v:.4f}" for v in r["nll"]), estimate(r["nll"]))
    for r in long["rows"]
])
a, b, c, d, linear, attention = long["rows"][:6]
assert round(100*(mean(a["nll"])-mean(c["nll"]))/(mean(a["nll"])-mean(d["nll"])),1) == 62.5
assert 3*(c["block"]-a["block"]) == d["block"]-a["block"]
assert round(mean(paired(attention["nll"], a["nll"])),4) == .0728
assert round(mean(paired(b["nll"], a["nll"])),4) == .0065
# Storage is compared to a dense stack with full tables. The loss control is
# the same DAWG backbone trained with stored tables in the corresponding study.
screen, joint = long["screen"], long["joint"]
# Figure 1 summarizes the three-seed 100M progression from dense to whole-model DAWG.
combined_blocks = joint[3]["dawgTotal"] - joint[3]["tokenParams"] - joint[3]["positionParams"] - 2048
assert combined_blocks == 7_943_904
figure1_items = [
    ("Dense", counts(dense, "storage")["stored_blocks"], counts(dense, "storage")["stored"], mean(losses("storage", dense))),
    ("Tied", counts("s24_tied", "storage")["stored_blocks"], counts("s24_tied", "storage")["stored"], mean(losses("storage", "s24_tied"))),
    ("DAWG, compact", counts(small, "storage")["stored_blocks"], counts(small, "storage")["stored"], mean(losses("storage", small))),
    ("DAWG, main", counts(tuned, "storage")["stored_blocks"], counts(tuned, "storage")["stored"], mean(losses("storage", tuned))),
    ("DAWG, combined", combined_blocks, joint[3]["dawgTotal"], mean(joint[3]["dawg"])),
]
tab(
    "StorageBars",
    [
        rf"\StorageBar{{{4 - idx}}}{{{label}}}{{{blk / 1e6:.2f}}}{{{tot / 1e6:.2f}}}{{{nll:.4f}}}"
        for idx, (label, blk, tot, nll) in enumerate(figure1_items)
    ],
)
tab("EmbeddingRows", [
    (r["token"], r["position"], f'{r["dawgTotal"]/1e6:.2f}',
     rf'{DENSE/r["dawgTotal"]:.2f}$\times$', estimate(r["dawg"]),
     f'{r["denseTotal"]/1e6:.2f}', estimate(r["dense"]))
    for r in screen
])
tab("JointRows", [
    (r["token"], r["position"], f'{r["dawgTotal"]/1e6:.2f}',
     rf'{DENSE/r["dawgTotal"]:.2f}$\times$', estimate(r["dawg"]),
     f'{max(r["peak"])/1e9:.2f}', f'{mean(r["elapsed"])/60:.1f}',
     f'{sum(r["macs"].values())/1e9:.2f}')
    for r in joint
])
tab("JointSeedRows", [
    (r["token"], r["position"], *(f"{x:.4f}" for x in r["dawg"]),
     *(f"{x/60:.1f}" for x in r["elapsed"]), *(f"{x/1e9:.3f}" for x in r["peak"]))
    for r in joint
])
ref, pos, factor, both = [r["dawg"] for r in joint]
changes = [("Both changes vs. stored", paired(both,ref)),
           ("Factorization with stored positions", paired(factor,ref)),
           ("Factorization with generated positions", paired(both,pos)),
           ("Generated positions with stored tokens", paired(pos,ref)),
           ("Generated positions with factorized tokens", paired(both,factor)),
           ("Interaction", paired(paired(both,factor),paired(pos,ref)))]
tab("EffectsRows", [(name, *(f"{x:+.4f}" for x in values), estimate(values)) for name,values in changes])
ids = decoder_studies(DATA)["ids"]
tab("IdentifierRows", [
    (label, *["--" if x is None else f"{x:.4f}" for x in ids[key]])
    for key,label in [("learned","Learned IDs, fixed positions"),("no-position","Learned IDs, no positions"),
                      ("fixed","Fixed IDs, fixed positions"),("continuous","Continuous codes, fixed positions"),
                      ("value-only","Learned IDs, values only")]
])
assert frontier(decoders, "macs") == [0, 1, 2]
tab("TradeoffRows", [
    (r["width"], r["label"], rf'{short["dense"]/r["block"]:.2f}$\times$',
     rf'{(short["dense"]+short["shared"])/r["total"]:.3f}$\times$',
     f'{r["macs"]/1e9:.2f}', f'{r["peak"]/1e9:.3f}', f'{r["time"]:.3f}', estimate(r["nll"]))
    for r in decoders
])
tab("GenerationRows", [
    (r["width"], r["label"], f'{r["block"]:,}',
     *(f'{r["parts"][key]/1e9:.3f}' for key in ("transition", "readout", "correction")),
     *(f'{x:.1f}' for x in r["elapsed"]))
    for r in decoders
])
tab("AttentionRows", [
    (r["width"], *(f'{x:.5f}' for x in r["nll"]),
     *(f'{x-y:+.5f}' for x,y in zip(r["nll"], local["nll"])))
    for r, local in ((decoders[2], decoders[1]), (decoders[5], decoders[4]))
])
for key, group in (("ShortFront", decoders[:3]), ("WidePoints", decoders[3:])):
    points = " ".join(f'({r["macs"]/1e9:.6f},{mean(r["nll"]):.7f})' for r in group)
    tex.append("\\newcommand{\\" + key + "}{\\addplot[" + key + "] coordinates {" + points + "};}")
local, attention = decoders[1:3]
time_ratio = mean(x/y for x, y in zip(attention["elapsed"], local["elapsed"]))
for key, value in (
    ("MacRatio", f'{attention["macs"]/local["macs"]:.2f}'),
    ("ExtraTime", f"{100*(time_ratio-1):.1f}"),
    ("AttentionGain", f'{mean(local["nll"])-mean(attention["nll"]):.5f}'),
):
    tex.append("\\newcommand{\\" + key + "}{" + value + "}")
(PUBLIC / "results.tex").write_text("\n".join(tex) + "\n")
with (HERE / "run-index.csv").open("w", newline="") as f:
    out = csv.writer(f, lineterminator="\n")
    out.writerow(["analysis", "source_relative_to_results", "outcome"])
    for r in runs:
        name = r["name"]
        out.writerow(
            [
                " / ".join(sorted(tags[name])) or "ledger",
                "dawg_ext/runs.jsonl#" + name,
                r["outcome"],
            ]
        )
    out.writerows(original)
