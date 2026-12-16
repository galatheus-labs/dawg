"""Refresh the offline tutorial's measured values from the experimental results."""

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean
from short_codes import short_codes, SOURCE
from decoder_studies import decoder_studies
from tradeoffs import tradeoffs
from confirmation import confirmation, confirmation_sources

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[1] / "results"
PAGE = HERE.parent / "tutorial.html"


def rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        yield from csv.DictReader(stream)


def adjacent_statistics(record):
    """Summarize successive, flattened weight matrices in one trained stack."""
    stats = record["depth_stats"]
    model = record["config"]["model"]
    assert record["status"] == "done" and record["steps"] == 6104
    assert record["seed"] == 1234 and (model["layers"], model["width"]) == (24, 1024)
    assert [row["layer"] for row in stats] == list(range(24))
    result = {}
    for projection in ("qkv", "attn", "up", "down"):
        cosines = [row[projection + "_w_cos"] for row in stats[1:]]
        changes = [row[projection + "_w_rel_change"] for row in stats[1:]]
        assert all(-1.00001 <= value <= 1.00001 for value in cosines)
        assert all(math.isfinite(value) and value >= 0 for value in changes)
        result[projection] = {"cosine": mean(cosines), "relativeChange": mean(changes)}
    return result


def architecture(config):
    """Check the appendix's fixed dimensions and derive the variable parts."""
    m, c = config["model"], config["counts"]
    assert (m["layers"], m["width"], m["heads"]) == (24, 1024, 16)
    assert (m["vocab"], m["context"]) == (50257, 1024)
    block = 12 * 1024**2 + 13 * 1024
    assert c["shared"] == (50257 + 1024 + 2) * 1024
    assert c["stored"] == c["shared"] + c["stored_blocks"]
    if m["mode"] in ("dense", "tied"):
        copies = 24 if m["mode"] == "dense" else 1
        assert c["stored_blocks"] == copies * block
        return {"copies": copies}

    assert m["mode"] == "latent" and m["transition_mode"] == "recurrent"
    assert (m["seeds"], m["history"], m["tile"], m["decoder_banks"]) == (1, 1, 64, 8)
    assert m["depth_key"] and (m["transition_layers"], m["predictor_hidden"]) == (2, 256)
    assert not any(m[k] for k in ("transition_norm", "conv_kernel", "nonlinear_decoder"))
    d = m["latent"]
    ranks = []
    for field in ("attn_low_rank", "mlp_low_rank"):
        ranks.append(m[field] if m[field] >= 0 else m["low_rank"])
    assert m["qkv_low_rank"] in (-1, ranks[0])
    assert m["decoder_residual"] in ("none", "mlp")
    transitions = 12 * ((d + 2) * 256 + 257 * d)
    decoders = (4 * 8 + 8) * 64 * d
    adapters = 24 * 1024 * (6 * ranks[0] + 10 * ranks[1])
    residuals = 24 * 2 * 8 * 64 * d if m["decoder_residual"] == "mlp" else 0
    assert c["seed_parameters"] == (block // 64) * d
    assert c["decoder_parameters"] == decoders + residuals
    assert c["decoder_residual_parameters"] == residuals
    assert c["low_rank_parameters"] == adapters
    assert c["stored_blocks"] == c["seed_parameters"] + transitions + decoders + adapters + residuals
    return {
        "width": d,
        "ranks": ranks,
        "alpha": m["lora_alpha"],
        "fp32": m["generator_fp32"],
        "transitions": transitions,
        "decoders": decoders,
        "adapters": adapters,
        "residuals": residuals,
    }


def collect():
    prefix = "dawg_ext/runs.jsonl#"
    index = {
        row["source_relative_to_results"][len(prefix) :]: row
        for row in rows(HERE / "run-index.csv")
        if row["source_relative_to_results"].startswith(prefix)
    }
    runs = {}
    quant = {}
    probes = {}
    outcomes = {}
    source = (RESULTS / "dawg_ext/runs.jsonl").read_text()
    records = list(map(json.loads, source.splitlines()))
    for r in records:
        name = r["name"]
        assert name not in runs
        tags = index[name]["analysis"].split(" / ")
        if r["status"] == "done":
            status = {6104: "full", 20: "probe"}[r["steps"]]
        else:
            status = r["failure"]["reason"]
        assert status == index[name]["outcome"]
        outcomes.setdefault(r["config"]["model"]["layers"], Counter())[status] += 1
        item = {"status": status}
        runs[name] = item
        if status == "full":
            assert r["full_val"]["tokens"] == 999424
            item["nll"] = r["full_val"]["val_nll"]
        if status not in ("full", "probe"):
            continue
        c = r["config"]["counts"]
        item.update(block=c["stored_blocks"], total=c["stored"])
        if {"exchange", "budget", "transition", "comparison"} & set(tags) or name == "s24_dawg_d16_r0_b8__s1234":
            item["codeParameters"] = c.get("seed_parameters", 0)
            item["local"] = c.get("low_rank_parameters", 0) + c.get(
                "decoder_residual_parameters", 0
            )
            item["rates"] = {
                g["name"]: g["lr"] for g in r["config"]["optimizer_groups"]
            }
        if "quantization" in tags:
            quant[name] = {}
        if "hardware" in tags or "memory" in tags:
            assert "4090" in r["config"]["device_info"]["name"]
            last = r["summary"]["last"]
            item.update(
                gb=last["peak_cuda_bytes"] / 1e9, tps=round(last["wall_tokens_per_s"])
            )
    assert runs.keys() == index.keys()
    assert Counter(x["status"] for x in runs.values()) == {
        "full": 220,
        "probe": 3,
        "deferred": 4,
        "nonfinite": 24,
    }
    for row in rows(RESULTS / "dawg_ext/quant.csv"):
        if row["run"] in quant:
            nll = float(row["val_nll"])
            quant[row["run"]][row["bits"]] = {
                "nll": nll if math.isfinite(nll) else None,
                "block": float(row["block_MiB"]),
                "total": float(row["total_MiB"]),
            }
    assert len(quant) == 4 and all(
        set(q) == {"2", "3", "4", "5", "6", "8", "16"} for q in quant.values()
    )
    # A width can have several trials with different microbatches or adapters.
    # Select the three archived records used for the paper's Table 12.
    probe_path = "dawg_original/vram_wall_4090/vram_wall_summary.csv"
    selected = {
        item["source_relative_to_results"].split("#")[1]
        for item in rows(HERE / "run-index.csv")
        if item["source_relative_to_results"].startswith(probe_path + "#")
        and item["outcome"] == "OK"
    }
    for row in rows(RESULTS / probe_path):
        if row["run"] in selected:
            assert row["width"] not in probes
            assert row["mode"] == "latent" and row["status"] == "OK"
            assert int(row["batch"]) == {"2048": 8, "2560": 8, "4096": 2}[row["width"]]
            probes[row["width"]] = {
                "total": round(float(row["stored_total_M"]) * 1e6),
                "gb": float(row["peak_cuda_GB"]),
                "tps": round(float(row["overall_tok_per_s"])),
            }
    assert len(selected) == len(probes) == 3
    for a, b, expected in [
        ("dawg_dr07_lr6e4_all2x", "tied_lr16_lr6e4", 0.07801),
        ("dawg_dr07_recurrent", "tied_lr16", 0.00123),
        ("dawg_sub1_recurrent", "tied", 0.02612),
    ]:
        delta = [
            runs[f"s24_{b}__s{s}"]["nll"] - runs[f"s24_{a}__s{s}"]["nll"]
            for s in (7, 1234, 2025)
        ]
        assert round(mean(delta), 5) == expected
    # Only the keys below and numeric measurements reach the reader.
    names = {
        "generatorOnly": "s24_share_iso_d64_r0_nores_gfp32",
        "generatorOnly16": "s24_dawg_d16_r0_b8",
        "mainTuned": "s24_dawg_dr07_lr6e4_all2x",
        "compactTuned": "s24_dawg_sub1_lr6e4_all2x",
        "dense": "s24_dense",
        "tied": "s24_tied",
        "rank8": "s24_tied_lr8",
        "rank16": "s24_tied_lr16",
        "code32": "s24_share_iso_d32_r21",
        "code48": "s24_share_iso_d48_r12",
        "code64Rank2": "s24_share_iso_d64_r2",
        "code64Rank0": "s24_share_iso_d64_r0",
        "tied12": "s12_tied",
        "tied24": "s12_tied_L24",
        "tied48": "s12_tied_L48",
        "shared24": "s12_dawg_d56_r0_b8_L24_gfp32",
        "shared48": "s12_dawg_d56_r0_b8_L48_wn_fp32",
        "hybrid12Tuned": "s12_dawg_d32_r16_b8_wn_lr6e4_glr2e-2",
        "rank16At12": "s12_tied_lr16_lr1e3",
        "hybrid36": "s36_dawg_dr07_lr6e4_all2x",
        "rank16At36": "s36_tied_lr16_lr6e4",
        "dense36": "s36_dense",
        "hybridWide": "s1p3b_dawg_d16_r32_b8_mlp_wn_gfp32",
        "probe2048": "v1p3b_tied_lr16",
        "probe2560": "v2p7b_tied_lr16",
        "probe4096": "v6p7b_tied_lr16",
    }
    for key in ("tied", "rank8", "rank16"):
        names[key + "Tuned"] = names[key] + "_lr6e4"
    for key in ("code32", "code48"):
        names[key + "Tuned"] = names[key] + "_lr6e4_all2x"
    for key, prefix in [
        ("main", "s24_dawg_dr07"),
        ("compact", "s24_dawg_sub1"),
        ("hybrid", "s12_dawg_d32_r16_b8"),
        ("shared", "s12_dawg_d56_r0_b8"),
    ]:
        for label, suffix in [
            ("Constant", "none"),
            ("Direct", "direct"),
            ("Recurrent", "recurrent"),
        ]:
            names[key + label] = prefix + "_" + suffix
    public = {}
    for label, key in names.items():
        public[label] = {}
        for seed in (7, 1234, 2025):
            run = runs.get(f"{key}__s{seed}")
            if run and run["status"] in {"full", "probe"}:
                entry = {
                    k: run[k]
                    for k in ("nll", "gb", "tps", "total", "block", "codeParameters", "local")
                    if k in run
                }
                if "rates" in run:
                    entry["rates"] = [
                        run["rates"].get(k)
                        for k in ("base", "seed_decoder", "low_rank", "transition")
                    ]
                public[label][seed] = entry
        assert 1234 in public[label]
    example = public["generatorOnly"]
    assert set(example) == {1234}
    assert example[1234]["local"] == 0 and example[1234]["block"] == 13_160_192
    example16 = public["generatorOnly16"]
    assert set(example16) == {1234}
    assert example16[1234]["local"] == 0 and example16[1234]["block"] == 3_294_656
    assert public["dense"][1234]["block"] == 302_309_376
    by_name = {r["name"]: r for r in records}
    adjacent = {
        label: adjacent_statistics(by_name[names[label] + "__s1234"])
        for label in ("dense", "generatorOnly16", "generatorOnly", "compactConstant",
                      "compactRecurrent", "rank16Tuned", "mainTuned")
    }
    configs = {r["name"]: r["config"] for r in records}
    appendix = {
        label: architecture(configs[names[label] + "__s1234"])
        for label in ("generatorOnly16", "generatorOnly", "mainRecurrent", "compactRecurrent", "tied", "dense")
    }
    # Compare the same training seed. The tile-size probes change code width
    # proportionally so the initial table has the same parameter count.
    tile_trials = []
    for suffix in (
        "tile16_d14_b8", "d56_r0_b8_recurrent", "tile256_d224_b8",
        "d56_r0_b1_recurrent", "d56_r0_b16", "d56_r0_b32",
    ):
        key = f"s12_dawg_{suffix}__s1234"
        m, c = configs[key]["model"], configs[key]["counts"]
        assert (m["layers"], m["width"], m["heads"]) == (12, 768, 12)
        assert m["transition_mode"] == "recurrent" and m["predictor_hidden"] == 256
        assert c["low_rank_parameters"] == c["decoder_residual_parameters"] == 0
        assert c["seed_parameters"] == 6_201_888 and runs[key]["status"] == "full"
        tile_trials.append(dict(tile=m["tile"], width=m["latent"], banks=m["decoder_banks"],
                                block=c["stored_blocks"], nll=runs[key]["nll"]))
    comparisons = [
        "s24_dawg_dr07_lr6e4_glr2e-2_alr2e-2",
        names["rank16Tuned"],
        "s24_dense_w448_lr6e4",
        names["dense"],
    ]
    short, names = short_codes(RESULTS)
    comparison, sources, _, ranks = tradeoffs(RESULTS, short)
    assert set(sources) == {
        (r["analysis"], r["source_relative_to_results"], r["outcome"])
        for r in rows(HERE / "run-index.csv")
        if r["analysis"] in {"tile attention and MLP", "long width control"}
    }
    assert {row["source_relative_to_results"] for row in rows(HERE / "run-index.csv")
            if row["analysis"] == "short codes"} == {SOURCE + "#" + name for name in names}
    assert set(confirmation_sources(RESULTS, names)) == {
        (r["analysis"], r["source_relative_to_results"], r["outcome"])
        for r in rows(HERE / "run-index.csv") if r["analysis"] in {
                "decoder pilot", "MLP shapes", "direct attention", "position signals",
                "decoder confirmation", "embeddings study", "joint study", "tile ids study",
            }
    }
    return {
        "adjacent": adjacent,
        "confirmation": confirmation(RESULTS),
        "tradeoffs": comparison,
        "projectionRanks": ranks,
        "decoderStudies": decoder_studies(RESULTS),
        "shortCodes": short,
        "architectures": appendix,
        "tileTrials": tile_trials,
        "models": public,
        "quant": [quant[k + "__s1234"] for k in comparisons],
        "probes": probes,
        "outcomes": [
            [l, *(counts[k] for k in ("full", "probe", "nonfinite", "deferred"))]
            for l, counts in sorted(outcomes.items())
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="Fail if the embedded data differ"
    )
    args = parser.parse_args()
    head, rest = PAGE.read_text(encoding="utf-8").split(
        '<script id="measurements" type="application/json">'
    )
    _, tail = rest.split("</script>", 1)
    data = json.dumps(collect(), allow_nan=False, sort_keys=True, separators=(",", ":"))
    assert "<" not in data
    updated = (
        head
        + '<script id="measurements" type="application/json">'
        + data
        + "</script>"
        + tail
    )
    if args.check:
        if updated != PAGE.read_text(encoding="utf-8"):
            raise SystemExit(
                "Stale tutorial data. Run refresh_tutorial.py without --check."
            )
        print("The tutorial matches the study measurements.")
    else:
        PAGE.write_text(updated, encoding="utf-8")


if __name__ == "__main__":
    main()
