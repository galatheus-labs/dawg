"""Paired 10M-target experiment shared by the paper and the offline tutorial."""
import json
import math

SOURCE = "dawg_v4/runs.jsonl"
SEEDS = (7, 1234, 2025)
DEVICES = ("RTX 3090", "RTX 3090 Ti", "RTX 4070 Ti")


def short_codes(root, widths=(16, 4, 8, 12)):
    # Fix the comparison independently of other configurations in the same sweep.
    records = {}
    for line in (root / SOURCE).read_text().splitlines():
        r = json.loads(line)
        if r["group"] != "screen10m" or r["latent"] not in widths:
            continue
        if (r["mix"], r["hidden"], r["depth"]) not in {
            ("none", 0, 0), ("local-mlp", 32, 1)
        }:
            continue
        key = (r["latent"], r["hidden"], r["seed"])
        assert key not in records
        records[key] = r
    assert len(records) == 2 * len(widths) * len(SEEDS)
    with (root / "dawg_ext/runs.jsonl").open() as stream:
        reference = next(r for r in map(json.loads, stream) if r.get("full_val"))
    splits = reference["config"]["data_provenance"]["splits"]
    dense = (12 * 1024**2 + 13 * 1024) * 24
    shared = (50257 + 1024 + 2) * 1024
    trials, names = [], []
    for width in widths:
        for hidden in (0, 32):
            mlp = 4 * 2 * width * hidden
            codes = dense // (24 * 64) * width
            transitions = 12 * ((width + 2) * 256 + 257 * width)
            decoders = (4 * 8 + 8) * 64 * width
            adapters = 24 * 1024 * 16 * 16
            block = codes + transitions + decoders + mlp + adapters
            values = []
            for seed, device in zip(SEEDS, DEVICES):
                r = records[width, hidden, seed]
                name = r["name"]
                assert r["status"] == "full" and r["steps"] == 611
                cfg, ev = r["config"], r["full_val"]
                m, t, c = cfg["model"], cfg["train"], cfg["counts"]
                assert cfg["device_info"]["name"] == "NVIDIA GeForce " + device
                for split in ("train", "val"):
                    assert cfg["data_provenance"]["splits"][split]["sha256_uint16_le"] == splits[split]["sha256_uint16_le"]
                assert (t["seed"], t["steps"], t["warmup"], t["batch"], t["accum"]) == (seed, 611, 20, 8, 2)
                assert (t["lr"], t["generator_lr"], t["low_rank_lr"], t["transition_lr"]) == (.0003, .01, .01, .0005)
                assert cfg["resolved_amp"] == ev["amp_mode"] == "bf16" and not t["synthetic"]
                assert r["summary"]["last"]["tokens"] == 10_010_624 and r["summary"]["skipped_nonfinite_steps"] == 0
                assert ev["tokens"] == 999424 and ev["checkpoint"].endswith("/" + name + "/final.pt")
                assert math.isfinite(ev["val_nll"])
                assert (m["width"], m["layers"], m["heads"], m["context"], m["tile"], m["decoder_banks"]) == (1024, 24, 16, 1024, 64, 8)
                assert (m["latent"], m["decoder_hidden"], m["decoder_depth"], m["decoder_mix"]) == (width, hidden, 1, r["mix"])
                assert (m["mode"], m["low_rank"], m["decoder_residual"], m["lora_alpha"]) == ("latent", 16, "none", 0)
                assert c["seed_parameters"] == codes and c["low_rank_parameters"] == adapters
                assert c.get("decoder_mixer_parameters", 0) == mlp and c["decoder_parameters"] == decoders + mlp
                assert c["stored_blocks"] == ev["stored_block_params"] == block
                assert (c["dense_blocks"], c["stored"], c["dense_equivalent"]) == (dense, block + shared, dense + shared)
                names.append(name)
                values.append(ev["val_nll"])
            trials.append(dict(width=width, hidden=hidden, codes=codes, transitions=transitions,
                               decoders=decoders, mlp=mlp, adapters=adapters, block=block, nll=values))
        linear, local = trials[-2:]
        assert all(x > y for x, y in zip(linear["nll"], local["nll"]))
    return dict(trials=trials, dense=dense, shared=shared, seeds=SEEDS), names
