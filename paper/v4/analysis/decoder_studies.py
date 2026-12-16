"""Validated measurements for the tutorial's decoder comparisons."""
import json
import math
from statistics import mean

from short_codes import SEEDS, SOURCE


def decoder_studies(root):
    folder = (root / SOURCE).parent

    def read(path):
        return list(map(json.loads, (folder / path).read_text().splitlines()))

    original = read("runs.jsonl")
    screen = [r for r in original if r["group"] == "screen10m"]
    assert len(screen) == 48
    splits = screen[0]["config"]["data_provenance"]["splits"]

    def check(r):
        c = r["config"]
        t, m = c["train"], c["model"]
        assert (m["layers"], m["width"], m["tile"], m["low_rank"]) == (24, 1024, 64, 16)
        assert (m["mode"], m["heads"], m["history"], m["seeds"], m["depth_key"]) == ("latent", 16, 1, 1, True)
        assert (t["seed"], t["steps"], t["batch"], t["accum"]) == (r["seed"], r["steps"], 8, 2)
        assert (t["lr"], t["generator_lr"], t["low_rank_lr"], t["transition_lr"]) == (.0003, .01, .01, .0005)
        assert t["eval_batches"] == 8 and t["context"] == 1024 and not t["synthetic"]
        assert (r["steps"], t["warmup"]) in ((611, 20), (6104, 200))
        assert c["resolved_amp"] == "bf16"
        for key in ("train", "val"):
            assert c["data_provenance"]["splits"][key]["sha256_uint16_le"] == splits[key]["sha256_uint16_le"]

    def final(r):
        check(r)
        assert r["status"] == "full" and r.get("sha256")
        assert r["summary"]["last"]["tokens"] == 16384 * r["steps"]
        assert not r["summary"]["skipped_nonfinite_steps"]
        ev = r["full_val"]
        assert ev["tokens"] == 999424 and ev["amp_mode"] == "bf16"
        assert ev["checkpoint"].endswith("/" + r["name"] + "/final.pt")
        assert math.isfinite(ev["val_nll"])
        return ev["val_nll"]

    def series(r, steps):
        check(r)
        by_step = {v["step"]: v for v in r["curve"]}
        data = []
        for step in steps:
            v = by_step[step]
            assert not v["skipped_nonfinite_steps"] and v["tokens"] == 16384 * step
            assert math.isfinite(v["val_nll"])
            data.append(v["val_nll"])
        return data

    def scores(runs, arms, seeds=SEEDS):
        result = {}
        for arm in arms:
            subset = [r for r in runs if r["arm"] == arm and r["seed"] in seeds]
            assert len(subset) == len(seeds)
            assert all(r["steps"] == 611 and r["config"]["model"]["latent"] == 16 for r in subset)
            by_seed = {r["seed"]: final(r) for r in subset}
            result[arm] = [by_seed[s] for s in seeds]
        return result

    # All nine MLP shapes use 16-value codes. The other widths use one 32-unit layer.
    by_shape = {(r["latent"], r["hidden"], r["depth"], r["seed"]): r for r in screen}
    assert len(by_shape) == 48
    for (d, h, depth, _), r in by_shape.items():
        m = r["config"]["model"]
        assert (m["latent"], m["decoder_hidden"], m["decoder_depth"]) == (d, h, depth or 1)
        assert m["decoder_mix"] == ("local-mlp" if h else "none")
    losses = {key: final(r) for key, r in by_shape.items()}
    shape_means = [[mean(losses[16, h, depth, s] for s in SEEDS)
                    for h in (16, 32, 64)] for depth in (1, 2, 3)]
    direct = read("attention_decoder/runs.jsonl")
    for r in direct:
        m = r["config"]["model"]
        assert m.get("readout", m["decoder_mix"]) == r["arm"]
    attention = scores(direct, ("none", "local-mlp", "row-attn", "attention-pos",
                                "attention-no-pos", "value-only"))
    assert len({r["config"]["device_info"]["name"] for r in direct}) == 1

    # Position controls for 1234 were repeated on the same GPU. Other controls use
    # the matching seed from the direct attention study, with a GPU change for 2025.
    pos = read("positions/runs.jsonl")
    for r in pos:
        m = r["config"]["model"]
        assert m.get("position_mode", m["readout"]) == r["arm"]
    positions = scores(pos + [r for r in direct if r["seed"] != 1234],
                       ("attention-no-pos", "attention-pos", "learned", "gated-fixed", "gated-learned"))
    id_runs = read("tile_ids/runs.jsonl")
    assert len(id_runs) == 15
    assert {(r["arm"], r["seed"], r["status"]) for r in id_runs if r["status"] != "full"} == {
        ("learned",1234,"stopped")}
    assert all(len({r["host"] for r in id_runs if r["seed"] == s}) == 1 for s in SEEDS)
    for r in id_runs:
        m = r["config"]["model"]
        arm = r["arm"]
        assert m["readout"] == {"no-position": "attention-no-pos", "value-only": "value-only"}.get(arm, "attention-pos")
        assert m.get("assignment", "continuous") == (arm if arm in ("fixed", "continuous") else "learned")
    ids = {}
    for arm in ("learned", "no-position", "fixed", "continuous", "value-only"):
        group = {r["seed"]:r for r in id_runs if r["arm"] == arm}
        ids[arm] = [final(group[s]) if group[s]["status"]=="full" else None for s in SEEDS]

    # Same seed, width and worker as the banked MLP. Report sampled and full scores separately.
    combined = []
    for r in read("attention_mlp/runs.jsonl"):
        d, s = r["latent"], r["seed"]
        ref = by_shape[d, 32, 1, s]
        c = r["config"]
        assert c["device_info"]["name"] == ref["config"]["device_info"]["name"]
        assert c["model"]["latent"] == d and r["steps"] == 611
        assert c["model"]["readout"] == "attention-no-pos" and c["model"]["tile_mlp_hidden"] == 32
        assert c["counts"]["tile_mlp_parameters"] == 16384
        paired = [ref, r]
        full = None
        if r["status"] == "full" and r.get("sha256"):
            assert c["counts"]["stored_blocks"] == r["full_val"]["stored_block_params"]
            full = [final(x) for x in paired]
        combined.append(dict(width=d, seed=s, block=c["counts"]["stored_blocks"],
                             sample=[series(x, [200])[0] for x in paired], full=full))
    combined.sort(key=lambda row: (row["width"], row["seed"]))
    assert [(r["width"], r["seed"]) for r in combined] == [(d, s) for d in (4, 16) for s in SEEDS]
    return dict(shapes=shape_means, attention=attention, positions=positions,
                ids=ids, combined=combined)
