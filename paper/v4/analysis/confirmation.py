"""Validate decoder and embedding trials shared by the paper and offline tutorial."""
import csv
import json
import math

from short_codes import SEEDS, SOURCE
from tradeoffs import generation_macs

DENSE = 354_823_168
BLOCKS = 302_309_376
ARMS = {
    "stored": ("Stored", "Stored", 0, 0),
    "position256": ("Stored", "Generated", 0, 256),
    "factor512": ("Factor 512", "Stored", 512, 0),
    "combined": ("Factor 512", "Generated", 512, 256),
    "tile512": ("Tiles 512", "Stored", 512, 0),
    "factor256": ("Factor 256", "Stored", 256, 0),
    "tile256": ("Tiles 256", "Stored", 256, 0),
    "both256": ("Tiles 256", "Generated", 256, 256),
    "factor128": ("Factor 128", "Stored", 128, 0),
    "tile128": ("Tiles 128", "Stored", 128, 0),
}


def read(folder, study=""):
    return list(map(json.loads, (folder/study/"runs.jsonl").read_text().splitlines()))


def check(r, splits, steps, batch=8):
    c = r["config"]
    m, t = c["model"], c["train"]
    assert (m["layers"], m["width"], m["heads"], m["tile"]) == (24, 1024, 16, 64)
    assert (t["context"], t["batch"], t["accum"], t["seed"]) == (1024, batch, 16//batch, r["seed"])
    policy = (6104, 200, 250) if steps == 6104 else (611, 20, 50)
    assert (t["steps"], t["warmup"], t["eval_every"]) == policy
    assert not t["synthetic"] and (t["lr"], t["generator_lr"], t["low_rank_lr"], t["transition_lr"]) == (.0003, .01, .01, .0005)
    for key in ("train", "val"):
        assert c["data_provenance"]["splits"][key]["sha256_uint16_le"] == splits[key]["sha256_uint16_le"]
    assert r["status"] == "full" and r["sha256"], r["name"]
    last = r["summary"]["last"]
    assert last["step"] == steps and last["tokens"] == 16384 * steps
    assert r["curve"][-1]["step"] == steps and not r["summary"]["skipped_nonfinite_steps"]
    v = r["full_val"]
    assert v["tokens"] == 999424 and math.isfinite(v["val_nll"]) and v["amp_mode"] == "bf16"
    assert v["checkpoint"].endswith("/" + r["name"] + "/final.pt")
    assert v["stored_block_params"] == c["counts"]["stored_blocks"]
    assert c["counts"]["stored"] == c["counts"]["shared"] + v["stored_block_params"]
    return v["val_nll"]


def triplet(group):
    by_seed = {r["seed"]: r for r in group}
    assert len(group) == len(by_seed) == 3 and set(by_seed) == set(SEEDS)
    return [by_seed[s] for s in SEEDS]


def decoders(folder, splits):
    original = [r for r in read(folder) if r["group"] == "confirm100m"]
    long = [r for r in read(folder, "long") if r["status"] != "not_needed"]
    retry = json.loads((folder/"stability/runs.json").read_text())
    assert len(original) == 9 and sum(r["status"] == "failed" for r in original) == 6
    assert len(retry) == 2 and sum(r["status"] == "failed" for r in retry.values()) == 1
    assert len(long) == 8 and all(r["status"] == "full" for r in long)
    wide = [r for r in original if r["status"] == "full"] + [r for r in long if r["latent"] == 16]
    wide.extend(dict(r, name=name, seed=7) for name, r in retry.items() if r["status"] == "full")
    assert len(wide) == 9
    banks, narrow = read(folder, "banks"), read(folder, "width4")
    assert len(banks) == len(narrow) == 6
    with (folder/"banks/projection_ranks.csv").open() as f:
        rank_rows = list(csv.DictReader(f))
    assert len(rank_rows) == 144
    for r in banks:
        rows = [item for item in rank_rows if item["name"] == r["name"]]
        assert sorted(int(item["layer"]) for item in rows) == list(range(24))
        assert all(item["family"] == "attn_w" and int(item["rank"]) == 1024
                   and float(item["smallest_retained"]) > float(item["rtol"]) == 1e-10
                   and float(item["largest_discarded"]) == 0
                   and item["sha256"] == r["sha256"]["final.pt"] for item in rows)
    groups = [
        ("Local MLP", [r for r in long if r["latent"] == 4]),
        ("Local MLP", [r for r in banks if r["latent"] == 4]),
        ("Local MLP", [r for r in banks if r["latent"] == 8]),
        ("Local MLP", [r for r in wide if r["config"]["model"]["decoder_mix"] == "local-mlp"]),
        ("Linear", [r for r in narrow if r["readout"] == "linear"]),
        ("Attention + MLP", [r for r in narrow if r["readout"] == "attention-mlp"]),
        ("Linear", [r for r in wide if r["config"]["model"]["decoder_mix"] == "none"]),
        ("Row attention", [r for r in wide if r["config"]["model"]["decoder_mix"] == "row-attn"]),
    ]
    table, curves = [], {}
    for label, group in groups:
        runs = triplet(group)
        losses = [check(r, splits, 6104) for r in runs]
        ms = [r["config"]["model"] for r in runs]
        d, b = ms[0]["latent"], ms[0]["decoder_banks"]
        assert all(m == ms[0] for m in ms)
        assert ms[0]["low_rank"] == 16 and ms[0]["mode"] == "latent"
        kind = ms[0].get("readout", ms[0]["decoder_mix"])
        assert kind == {"Local MLP":"local-mlp", "Attention + MLP":"attention-no-pos",
                         "Linear":"none", "Row attention":"row-attn"}[label]
        if label == "Local MLP":
            assert ms[0]["decoder_hidden"] == 32 and ms[0]["decoder_depth"] == 1
        if label == "Attention + MLP":
            assert ms[0]["tile_mlp_hidden"] == 32
        devices = ["3090", "3090 Ti", "3090"] if group[0] in banks else ["4090"]*3
        assert [r["config"]["device_info"]["name"] for r in runs] == ["NVIDIA GeForce RTX "+x for x in devices]
        for r in runs:
            fp16 = d == 16 and label == "Linear" and r["seed"] == 7
            assert r["config"]["resolved_amp"] == ("fp16" if fp16 else "bf16")
        counts = runs[0]["config"]["counts"]
        assert all(r["config"]["counts"]["stored_blocks"] == counts["stored_blocks"] for r in runs)
        macs = sum(generation_macs(d, label).values())
        table.append(dict(width=d, banks=None if label == "Attention + MLP" else b,
                          label=label, nll=losses, block=counts["stored_blocks"], macs=macs,
                          elapsed=[r["summary"]["last"]["elapsed_s"] for r in runs],
                          peak=[r["summary"]["last"]["peak_cuda_bytes"] for r in runs],
                          devices=devices))
        if label == "Local MLP" and b == 8 and d in (4,16):
            curves[d] = [{v["step"]:v["val_nll"] for v in r["curve"]} for r in runs]
    steps = list(range(250, 6001, 250))
    paired = {s: [[curves[d][i][step] for step in steps] for d in (4,16)] for i,s in enumerate(SEEDS)}
    assert all(0 < a-b < .2 for pair in paired.values() for a,b in zip(*pair))
    local, double, wider, wide_mlp, linear, attention = table[:6]
    assert all(a < b for a,b in zip(local["nll"], double["nll"]))
    assert all(w < m < n < l < a for w,m,n,l,a in zip(
        wide_mlp["nll"], wider["nll"], local["nll"], linear["nll"], attention["nll"]))
    scheduled = steps + [6104]
    gaps = []
    for a,b in zip(triplet(groups[0][1]), triplet(groups[5][1])):
        assert a["host"] == b["host"]
        x,y = [{v["step"]: v["val_nll"] for v in r["curve"] if v["step"] >= 250} for r in (a,b)]
        assert list(x) == list(y) == scheduled
        gaps.extend(y[i]-x[i] for i in scheduled)
    assert len(gaps) == 75 and min(gaps) > 0
    return dict(rows=table, steps=steps, curves=paired, sampledWins=len(gaps))


def embeddings(folder, splits, joint):
    records = read(folder, "joint" if joint else "embeddings")
    steps, batch, width = (6104,8,8) if joint else (611,4,4)
    assert len(records) == (12 if joint else 54)
    rows = []
    for arm, (token, position, k, p) in ARMS.items():
        if (joint and arm not in ("stored","position256","factor512","combined")) or (not joint and arm == "combined"):
            continue
        mode = "factor" if token.startswith("Factor") else "tile" if k else "stored"
        tp = 50257*1024 if not k else (50257+1024)*k if mode == "factor" else 50257*k + 576*(k//16)
        pp = 1024*p + 576*(p//16) if p else 1024**2
        row = dict(arm=arm, token=token, position=position, tokenParams=tp, positionParams=pp)
        for backbone in (("dawg",) if joint else ("dawg", "dense")):
            group = triplet([r for r in records if r["arm"] == arm and r.get("backbone","dawg") == backbone])
            block = (7_943_904 if joint else 7_120_752) if backbone == "dawg" else BLOCKS
            for r in group:
                c = r["config"]
                m, counts = c["model"], c["counts"]
                assert (m["token_mode"], m["token_values"], m["position_values"]) == (mode, k, p)
                assert c["resolved_amp"] == "bf16" and c["train"]["skip_nonfinite_grads"]
                assert counts["stored_blocks"] == block and counts["dense_equivalent"] == DENSE
                assert counts["stored"] == block+tp+pp+2048
                assert (counts["token_parameters"],counts["position_parameters"]) == (tp,pp)
                if backbone=="dawg":
                    assert (m["latent"],m["decoder_mix"],m["decoder_hidden"],m["low_rank"],m["decoder_banks"]) == (width,"local-mlp",32,16,8)
                    groups = {g["name"]: g for g in c["optimizer_groups"]}
                    # The embedding factors, codes, MLPs and banks share the base
                    # rate with the final LayerNorm, outside the block generator.
                    assert groups["base"]["num_params"] == tp + pp + 2048
                    assert groups["base"]["lr"] == .0003 and groups["seed_decoder"]["lr"] == .01
                else:
                    assert m["mode"] == "dense"
            row[backbone] = [check(r,splits,steps,batch) for r in group]
            row[backbone+"Total"] = block+tp+pp+2048
            devices = [(r["host"],r["config"]["device_info"]["name"]) for r in group]
            if not rows and backbone == "dawg":
                reference = devices
            assert devices == reference
            if joint:
                assert all("RTX 4090" in gpu for _,gpu in devices)
                row["elapsed"] = [r["summary"]["last"]["elapsed_s"] for r in group]
                row["peak"] = [r["summary"]["last"]["peak_cuda_bytes"] for r in group]
        rows.append(row)
    return rows


def confirmation(root):
    folder = root/"dawg_v4"
    splits = read(folder)[0]["config"]["data_provenance"]["splits"]
    data = decoders(folder, splits)
    data["screen"] = embeddings(folder, splits, False)
    data["joint"] = embeddings(folder, splits, True)
    stack = sum(generation_macs(8, "Local MLP").values())
    for r in data["joint"]:
        proj = 50257*512*1024 if r["token"] == "Factor 512" else 0
        pos = 1024*16*(2*32*16+64*16) if r["position"] == "Generated" else 0
        r["macs"] = dict(stack=stack, token=proj, position=pos)
        assert all(x>0 for x in r["peak"] + r["elapsed"])
    return data


def confirmation_sources(root, short_names):
    """Index each additional attempt once, including exploratory and unsuccessful trials."""
    sources = []
    folder = root/"dawg_v4"
    for r in read(folder):
        if r["group"] == "pilot10m":
            label = "decoder pilot"
        elif r["group"] == "screen10m" and r["name"] not in short_names:
            label = "MLP shapes"
        else:
            continue  # Main width screen and original 100M attempts are indexed separately.
        sources.append((label, SOURCE+"#"+r["name"], r["status"]))
    for study, label in (("attention_decoder", "direct attention"), ("positions", "position signals")):
        for r in read(folder, study):
            sources.append((label, f"dawg_v4/{study}/runs.jsonl#"+r["name"], r["status"]))
    for study in ("long","banks","width4"):
        for r in read(folder, study):
            if r["status"] != "not_needed" and not (study == "long" and r["group"] == "width4"):
                sources.append(("decoder confirmation", f"dawg_v4/{study}/runs.jsonl#"+r["name"], r["status"]))
    for key, r in json.loads((folder/"stability/runs.json").read_text()).items():
        sources.append(("decoder confirmation", "dawg_v4/stability/runs.json#"+key, r["status"]))
    for study in ("embeddings", "joint", "tile_ids"):
        for r in read(folder, study):
            sources.append((study.replace("_"," ")+" study", f"dawg_v4/{study}/runs.jsonl#"+r["name"], r["status"]))
    return sources
