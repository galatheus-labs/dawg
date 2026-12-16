"""The six matched short-budget decoders and a separate longer-budget control."""
import csv
import json
import math
from statistics import mean

from short_codes import SEEDS, SOURCE

HYBRID = "dawg_v4/attention_mlp/runs.jsonl"
LONG = "dawg_v4/long/runs.jsonl"
LABELS = ("Linear", "Local MLP", "Attention + MLP")


def generation_macs(d, decoder):
    """Matrix-product MACs to build all 24 blocks once, before token processing."""
    assert decoder in (*LABELS, "Row attention") and d in (4, 8, 16)
    w, tile, layers = 1024, 64, 24
    matrices = ((3*w, w), (w, w), (4*w, w), (w, 4*w))
    # The four biases and four LayerNorm vectors always use a linear decoder.
    vectors = 13*w // tile
    per_layer = sum(r*(c//tile) for r, c in matrices) + vectors
    transition = (layers-1) * per_layer * (2*d+1) * 256
    correction = layers * sum(r*c*16 for r, c in matrices)
    readout = vectors * d * tile
    for rows, columns in matrices:
        t = columns // tile
        if decoder == "Attention + MLP":
            # V, Q, K projections, QK^T, AV, then the two local projections.
            cost = d*(tile+2*d) + t*(d+tile) + 2*tile*32
        elif decoder == "Row attention":
            cost = 4*d*d + 2*t*d + d*tile
        else:
            cost = d*tile + (2*d*32 if decoder == "Local MLP" else 0)
        readout += rows*t*cost
    return dict(transition=transition, readout=layers*readout, correction=correction)


def frontier(rows, cost):
    """Indices of points not dominated on the given cost and mean validation NLL."""
    points = [(r[cost], mean(r["nll"])) for r in rows]
    return [i for i, p in enumerate(points) if not any(
        x <= p[0] and y <= p[1] and (x, y) != p for x, y in points)]


def tradeoffs(root, short):
    def read(file):
        return list(map(json.loads, (root/file).read_text().splitlines()))

    original = read(SOURCE)
    extra = read(HYBRID)
    screen = [r for r in original if r["group"] == "screen10m"]
    by_key = {(r["latent"], r["hidden"], r["depth"], r["seed"]): r for r in screen}
    hybrid = {(r["latent"], r["seed"]): r for r in extra}
    assert len(hybrid) == len(extra) == 6
    trials = {(t["width"], t["hidden"]): t for t in short["trials"]}
    sources = [("tile attention and MLP", HYBRID+"#"+r["name"], "full") for r in extra]

    def validate(r, ref, steps):
        c, baseline = r["config"], ref["config"]
        assert c["device_info"]["name"] == baseline["device_info"]["name"]
        assert c["resolved_amp"] == "bf16" and not c["train"]["synthetic"]
        for split in ("train", "val"):
            def digest(cfg):
                return cfg["data_provenance"]["splits"][split]["sha256_uint16_le"]
            assert digest(c) == digest(baseline)
        assert r["status"] == "full" and r["sha256"]
        last = r["summary"]["last"]
        assert last == r["curve"][-1] and last["tokens"] == steps*16384 and last["step"] == steps
        assert not r["summary"]["skipped_nonfinite_steps"]
        assert last["peak_cuda_bytes"] > 0 and last["elapsed_s"] > 0
        assert math.isclose(last["wall_tokens_per_s"], last["tokens"]/last["elapsed_s"])
        ev = r["full_val"]
        assert ev["tokens"] == 999424 and ev["amp_mode"] == "bf16" and math.isfinite(ev["val_nll"])
        assert ev["stored_block_params"] == c["counts"]["stored_blocks"]
        assert ev["checkpoint"].endswith("/"+r["name"]+"/final.pt")
        return last

    rows = []
    for d in (4, 16):
        for label in LABELS:
            nll, elapsed, peak = [], [], []
            local = label == "Local MLP"
            trial = trials[d, 32 if local else 0]
            block = trial["block"]
            if label == "Attention + MLP":
                # Replace matrix banks. Retain the eight vector decoders.
                block += 4 * (d*(64+2*d) + 2*64*32 - 8*64*d)
            for i, s in enumerate(SEEDS):
                ref = by_key[d, 0, 0, s]
                if label == "Attention + MLP":
                    r = hybrid[d, s]
                else:
                    r = by_key[d, 32, 1, s] if local else ref
                    assert trial["nll"][i] == r["full_val"]["val_nll"]
                last = validate(r, ref, 611)
                config = r["config"]
                t, m, counts = config["train"], config["model"], config["counts"]
                assert (t["seed"], t["eval_every"], t["eval_batches"]) == (s, 50, 8)
                assert dict(t, out=None) == dict(ref["config"]["train"], out=None)
                expected = dict(ref["config"]["model"])
                if local:
                    expected.update(decoder_mix="local-mlp", decoder_hidden=32)
                if label == "Attention + MLP":
                    expected.update(readout="attention-no-pos", tile_mlp_hidden=32)
                assert m == expected and m["checkpoint_blocks"] and m["depth_key"]
                assert (m["transition_layers"], m["predictor_hidden"], m["history"]) == (2, 256, 1)
                assert not any(m[k] for k in ("transition_norm", "conv_kernel", "nonlinear_decoder", "correction"))
                assert counts["stored_blocks"] == block and counts["stored"] == block + short["shared"]
                nll.append(r["full_val"]["val_nll"])
                elapsed.append(last["elapsed_s"])
                peak.append(last["peak_cuda_bytes"])
            macs = generation_macs(d, label)
            rows.append(dict(width=d, label=label, block=block, total=block+short["shared"],
                             parts=macs, macs=sum(macs.values()), peak=max(peak), peaks=peak,
                             elapsed=elapsed, nll=nll))
    for r in rows:
        r["time"] = mean(x/y for x, y in zip(r["elapsed"], rows[0]["elapsed"]))
    # Keep the original width-16 attempts separate from later retries.
    confirmation = [r for r in original if r["group"] == "confirm100m"]
    failed = [r for r in confirmation if r["status"] == "failed"]
    assert len(confirmation) == 9 and len(failed) == 6
    assert all("non-finite norm" in r["error"] for r in failed)
    wide = {r["seed"]: r for r in confirmation if r["mix"] == "local-mlp"}
    assert {s: r["status"] for s, r in wide.items()} == {7:"failed", 1234:"failed", 2025:"full"}
    narrow = {r["seed"]:r for r in read(LONG) if r["group"] == "width4" and r["precision"] == "bf16"}
    checkpoints = []
    for s in SEEDS:
        a, b = narrow[s], wide[s]
        validate(a, b, 6104)
        assert a["config"]["model"] == by_key[4, 32, 1, s]["config"]["model"]
        for r in (a, b):
            assert r["config"]["train"]["warmup"] == 200
        samples = {x["step"]: x["val_nll"] for x in a["curve"]}
        shared = [x for x in b["curve"] if x["step"] >= 250]
        assert [x["step"] for x in shared] == list(range(250, {7:4750, 1234:5250, 2025:6000}[s]+1, 250)) + ([6104] if s == 2025 else [])
        assert all(samples[x["step"]] > x["val_nll"] for x in shared)
        sources.append(("long width control", LONG+"#"+a["name"], "full"))
        checkpoints.append(a)
    validate(wide[2025], wide[2025], 6104)
    assert wide[2025]["config"]["model"] == by_key[16, 32, 1, 2025]["config"]["model"]
    sources.extend(("long width control", SOURCE+"#"+r["name"], r["status"]) for r in confirmation)
    checkpoints.extend([by_key[8, 32, 1, 2025], wide[2025]])
    pair = [r["full_val"]["val_nll"] for r in (narrow[2025], wide[2025])]
    return rows, sources, pair, projection_ranks(root, checkpoints)


def projection_ranks(root, checkpoints):
    """Join each reported rank to the exact archived weights used for validation."""
    with (root/"dawg_v4/projection_ranks.csv").open() as f:
        measurements = list(csv.DictReader(f))
    assert len(measurements) == 129
    result = []
    for r in checkpoints:
        d = r["latent"]
        ranks = {}
        for item in measurements:
            if item["name"] != r["name"]:
                continue
            assert item["sha256"] == r["sha256"]["final.pt"]
            assert float(item["rtol"]) == 1e-10
            assert 0 <= float(item["largest_discarded"]) < 1e-10 < float(item["smallest_retained"]) <= 1
            key = (item["family"], item["layer"])
            assert key not in ranks
            ranks[key] = int(item["rank"])
        base = 16 * min(64, 8*d)
        layer_rank = min(1024, base + 16)
        assert all(ranks.pop(("attn_w", str(i))) == layer_rank for i in range(24))
        stacks = [ranks.pop((f,"stack")) for f in ("qkv_w", "attn_w", "up_w")] if d == 4 else []
        assert not ranks and all(v == base + 24*16 for v in stacks)
        result.append(dict(width=d, seed=r["seed"], targets=10 if r["steps"]==611 else 100,
                           nll=r["full_val"]["val_nll"], rank=layer_rank, stacks=stacks))
    return result
