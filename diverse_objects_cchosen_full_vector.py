#!/usr/bin/env python3
"""Full-vector C_chosen sweep, using saved controlled dataset and all decoder layers."""
import argparse
import csv
import json
from pathlib import Path
import torch
from diverse_objects_fp_full_vector import (
    LETTERS, batches, encode_batch, answer_ids, predict,
    cache_hook, patch_hook, save_jsonl,
)
from diverse_objects_cchosen_dataset import POSITIONS
ALL_POSITIONS = POSITIONS
DEFAULT_POSITIONS = POSITIONS

def plot_heatmap(rows, positions, layers, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    scores = {(r["position"], r["layer"]): r["iia"] for r in rows}
    matrix = [[scores[(p, l)] for l in layers] for p in positions]
    fig, ax = plt.subplots(figsize=(max(8, len(layers) * .44), 1.7 + len(positions) * .65))
    im = ax.imshow(matrix, vmin=0, vmax=1, cmap="viridis", aspect="auto")
    ax.set_xticks(range(len(layers)), layers)
    ax.set_yticks(range(len(positions)), positions)
    ax.set_xlabel("Decoder block index (resid_post)")
    ax.set_title("C_chosen controlled | Full-vector interchange accuracy")
    for i, values in enumerate(matrix):
        for j, val in enumerate(values):
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if val < .55 else "black")
    fig.colorbar(im, ax=ax, label="IIA")
    fig.tight_layout()
    fig.savefig(output, dpi=200)
    plt.close(fig)


def run(args):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from diverse_objects_cchosen_dataset import load_dataset, check_output
    if args.batch_size < 1:
        raise ValueError('Invalid batch size')
    output = Path(args.output)
    check_output(output)
    banks, dataset_meta = load_dataset(args.dataset, args.model, args.dtype)
    pairs = banks[args.split]
    clean_info = dataset_meta['clean'][args.split]
    torch.manual_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    if not tokenizer.is_fast:
        raise RuntimeError("Fast tokenizer required for offset mappings")
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    device = torch.device(args.device)
    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16,
             "float32": torch.float32}[args.dtype]
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype)
    model.to(device).eval()
    blocks = model.model.layers  # Llama decoder blocks
    layers = list(range(len(blocks))) if args.layers is None else args.layers
    positions = args.positions
    if len(set(layers)) != len(layers) or not all(0 <= l < len(blocks) for l in layers):
        raise ValueError("Invalid or duplicate layer indices")
    if len(set(positions)) != len(positions):
        raise ValueError("Duplicate positions")
    if "last_token" in positions:
        print("WARNING: last_token is diagnostic only; options are visible and it cannot mediate earlier AP tokens.")
    example = pairs[0]["base"]
    ids = answer_ids(tokenizer, example["prompt"])
    print("Answer token IDs:", dict(zip(LETTERS, ids)), flush=True)
    if dict(zip(LETTERS, ids)) != dataset_meta["answer_ids"]:
        raise ValueError("Answer token IDs differ from dataset")
    check_output(output)
    output.mkdir(parents=True, exist_ok=True)
    save_jsonl(output / "pairs.jsonl", pairs)
    metadata = dict(vars(args), layers=layers, answer_ids=dict(zip(LETTERS, ids)),
                    hook="decoder_block_output", clean=clean_info, dataset_sha256=dataset_meta["sha256"],
                    iia="argmax among A/B/C/D; raw_iia also reported")
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2))
    counts = {(p, l): dict(n=0, cf=0, raw_cf=0, base=0, other=0)
              for p in positions for l in layers}
    with (output / "predictions.csv").open("w", newline="") as f:
        fields = ["pair_id", "position", "layer", "base_token_index", "source_token_index",
                  "base_token", "source_token", "base_FP", "source_FP", "base_C_chosen", "source_C_chosen", "query", "Y_base",
                  "Y_source", "Y_cf", "Y_pred", "raw_token_id", "raw_is_cf", "is_cf",
                  "logit_A", "logit_B", "logit_C", "logit_D"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for batch_idx, batch in enumerate(batches(pairs, args.batch_size)):
            b, bpos, bl = encode_batch(tokenizer, [p["base"] for p in batch], positions, device)
            s, spos, sl = encode_batch(tokenizer, [p["source"] for p in batch], positions, device)
            storage = {}
            handles = []
            try:
                for layer in layers:
                    handles.append(blocks[layer].register_forward_hook(cache_hook(storage, layer, spos)))
                predict(model, s, sl, ids)
            finally:
                for handle in handles:
                    handle.remove()
            # Same bank across all positions and layers; only one vector changed per sample.
            b_ids = b["input_ids"].cpu()
            s_ids = s["input_ids"].cpu()
            for position in positions:
                for layer in layers:
                    handle = blocks[layer].register_forward_hook(
                        patch_hook(storage[(layer, position)], bpos[position]))
                    try:
                        pred, raw, scores = predict(model, b, bl, ids)
                    finally:
                        handle.remove()
                    c = counts[(position, layer)]
                    for i, pair in enumerate(batch):
                        y_cf = pair["y_cf"]
                        y_base = pair["base"]["Y"]
                        hit = pred[i] == y_cf
                        raw_hit = raw[i] == ids[LETTERS.index(y_cf)]
                        unchanged = pred[i] == y_base
                        c["n"] += 1
                        c["cf"] += hit
                        c["raw_cf"] += raw_hit
                        c["base"] += unchanged
                        c["other"] += not (hit or unchanged)
                        bi, si = int(bpos[position][i]), int(spos[position][i])
                        row = dict(pair_id=pair["pair_id"], position=position, layer=layer,
                                   base_token_index=bi, source_token_index=si,
                                   base_token=tokenizer.convert_ids_to_tokens(int(b_ids[i, bi])),
                                   source_token=tokenizer.convert_ids_to_tokens(int(s_ids[i, si])),
                                   base_FP=pair["base"]["FP"], source_FP=pair["source"]["FP"],
                                   base_C_chosen=pair["base"]["C_chosen"], source_C_chosen=pair["source"]["C_chosen"], query=pair["base"]["X"],
                                   Y_base=y_base, Y_source=pair["source"]["Y"], Y_cf=y_cf,
                                   Y_pred=pred[i], raw_token_id=raw[i], raw_is_cf=int(raw_hit),
                                   is_cf=int(hit))
                        row.update({f"logit_{letter}": score for letter, score in zip(LETTERS, scores[i])})
                        writer.writerow(row)
            f.flush()
            print(f"Patched {min((batch_idx + 1)*args.batch_size, len(pairs))}/{len(pairs)} pairs", flush=True)
    rows = []
    for position in positions:
        for layer in layers:
            c = counts[(position, layer)]
            n = c["n"]
            assert n == len(pairs) and c["cf"] + c["base"] + c["other"] == n
            rows.append(dict(variable="C_chosen", position=position, layer=layer, n=n,
                             iia=c["cf"]/n, raw_iia=c["raw_cf"]/n,
                             base_retention=c["base"]/n, other_rate=c["other"]/n,
                             n_cf=c["cf"], n_base=c["base"], n_other=c["other"]))
    with (output / "full_vector_iia.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plot_heatmap(rows, positions, layers, output / "full_vector_iia.png")
    for position in positions:
        best = max((r for r in rows if r["position"] == position), key=lambda r: r["iia"])
        print("Best by position:", best)
    for row in sorted(rows, key=lambda r: r["iia"], reverse=True)[:10]:
        print(row)
    print("Results:", output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="meta-llama/Llama-3.1-8B")
    parser.add_argument("--positions", nargs="+", choices=ALL_POSITIONS, default=list(DEFAULT_POSITIONS))
    parser.add_argument("--layers", nargs="+", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    parser.add_argument("--dataset", required=True, help="Saved dataset folder")
    parser.add_argument("--split", choices=["train", "cal", "test"], default="cal")
    parser.add_argument("--output", default="results_cchosen_diverse_full_vector_seed0")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
