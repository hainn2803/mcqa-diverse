#!/usr/bin/env python3
"""Full-vector residual-stream interchange for FP in Two Objects.

FP is 1-based. Layers are 0-based decoder block outputs (resid_post).
Default: question_object and question_mark, all layers, 400 clean pairs.
No training, no projection, no modifications to existing experiment files.
"""
import argparse
import csv
import itertools
import json
import random
from pathlib import Path

import torch

LETTERS = "ABCD"
OBJECTS = ("ball", "car")
COLORS = ("red", "blue", "green", "yellow", "black", "white", "purple", "orange")
DEFAULT_POSITIONS = (
    "question_object",
    "question_mark",
    "last_token",
)
ALL_POSITIONS = (*DEFAULT_POSITIONS, "question_color", "question_is",
                 "context_end", "last_token")


def make_prompt(colors, order, query, options):
    # Edit this function to match the exact template of the existing experiment.
    context = "\n".join(f"The {obj} is {colors[obj]}." for obj in order)
    prefix = context + "\n\nWhich color is the "
    question = prefix + query + "?"
    prompt = question + "\n\n"
    for letter, color in zip(LETTERS, options):
        prompt += f"{letter}. {color}\n"
    prompt += "\nAnswer:"
    # Character offsets: resolve separately for base and source using the tokenizer.
    spans = {
        "question_object": (len(prefix), len(prefix) + len(query)),
        "question_mark": (len(question) - 1, len(question)),
        "question_color": (len(context) + 8, len(context) + 13),
        "question_is": (len(context) + 14, len(context) + 16),
        "context_end": (len(context) - 1, len(context)),
    }
    assert prompt[slice(*spans["question_object"])] == query
    assert prompt[slice(*spans["question_mark"])] == "?"
    assert prompt[slice(*spans["question_color"])] == "color"
    assert prompt[slice(*spans["question_is"])] == "is"
    return prompt, spans


def make_example(colors, order, query, options):
    fp = order.index(query) + 1
    chosen = colors[query]
    ap = options.index(chosen) + 1
    prompt, spans = make_prompt(colors, order, query, options)
    return dict(prompt=prompt, spans=spans, C1=colors["ball"],
                C2=colors["car"], X=query, order=list(order), FP=fp,
                C_chosen=chosen, options=list(options), AP=ap,
                AT=LETTERS[ap - 1], Y=LETTERS[ap - 1])


def make_pair(colors, order, query, options):
    base = make_example(colors, order, query, options)
    source = make_example(colors, order[::-1], query, options)
    # Structural intervention: replace FP only; read color from BASE fact order.
    cf_color = colors[base["order"][source["FP"] - 1]]
    cf_ap = base["options"].index(cf_color) + 1
    y_cf = LETTERS[cf_ap - 1]
    for key in ("C1", "C2", "X", "C_chosen", "options", "AP", "AT", "Y"):
        assert base[key] == source[key], key
    assert base["order"] == source["order"][::-1]
    assert base["FP"] != source["FP"]
    assert base["C1"] != base["C2"]
    assert y_cf != base["Y"] and y_cf != source["Y"]
    return dict(base=base, source=source, y_cf=y_cf, cf_ap=cf_ap,
                cf_color=cf_color)


def generate_pairs(seed):
    rng = random.Random(seed)
    specs = []
    # One orientation per scene/query/options; no reverse-pair duplicates.
    for options in itertools.permutations(COLORS, 4):
        for c1, c2 in itertools.permutations(options, 2):
            for query in OBJECTS:
                specs.append((options, c1, c2, query))
    rng.shuffle(specs)
    for i, (options, c1, c2, query) in enumerate(specs):
        colors = dict(ball=c1, car=c2)
        order = OBJECTS if rng.randrange(2) == 0 else OBJECTS[::-1]
        pair = make_pair(colors, order, query, options)
        pair["pair_id"] = i
        yield pair


def batches(items, size):
    it = iter(items)
    while True:
        batch = list(itertools.islice(it, size))
        if not batch:
            return
        yield batch


def encode_batch(tokenizer, examples, positions, device):
    prompts = [ex["prompt"] for ex in examples]
    encoded = tokenizer(prompts, padding=True, return_offsets_mapping=True,
                        return_tensors="pt", add_special_tokens=True)
    offsets = encoded.pop("offset_mapping").tolist()
    mask = encoded["attention_mask"]
    last = mask.sum(dim=1) - 1  # right padding only
    pos = {name: [] for name in positions}
    for i, ex in enumerate(examples):
        for name in positions:
            if name == "last_token":
                index = int(last[i])
            else:
                lo, hi = ex["spans"][name]
                hits = []
                for j, (a, b) in enumerate(offsets[i]):
                    if a < hi and b > lo and b > a and mask[i, j]:
                        hits.append(j)
                if not hits:
                    raise ValueError(f"Cannot resolve {name}: {ex['prompt']!r}")
                index = hits[-1]  # last subtoken of object / span
            assert 0 <= index <= int(last[i])
            pos[name].append(index)
    # Do not pass tokenizer-only fields to the model.
    inputs = {k: encoded[k].to(device) for k in ("input_ids", "attention_mask")}
    return inputs, {k: torch.tensor(v) for k, v in pos.items()}, last


def answer_ids(tokenizer, prompt):
    prefix_ids = tokenizer(prompt, add_special_tokens=True)["input_ids"]
    result = []
    for letter in LETTERS:
        complete = tokenizer(prompt + " " + letter, add_special_tokens=True)["input_ids"]
        if complete[:-1] != prefix_ids:
            raise ValueError(f"Answer continuation {letter!r} is not a single appended token")
        result.append(complete[-1])
    assert len(set(result)) == 4
    return result


def hidden(output):
    return output[0] if isinstance(output, tuple) else output


def replace_hidden(output, h):
    return (h, *output[1:]) if isinstance(output, tuple) else h


def cache_hook(storage, layer, positions):
    def hook(module, inputs, output):
        h = hidden(output)
        rows = torch.arange(h.shape[0], device=h.device)
        for name, indices in positions.items():
            storage[(layer, name)] = h[rows, indices.to(h.device)].detach().clone()
    return hook


def patch_hook(donor, indices):
    def hook(module, inputs, output):
        h = hidden(output).clone()
        rows = torch.arange(h.shape[0], device=h.device)
        h[rows, indices.to(h.device)] = donor.to(device=h.device, dtype=h.dtype)
        return replace_hidden(output, h)
    return hook


@torch.inference_mode()
def predict(model, inputs, last, ids):
    output = model(**inputs, use_cache=False)
    logits = output.logits
    rows = torch.arange(logits.shape[0], device=logits.device)
    logits = logits[rows, last.to(logits.device)].float()
    choice_ids = torch.tensor(ids, device=logits.device)
    scores = logits.index_select(-1, choice_ids)
    pred = scores.argmax(-1).cpu().tolist()
    raw = logits.argmax(-1).cpu().tolist()
    return [LETTERS[x] for x in pred], raw, scores.cpu().tolist()


def save_jsonl(path, rows):
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def clean_bank(model, tokenizer, device, ids, args):
    accepted = []
    seen = correct_base = correct_source = correct_both = 0
    for batch in batches(generate_pairs(args.seed), args.batch_size):
        if seen >= args.max_candidates:
            break
        batch = batch[:args.max_candidates - seen]
        examples_b = [p["base"] for p in batch]
        examples_s = [p["source"] for p in batch]
        b, _, bl = encode_batch(tokenizer, examples_b, (), device)
        s, _, sl = encode_batch(tokenizer, examples_s, (), device)
        bp, br, _ = predict(model, b, bl, ids)
        sp, sr, _ = predict(model, s, sl, ids)
        for i, p in enumerate(batch):
            # Verify answer tokenization for every candidate prompt.
            assert answer_ids(tokenizer, p["base"]["prompt"]) == ids
            assert answer_ids(tokenizer, p["source"]["prompt"]) == ids
            y = p["base"]["Y"]
            okb, oks = bp[i] == y, sp[i] == y
            if args.strict_clean:
                okb = okb and br[i] == ids[LETTERS.index(y)]
                oks = oks and sr[i] == ids[LETTERS.index(y)]
            seen += 1
            correct_base += okb
            correct_source += oks
            correct_both += okb and oks
            if okb and oks:
                p["base_pred"] = bp[i]
                p["source_pred"] = sp[i]
                p["base_raw_id"] = br[i]
                p["source_raw_id"] = sr[i]
                accepted.append(p)
            if len(accepted) == args.n_pairs:
                break
        if len(accepted) == args.n_pairs:
            break
    info = dict(candidates_seen=seen, clean_base_acc=correct_base / max(seen, 1),
                clean_source_acc=correct_source / max(seen, 1),
                clean_pair_acc=correct_both / max(seen, 1), accepted=len(accepted))
    print("Clean bank:", info, flush=True)
    if len(accepted) != args.n_pairs:
        raise RuntimeError(f"Only {len(accepted)} clean pairs found: {info}")
    return accepted, info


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
    ax.set_title("FP controlled | Full-vector interchange accuracy")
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
    if args.n_pairs < 1 or args.batch_size < 1 or args.max_candidates < args.n_pairs:
        raise ValueError("Invalid sample/batch counts")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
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
        print("WARNING: last_token is diagnostic only, cannot mediate earlier AP tokens.")
    example = next(generate_pairs(args.seed))["base"]
    ids = answer_ids(tokenizer, example["prompt"])
    print("Answer token IDs:", dict(zip(LETTERS, ids)), flush=True)
    pairs, clean_info = clean_bank(model, tokenizer, device, ids, args)
    save_jsonl(output / "pairs.jsonl", pairs)
    metadata = dict(vars(args), layers=layers, answer_ids=dict(zip(LETTERS, ids)),
                    hook="decoder_block_output", clean=clean_info,
                    iia="argmax among A/B/C/D; raw_iia also reported")
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2))
    counts = {(p, l): dict(n=0, cf=0, raw_cf=0, base=0, other=0)
              for p in positions for l in layers}
    with (output / "predictions.csv").open("w", newline="") as f:
        fields = ["pair_id", "position", "layer", "base_token_index", "source_token_index",
                  "base_token", "source_token", "base_FP", "source_FP", "Y_base",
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
            rows.append(dict(variable="FP", position=position, layer=layer, n=n,
                             iia=c["cf"]/n, raw_iia=c["raw_cf"]/n,
                             base_retention=c["base"]/n, other_rate=c["other"]/n,
                             n_cf=c["cf"], n_base=c["base"], n_other=c["other"]))
    with (output / "full_vector_iia.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plot_heatmap(rows, positions, layers, output / "full_vector_iia.png")
    for row in sorted(rows, key=lambda r: r["iia"], reverse=True)[:10]:
        print(row)
    print("Results:", output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="meta-llama/Llama-3.1-8B")
    parser.add_argument("--positions", nargs="+", choices=ALL_POSITIONS, default=list(DEFAULT_POSITIONS))
    parser.add_argument("--layers", nargs="+", type=int, default=None)
    parser.add_argument("--n-pairs", type=int, default=400)
    parser.add_argument("--max-candidates", type=int, default=10000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    parser.add_argument("--output", default="results_fp_full_vector_seed0")
    parser.add_argument("--strict-clean", action="store_true", help="Require exact full-vocabulary answer token as well as MCQA correctness")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
