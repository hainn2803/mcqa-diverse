#!/usr/bin/env python3
"""Full-vector residual-stream interchange for FP in Diverse Objects.

FP is 1-based. Layers are 0-based decoder block outputs (resid_post).
Default: question_object, question_mark and last_token, all layers, saved calibration split.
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
OBJECTS = ("ball", "car", "cup", "book", "chair", "table", "bag", "hat", "shoe", "bottle", "plate", "box")
COLORS = ("red", "blue", "green", "yellow", "black", "white", "purple", "orange")
DEFAULT_POSITIONS = ("question_object", "question_mark", "last_token")
ALL_POSITIONS = (*DEFAULT_POSITIONS, "question_color", "question_is",
                 "context_end")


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
    return dict(prompt=prompt, spans=spans, colors=dict(colors), X=query,
                order=list(order), FP=fp, C_chosen=chosen,
                options=list(options), AP=ap, AT=LETTERS[ap - 1], Y=LETTERS[ap - 1])


def validate_pair(pair):
    b, s = pair['base'], pair['source']
    for key in ('colors', 'X', 'C_chosen', 'options', 'AP', 'AT', 'Y'):
        assert b[key] == s[key], key
    assert set(b['order']) == set(s['order']) == set(b['colors'])
    assert len(set(b['colors'].values())) == len(b['order'])
    assert set(b['colors'].values()) <= set(b['options'])
    i, j = b['FP'] - 1, s['FP'] - 1
    assert i != j and b['order'][i] == s['order'][j] == b['X']
    expected_order = b['order'].copy()
    expected_order[i], expected_order[j] = expected_order[j], expected_order[i]
    assert s['order'] == expected_order
    cf_object = b['order'][j]
    cf_color = b['colors'][cf_object]
    cf_ap = b['options'].index(cf_color) + 1
    assert pair['cf_object'] == cf_object and pair['cf_color'] == cf_color
    assert pair['cf_ap'] == cf_ap
    assert pair['y_cf'] == LETTERS[cf_ap - 1] != b['Y']


def make_pair(colors, order, query, options, target_index):
    base = make_example(colors, order, query, options)
    source_order = list(order)
    i = order.index(query)
    assert i != target_index
    source_order[i], source_order[target_index] = source_order[target_index], source_order[i]
    source = make_example(colors, source_order, query, options)
    cf_object = order[target_index]
    cf_color = colors[cf_object]
    cf_ap = options.index(cf_color) + 1
    pair = dict(base=base, source=source, y_cf=LETTERS[cf_ap - 1],
                cf_ap=cf_ap, cf_color=cf_color, cf_object=cf_object)
    validate_pair(pair)
    return pair


def generate_pairs(seed, n_objects=2, object_pool=OBJECTS, limit=100000):
    rng = random.Random(seed)
    pool = tuple(object_pool)
    if not 2 <= n_objects <= min(4, len(pool)) or len(set(pool)) != len(pool):
        raise ValueError('Need 2–4 facts and enough distinct object names')
    # Stratify candidate queries and directed FP transitions in shuffled cycles.
    strata = list(itertools.product(pool, itertools.permutations(range(n_objects), 2)))
    seen = set()
    pair_id = 0
    attempts = 0
    while pair_id < limit and attempts < limit * 20:
        rng.shuffle(strata)
        for query, (i, j) in strata:
            attempts += 1
            if pair_id >= limit:
                return
            other_objects = rng.sample([obj for obj in pool if obj != query], n_objects - 1)
            order = other_objects.copy()
            order.insert(i, query)
            options = rng.sample(COLORS, 4)
            colors = dict(zip(order, rng.sample(options, n_objects)))
            pair = make_pair(colors, order, query, options, j)
            # Deduplicate unordered prompt pairs, including reversed orientation.
            key = tuple(sorted((pair['base']['prompt'], pair['source']['prompt'])))
            if key in seen:
                continue
            seen.add(key)
            pair['pair_id'] = pair_id
            pair_id += 1
            yield pair
        # A finite attempt budget avoids hanging for tiny custom pools.
        # The normal default pool has far more than 100k distinct pairs.
        if len(seen) >= limit:
            return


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
    from diverse_objects_fp_dataset import load_dataset, check_output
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
        print("WARNING: last_token is diagnostic only, cannot mediate earlier AP tokens.")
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
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    parser.add_argument("--dataset", required=True, help="Saved dataset folder")
    parser.add_argument("--split", choices=["train", "cal", "test"], default="cal")
    parser.add_argument("--output", default="results_fp_diverse_full_vector_seed0")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
