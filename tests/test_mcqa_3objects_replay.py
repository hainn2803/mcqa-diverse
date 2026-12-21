import json
import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import eval_mcqa_3objects_replay as replay
import mcqa_dataset_3objects as data


class TestReplay(unittest.TestCase):
    def test_successful_change_filter(self):
        # changed correctly, clean wrong, unchanged target, patch wrong, patch inert
        for mode in ("controlled", "sensitive"):
            keep = replay.eligible_indices(mode, "AAAAA", "BBABB", "ACAAA", "BBACA")
            self.assertEqual(keep, [0])
        self.assertEqual(replay.eligible_indices("sensitive", "ABC", "ABC", "ABC", "ABC"), [])
        self.assertEqual(replay.eligible_indices("invariance", "ABC", "ABC", [], "AXY"), [0, 1, 2])
        with self.assertRaises(ValueError):
            replay.eligible_indices("invariance", "ABC", "ABA", [], [])

    def test_grid_and_reuse(self):
        self.assertEqual(len(replay.CONFIGS), 27)
        self.assertEqual(len(replay.PATHS), 12)
        self.assertEqual({c["O1_swap"] for c in replay.LAYERS.values()}, {0, 2, 4})
        runs = {tag: {v: (v, layer) for v, layer in config.items()}
                for tag, config in replay.LAYERS.items()}
        grouped = replay.replay_groups(runs, "O1_swap")
        self.assertEqual(len(grouped), 3)
        self.assertEqual(sum(map(len, grouped.values())), 3 * (1 + 3 + 3))
        # A GDAS checkpoint at the same layer can depend on downstream handles.
        runs[replay.CONFIGS[0]]["O1_swap"] = "other"
        self.assertEqual(len(replay.replay_groups(runs, "O1_swap")), 4)

    def test_check_full_nested_grid_and_moved_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root / "dim64" / "GDAS-R"
            banks = {}
            for mode in replay.MODES:
                for v in data.VARS:
                    path = data.bank_path(root, "test", mode, v)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.touch()
                    banks[str(path.relative_to(root))] = dict(n=400)
            (root/"metadata.json").write_text(json.dumps(dict(
                schema=data.SCHEMA, model="test", dtype="float32", banks=banks)))
            for tag, config in replay.LAYERS.items():
                directory = run / replay.CODES["GDAS-R"] / tag
                directory.mkdir(parents=True)
                handles = {}
                for v, layer in config.items():
                    tail = Path("cache/trained_handles") / f"{v}_L{layer}" / "key/das.pt"
                    (run/tail).parent.mkdir(parents=True, exist_ok=True)
                    (run/tail).touch()
                    handles[v] = dict(checkpoint=str(Path("/old/path")/tail), layer=layer)
                settings = dict(config=config, handles=handles, dim=64, seed=0, model="test",
                                dtype="float32", method=replay.CODES["GDAS-R"])
                (directory/"settings.json").write_text(json.dumps(settings))
            args = SimpleNamespace(root=root, dim=64, method="GDAS-R", seed=0, dataset=root)
            self.assertEqual(set(replay.plan(args)[-1]), set(replay.CONFIGS))
            metrics = directory / "metrics.json"
            metrics.write_text(json.dumps({"Q": {"sensitive": {"direct_iia": {"n": 200}}}}))
            with self.assertRaisesRegex(ValueError, "matching dataset"):
                replay.plan(args)
            metrics.unlink()
            (run/tail).unlink()
            with self.assertRaises(FileNotFoundError):
                replay.plan(args)

    def test_original_recipients_before_filtering(self):
        import mcqa_if_3objects as iff
        from mcqa_sdas_3objects import stable_seed
        var, mode, chunk = "O1_swap", "sensitive", 3
        pool = [(i, None, dict(Q=i % 3, AP=i % 4, AT=i % 5)) for i in range(25)]
        rows = [dict(base=i, source=i + 1, targets=pool[i][2]) for i in range(8)]
        rng = random.Random(stable_seed(0, var, mode, "recipients"))
        expected = {d: [] for d in iff.DESC[var]}
        for start in range(0, len(rows), chunk):
            for d in iff.DESC[var]:
                for same in (False, True):
                    chosen = [iff.choose_recipient(pool, p, d, same, rng) for p in rows[start:start+chunk]]
                    if not same:
                        expected[d].extend(chosen)
        self.assertEqual(replay.recipient_plan(rows, var, mode, pool, 0, chunk), expected)

    def test_forward_uses_filtered_donors_and_recipient_targets(self):
        import torch
        import mcqa_if_3objects as iff
        ids = list(range(26))
        args = SimpleNamespace(device="cpu", seed=0, batch_size=8, dim=32, method="SDAS")
        # Only examples 0 and 2 pass. Base labels B and C map to recipient K and L.
        rows = [dict(base=i, source=i+4, base_values={"Y":"A"},
                     targets={"AP":ap, "AT":y, "Y":y})
                for i, (ap, y) in enumerate([(1,"B"), (2,"C"), (2,"C"), (1,"B")])]
        rec = dict(objects=["cup","ball","car"], colors=["red","blue","green"], query="cup",
                   options=["red","blue","green","black"], labels=list("JKLM"))
        chosen = {d: [(rec, 10+i, {}) for i in range(4)] for d in ("AP","AT")}
        def logits(s):
            return torch.nn.functional.one_hot(torch.tensor([data.LETTERS.index(c) for c in s]),26)
        def forward(model, xs, handles, capture, patches, *a):
            if capture:
                return None, {"Q": torch.arange(4)}
            if not patches:
                return logits("AAAD"), {}
            self.assertEqual(list(patches.values())[0].tolist(), [0, 2])
            if xs == [0, 2]:
                return logits("BA"), {}
            self.assertEqual(xs, [10, 12])
            return logits("KL" if "AP" in patches else "BC"), {}
        def direct(model, xs, batch, var, h, donor, downstream, *a):
            return logits("BACA"), {k: donor for k in downstream}
        with patch.object(iff, "forward", forward), patch.object(iff, "encode", lambda t,x,m:x), \
             patch.object(replay, "recipient_plan", return_value=chosen), \
             patch.object(replay, "capture_direct", direct):
            result = replay.evaluate_bank(None, SimpleNamespace(pad_token_id=0),
                dict(answer_ids=ids, layout=[18,13,8]), rows, "Q", "controlled", [],
                dict(sampling_batch_size=4), replay.LAYERS,
                lambda path, v, layer: {"layer":layer}, args)
        self.assertEqual(result["audit"][0]["eligible_indices"], [0, 2])
        self.assertEqual(len(result["records"]), 27*4)
        for r in result["records"]:
            self.assertEqual(r["n_eligible"], 2)
            self.assertEqual(r["accuracy_pct"], 50 if r["metric"] == "B-Replay" else 100)


if __name__ == "__main__":
    unittest.main()
