import argparse
import contextlib
import importlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

from rankground import __version__
from rankground.experiments.sweep import build_commands
from rankground.inference import pipeline, reranker
from rankground.training.options import build_parser, validate_args


@contextlib.contextmanager
def _training_data_module():
    """Import rankground.training.data, stubbing torch when it is not installed."""

    class _DummyDataset:
        pass

    modules_patch = {}
    need_stub = importlib.util.find_spec("torch") is None
    if not need_stub:
        yield importlib.import_module("rankground.training.data")
        return

    torch_mod = types.ModuleType("torch")
    utils_mod = types.ModuleType("torch.utils")
    data_mod = types.ModuleType("torch.utils.data")
    data_mod.Dataset = _DummyDataset
    utils_mod.data = data_mod
    torch_mod.utils = utils_mod
    modules_patch = {
        "torch": torch_mod,
        "torch.utils": utils_mod,
        "torch.utils.data": data_mod,
    }
    try:
        with patch.dict(sys.modules, modules_patch):
            yield importlib.import_module("rankground.training.data")
    finally:
        sys.modules.pop("rankground.training.data", None)


class CLITests(unittest.TestCase):
    def test_old_and_new_flags_are_equivalent(self):
        with patch.object(
            sys, "argv", ["infer", "--reranker_model", "model", "--no_upsample"]
        ):
            old = pipeline.parse_args()
        with patch.object(
            sys, "argv", ["infer", "--reranker-model", "model", "--no-upsample"]
        ):
            new = pipeline.parse_args()
        self.assertEqual(vars(old), vars(new))
        parsed = build_parser().parse_args(
            ["--train-files", "external.jsonl", "--no-flash-attn"]
        )
        self.assertFalse(parsed.flash_attn)
        parsed_pairwise = build_parser().parse_args(
            ["--train-files", "external.jsonl", "--pairwise"]
        )
        self.assertTrue(parsed_pairwise.pairwise)

    def test_top_level_version_help_and_subcommand_help(self):
        ver = subprocess.run(
            [sys.executable, "-m", "rankground", "--version"],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn(__version__, ver.stdout)

        top_help = subprocess.run(
            [sys.executable, "-m", "rankground", "--help"],
            capture_output=True,
            text=True,
            check=True,
        )
        for cmd in ("infer", "rank", "train", "merge", "ablate"):
            self.assertIn(cmd, top_help.stdout)
            with self.subTest(command=cmd):
                sub_help = subprocess.run(
                    [sys.executable, "-m", "rankground", cmd, "--help"],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                self.assertIn("usage:", sub_help.stdout.lower())

    def test_train_rejects_pairwise_and_listwise_together(self):
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as cm:
                build_parser().parse_args(
                    ["--train-files", "external.jsonl", "--pairwise", "--listwise"]
                )
        self.assertNotEqual(cm.exception.code, 0)

    def test_validate_dataset_args_for_pipeline_and_reranker(self):
        for module in (pipeline, reranker):
            with self.subTest(module=module.__name__):
                with tempfile.TemporaryDirectory() as tmp:
                    ann_dir = Path(tmp) / "annotations"
                    img_dir = Path(tmp) / "images"
                    data_dir = Path(tmp) / "parquet"
                    ann_dir.mkdir()
                    img_dir.mkdir()
                    data_dir.mkdir()

                    # Valid directory-based dataset
                    for ds in ("sspro", "uivision", "htmlground"):
                        args = argparse.Namespace(
                            dataset=ds,
                            annotation_dir=str(ann_dir),
                            image_dir=str(img_dir),
                            data_dir="",
                        )
                        module.validate_dataset_args(args)

                    # Valid ssprov2
                    module.validate_dataset_args(
                        argparse.Namespace(
                            dataset="ssprov2",
                            annotation_dir="",
                            image_dir="",
                            data_dir=str(data_dir),
                        )
                    )

                    # Missing / nonexistent paths exit with actionable flag names
                    with self.assertRaises(SystemExit) as cm_ann:
                        module.validate_dataset_args(
                            argparse.Namespace(
                                dataset="sspro",
                                annotation_dir="",
                                image_dir=str(img_dir),
                                data_dir="",
                            )
                        )
                    self.assertIn("--annotation-dir", str(cm_ann.exception))

                    with self.assertRaises(SystemExit) as cm_img:
                        module.validate_dataset_args(
                            argparse.Namespace(
                                dataset="uivision",
                                annotation_dir=str(ann_dir),
                                image_dir=str(Path(tmp) / "missing"),
                                data_dir="",
                            )
                        )
                    self.assertIn("--image-dir", str(cm_img.exception))

                    with self.assertRaises(SystemExit) as cm_data:
                        module.validate_dataset_args(
                            argparse.Namespace(
                                dataset="ssprov2",
                                annotation_dir="",
                                image_dir="",
                                data_dir="",
                            )
                        )
                    self.assertIn("--data-dir", str(cm_data.exception))

    def test_load_pairwise_jsonl_resolves_relative_paths(self):
        with _training_data_module() as data_module:
            with tempfile.TemporaryDirectory() as tmp:
                jsonl_path = Path(tmp) / "train.jsonl"
                abs_neg = str(Path(tmp) / "abs_neg.png")
                records = [
                    {
                        "pos_image_path": "crops/pos.png",
                        "neg_image_path": "crops/neg.png",
                        "neg_image_paths": ["crops/n1.png", abs_neg],
                        "instruction": "Click OK",
                    }
                ]
                jsonl_path.write_text(
                    "\n".join(json.dumps(r) for r in records) + "\n",
                    encoding="utf-8",
                )
                loaded = data_module.load_pairwise_jsonl(str(jsonl_path))
                self.assertEqual(
                    loaded[0]["pos_image_path"], str(Path(tmp) / "crops/pos.png")
                )
                self.assertEqual(
                    loaded[0]["neg_image_path"], str(Path(tmp) / "crops/neg.png")
                )
                self.assertEqual(
                    loaded[0]["neg_image_paths"],
                    [str(Path(tmp) / "crops/n1.png"), abs_neg],
                )
                # weighted_mix supports upsampling with custom loader and empty files
                empty_path = Path(tmp) / "empty.jsonl"
                empty_path.write_text("", encoding="utf-8")
                mixed = data_module.weighted_mix(
                    [str(jsonl_path), str(empty_path)],
                    [2.0, 0.5],
                    seed=42,
                    loader=data_module.load_pairwise_jsonl,
                )
                self.assertEqual(len(mixed), 2)
                with self.assertRaises(ValueError):
                    data_module.weighted_mix(
                        [str(jsonl_path)], [1.0, 2.0], seed=42
                    )

    def test_sweep_variants_parse_and_isolate_outputs(self):
        variants = [
            "baseline",
            "direct",
            "uniform",
            "no-upsample",
            "no-guide",
            "spatial-hint",
        ]
        commands = build_commands(
            variants, "results/suite", ["--vlm-model", "external"]
        )
        outputs = []
        for name, command in zip(variants, commands, strict=True):
            with patch.object(sys, "argv", ["infer", *command[4:]]):
                args = pipeline.parse_args()
            outputs.append(args.reranker_output)
            if name == "direct":
                self.assertEqual(args.stage, "direct")
            if name == "uniform":
                self.assertEqual(args.reranker_strategy, "uniform")
            if name == "no-upsample":
                self.assertEqual(args.upsample_factor, 1)
        self.assertEqual(len(set(outputs)), len(variants))

    def test_sweep_rejects_cache_or_variant_overrides(self):
        for flag in (
            "--reranker-json=x",
            "--output",
            "--prepared_json=x",
            "--stage=direct",
        ):
            with self.subTest(flag=flag), self.assertRaises(ValueError):
                build_commands(["baseline"], "results/suite", [flag])

    def test_sweep_rejects_abbreviated_protected_flags(self):
        for flag in (
            "--reranker-o=x",
            "--reranker_js",
            "--out",
            "--prep",
            "--stag=direct",
            "--spatial",
            "--no-ups",
            "--upsample-f=1",
        ):
            with self.subTest(flag=flag), self.assertRaises(ValueError):
                build_commands(["baseline"], "results/suite", [flag])
        # Unrelated flags (and bare values) are still passed through
        commands = build_commands(
            ["baseline"], "results/suite", ["--vlm-model", "external", "--gpu", "0"]
        )
        self.assertIn("--vlm-model", commands[0])

    def _train_args(self, *extra):
        return build_parser().parse_args(["--train-files", "external.jsonl", *extra])

    def test_train_validate_args(self):
        self.assertEqual(validate_args(self._train_args()), [])
        bad = [
            ("--grad-accum", "0"),
            ("--early-stopping-window", "0"),
            ("--early-stopping-patience", "2", "--val-files", "v.jsonl"),
            ("--early-stopping-patience", "2", "--val-every", "10"),
            ("--sspro-val-jsonl", "does/not/exist.jsonl"),
        ]
        for extra in bad:
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                validate_args(self._train_args(*extra))
        ok = self._train_args(
            "--early-stopping-patience", "2", "--val-every", "10",
            "--val-files", "v.jsonl",
        )
        self.assertEqual(validate_args(ok), [])
        warnings = validate_args(self._train_args("--pointwise-files", "p.jsonl"))
        self.assertTrue(any("--pairwise" in w for w in warnings))
        with tempfile.TemporaryDirectory() as tmp:
            sspro = Path(tmp) / "val_sspro.jsonl"
            sspro.write_text("", encoding="utf-8")
            validate_args(self._train_args("--sspro-val-jsonl", str(sspro)))

    def test_training_datasets_validate_records(self):
        from PIL import Image

        with _training_data_module() as data_module, tempfile.TemporaryDirectory() as tmp:
            # weighted_mix: flag names in errors, weight 0 drops, negatives rejected
            path = Path(tmp) / "pw.jsonl"
            path.write_text(
                "\n".join(
                    json.dumps({"image_path": f"{i}.png", "label": i % 2})
                    for i in range(4)
                )
                + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError) as cm:
                data_module.weighted_mix(
                    [str(path)],
                    [1.0, 1.0],
                    seed=0,
                    files_flag="--pointwise-files",
                    weights_flag="--pointwise-weights",
                )
            self.assertIn("--pointwise-weights", str(cm.exception))
            self.assertIn("--pointwise-files", str(cm.exception))
            with self.assertRaises(ValueError):
                data_module.weighted_mix([str(path)], [-1.0], seed=0)
            self.assertEqual(data_module.weighted_mix([str(path)], [0.0], seed=0), [])
            self.assertEqual(len(data_module.weighted_mix([str(path)], [0.5], seed=0)), 2)

            # Listwise: neg_instructions must match neg_image_paths one-to-one
            group = {
                "pos_image_path": "p.png",
                "neg_image_paths": ["n1.png", "n2.png"],
                "instruction": "Click OK",
            }
            data_module.ListwiseDataset([group])
            data_module.ListwiseDataset([{**group, "neg_instructions": ["a", "b"]}])
            for broken in (
                {**group, "neg_instructions": ["only one"]},
                {**group, "neg_image_paths": []},
            ):
                with self.subTest(broken=broken), self.assertRaises(ValueError) as cm:
                    data_module.ListwiseDataset([group, broken])
                self.assertIn("record 1", str(cm.exception))

            # Pairwise icon mode: shared image_path for both sides
            img = Path(tmp) / "icon.png"
            Image.new("RGB", (10, 12), color=(255, 0, 0)).save(img)
            ds = data_module.PairwiseDataset(
                [
                    {
                        "image_path": str(img),
                        "pos_instruction": "the red icon",
                        "neg_instruction": "the blue icon",
                    }
                ]
            )
            item = ds[0]
            self.assertEqual(item["pos_image"].size, (10, 12))
            self.assertEqual(item["neg_image"].size, (10, 12))
            self.assertEqual(item["neg_instruction"], "the blue icon")
            with self.assertRaises(ValueError):
                data_module.PairwiseDataset([{"instruction": "no images"}])

            # Failed image loads fall back to grey but are reported and counted
            before = data_module.image_load_failure_count()
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                placeholder = data_module.load_image_or_placeholder(
                    str(Path(tmp) / "missing.png")
                )
            self.assertEqual(placeholder.size, (64, 64))
            self.assertEqual(data_module.image_load_failure_count(), before + 1)
            self.assertIn("missing.png", stderr.getvalue())

    def test_annotated_prompts_follow_top_k(self):
        from rankground.experiments import annotated

        two = annotated._annot_system_prompt("boxes_clean", 2, 100, 100)
        self.assertIn("2 candidate regions", two)
        self.assertIn("Region 2 (blue box)", two)
        self.assertNotIn("Region 3", two)
        five = annotated._annot_system_prompt("boxes", 5, 640, 480)
        self.assertIn("Region 5 (purple box)", five)
        self.assertIn("height 480 and width 640", five)
        for mode in ("boxes", "boxes_clean", "mask"):
            plain = annotated._annot_system_prompt(mode, 0, 640, 480)
            self.assertNotIn("highlight", plain)
            self.assertNotIn("masked", plain)
        user = annotated._annot_build_user_text(
            "boxes_clean", [[0, 0, 1, 1]] * 4, "Click OK"
        )
        self.assertIn("(red, blue, green, orange)", user)
        self.assertEqual(annotated.MAX_ANNOT_TOP_K, 6)

    def test_dry_run_has_no_filesystem_side_effects(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "unused"
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "rankground",
                    "ablate",
                    "--dry-run",
                    "--output-dir",
                    str(output),
                    "--",
                    "--vlm-model",
                    "external",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertFalse(output.exists())
            self.assertEqual(len(result.stdout.splitlines()), 4)

            # Underscore flags work for ablate too
            result_underscore = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "rankground",
                    "ablate",
                    "--dry_run",
                    "--output_dir",
                    str(output),
                    "--",
                    "--vlm_model",
                    "external",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(len(result_underscore.stdout.splitlines()), 4)

    def test_spawned_crop_worker_can_import_package(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "synthetic.png"
            Image.new("RGB", (100, 80)).save(path)
            with contextlib.redirect_stdout(io.StringIO()):
                crops = reranker.build_prepared_grid(
                    [{"id": "example", "img_path": str(path), "instruction": "test"}],
                    tmp,
                    2,
                    2,
                    "overlap",
                    num_workers=1,
                )
            self.assertEqual(len(crops[0]["sub_images"]), 9)


if __name__ == "__main__":
    unittest.main()
