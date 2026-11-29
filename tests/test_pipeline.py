"""CPU regression checks. Never load a model or contact a server."""

import argparse
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rankground.inference import pipeline
from rankground.inference import reranker


class PipelineTests(unittest.TestCase):
    def test_subprocess_arguments_parse_for_every_dataset(self):
        for dataset in ("sspro", "ssprov2", "uivision", "htmlground"):
            with self.subTest(dataset=dataset), tempfile.TemporaryDirectory() as tmp:
                with patch.object(sys, "argv", ["pipeline", "--dataset", dataset]):
                    args = pipeline.parse_args()
                args.reranker_output = str(Path(tmp) / "coverage.json")
                args.annotation_dir = "/external/annotations"
                args.image_dir = "/external/images"
                args.data_dir = "/external/parquet"
                args.img_cache_dir = "/external/cache"
                score, prepared = pipeline.resolve_reranker_paths(args)
                with patch.object(pipeline, "run_command") as command:
                    pipeline.maybe_run_reranker_stage(args, score, prepared)
                argv = command.call_args.args[0]
                with patch.object(sys, "argv", ["rank"] + argv[4:]):
                    child = reranker.parse_args()
                self.assertEqual(child.dataset, dataset)
                self.assertEqual(child.method, args.reranker_strategy)
                self.assertEqual(child.template, args.reranker_template)
                self.assertEqual(child.output, args.reranker_output)
                self.assertEqual(child.prepared_json, prepared)
                self.assertEqual(child.reranker_json, score)
                self.assertEqual(child.reranker_model, args.reranker_model)
                self.assertEqual(
                    child.data_dir if dataset == "ssprov2" else child.image_dir,
                    args.data_dir if dataset == "ssprov2" else args.image_dir,
                )

    def test_crop_geometry_and_mapping(self):
        with tempfile.TemporaryDirectory() as tmp:
            image = Image.new("RGB", (200, 100))
            overlap = reranker.split_grid(image, tmp, "o", 2, 2, "overlap")
            uniform = reranker.split_grid(image, tmp, "u", 2, 2, "uniform")
            self.assertEqual(len(overlap), 9)
            self.assertEqual(len(uniform), 4)
            self.assertEqual(overlap[4]["bbox"], [50, 25, 150, 75])
            bbox, path = pipeline.select_top1_crop(
                {"scores": [0, 0, 0, 0, 1, 0, 0, 0, 0]}, {"sub_images": overlap}
            )
            self.assertTrue(Path(path).is_file())
            self.assertEqual(pipeline.map_crop_to_original(0.5, 0.5, bbox), (100, 50))

    def test_explicit_outputs_without_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            prepared = str(Path(tmp) / "prepared.json")
            scores = str(Path(tmp) / "scores.json")
            Path(prepared).write_text("[]", encoding="utf-8")
            Path(scores).write_text("{}", encoding="utf-8")
            with patch.object(
                sys,
                "argv",
                ["reranker", "--prepared-json", prepared, "--reranker-json", scores],
            ):
                args = reranker.parse_args()
            with (
                patch.object(reranker, "run_score_subprocess"),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                reranker.run_basic(args, [], {}, scores, prepared)
            self.assertEqual(json.loads(Path(scores).read_text(encoding="utf-8")), {})

    def test_all_template_aliases_exist(self):
        for alias in reranker.TEMPLATES:
            self.assertTrue(Path(reranker.resolve_template(alias)).is_file())

    def test_htmlground_summary_and_none_throughput(self):
        sample = {
            "id": 42,
            "img_filename": "page.png",
            "_image_dir": "/external/images",
            "platform": "web",
            "application": "demo",
            "group": "web",
            "ui_type": "text",
            "instruction": "Click submit",
            "bbox": [10, 10, 50, 50],
            "gt_type": "positive",
        }
        record = pipeline.build_result_record(
            "htmlground", sample, [0, 0, 100, 100], (25.0, 25.0), "(250, 250)", "correct"
        )
        self.assertEqual(record["platform"], "web")
        report = pipeline.evaluate_results("htmlground", [record])
        report["runtime"] = {
            "reranker": None,
            "vlm": {
                "wall_time_sec": 0.0,
                "samples_per_sec": None,
                "inference_time_sec": 0.0,
                "inference_samples_per_sec": None,
            },
            "invocation": {"wall_time_sec": 0.0, "samples_per_sec": None},
        }
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            pipeline.print_summary("htmlground", report)
        self.assertIn("Total=1  Correct=1", buf.getvalue())

    def test_coordinate_parsers_and_annotated_pixel_mode(self):
        from rankground.experiments.annotated import _annot_extract_coordinates

        self.assertEqual(pipeline.extract_qwen_coordinates("(5, 8)"), (0.005, 0.008))
        self.assertEqual(pipeline.extract_qwen_coordinates("(0.5, 0.25)"), (0.5, 0.25))
        self.assertIsNone(pipeline.extract_qwen_coordinates("(-5, 10)"))
        self.assertEqual(pipeline.parse_ui_venus_point("[100, 200]"), (0.1, 0.2))
        self.assertEqual(
            pipeline.parse_ui_venus_point("[100, 200, 300, 400]"), (0.2, 0.3)
        )
        self.assertEqual(
            pipeline.parse_ui_venus_point("[100, 200], [300, 400]"), (0.2, 0.3)
        )
        self.assertEqual(pipeline.parse_ui_venus_point("[-1, -1]"), (-1.0, -1.0))

        # Annotated pixel_coords=True supports pixel coords > 1000
        self.assertEqual(
            _annot_extract_coordinates("(1500, 800)", img_w=2000, img_h=1000, pixel_coords=True),
            (0.75, 0.8),
        )
        self.assertEqual(
            _annot_extract_coordinates("(5, 8)", pixel_coords=False),
            (0.005, 0.008),
        )

    def test_paths_with_dot_json_in_parent_dir(self):
        r_path, p_path = pipeline.sspro_reranker_paths(
            "/tmp/exp.json.d/coverage.json", "overlap", "2x2"
        )
        self.assertEqual(r_path, "/tmp/exp.json.d/coverage_overlap_2x2_reranker.json")
        self.assertEqual(p_path, "/tmp/exp.json.d/coverage_overlap_2x2_prepared.json")
        r2, p2 = reranker.resolve_output_paths(
            "/tmp/exp.json.d/coverage.json", "sspro", "overlap", "2x2", "", ""
        )
        self.assertEqual(r2, r_path)
        self.assertEqual(p2, p_path)

    def test_sliding_creates_missing_output_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            img_path = Path(tmp) / "sample.png"
            Image.new("RGB", (100, 80)).save(img_path)
            out_path = Path(tmp) / "nested" / "dir" / "coverage.json"
            with patch.object(
                sys,
                "argv",
                [
                    "reranker",
                    "--method",
                    "sliding",
                    "--preset",
                    "360sq",
                    "--output",
                    str(out_path),
                    "--num-workers",
                    "1",
                ],
            ):
                args = reranker.parse_args()

            def _fake_score(prepared_json, scores_json, *_rest):
                Path(scores_json).write_text(
                    json.dumps({"1": {"scores": [0.9]}}), encoding="utf-8"
                )

            sample = {
                "id": 1,
                "img_path": str(img_path),
                "instruction": "click",
                "bbox": [10, 10, 20, 20],
            }
            with (
                patch.object(reranker, "run_score_subprocess", side_effect=_fake_score),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                reranker.run_sliding(args, [sample], {"1": sample})
            self.assertTrue(
                (out_path.parent / "coverage_sspro_sliding_360sq_ei.json").is_file()
            )

    def test_split_grid_never_drops_last_row_or_column(self):
        cases = [
            ((501, 501), 5, "overlap", 81),
            ((500, 500), 7, "overlap", 169),
            ((500, 500), 7, "uniform", 49),
            ((613, 437), 6, "overlap", 121),
            ((200, 100), 2, "overlap", 9),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            for (w, h), n, strategy, expected in cases:
                with self.subTest(size=(w, h), n=n, strategy=strategy):
                    prefix = f"g{w}_{h}_{n}_{strategy}"
                    subs = reranker.split_grid(
                        Image.new("RGB", (w, h)), tmp, prefix, n, n, strategy
                    )
                    self.assertEqual(len(subs), expected)
                    self.assertEqual([s["idx"] for s in subs], list(range(expected)))
                    self.assertEqual(subs[-1]["bbox"][2:], [w, h])
                    last = 2 * n - 2 if strategy == "overlap" else n - 1
                    self.assertTrue(
                        subs[-1]["path"].endswith(f"{prefix}_r{last}c{last}.jpg")
                    )
                    for s in subs:
                        x1, y1, x2, y2 = s["bbox"]
                        self.assertTrue(0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h)

    def test_sliding_rejects_non_positive_step(self):
        from rankground.inference.crops import parse_size, split_sliding

        with tempfile.TemporaryDirectory() as tmp:
            img_path = Path(tmp) / "s.png"
            Image.new("RGB", (50, 50)).save(img_path)
            with self.assertRaises(ValueError):
                split_sliding(str(img_path), tmp, "s", 20, 20, 0, 10)
            with self.assertRaises(ValueError):
                parse_size("0x0", "--step-size")
            self.assertEqual(parse_size("540x360"), (540, 360))
            argv = [
                "rank",
                "--method",
                "sliding",
                "--preset",
                "360sq",
                "--step-size",
                "0x0",
                "--output",
                str(Path(tmp) / "out.json"),
            ]
            with patch.object(sys, "argv", argv), self.assertRaises(SystemExit):
                reranker.main()

    def test_mai_and_qwen_parser_edge_cases(self):
        mai = pipeline.parse_mai_coordinates
        self.assertEqual(
            mai(
                "<grounding_think>maybe [10, 20]</grounding_think>\n<answer>\n"
                '{"coordinate": [512.5, 300]}\n</answer>'
            ),
            (512.5, 300.0),
        )
        self.assertEqual(
            mai('<grounding_think>[10, 20]</grounding_think>{"coordinate": [7, 8]}'),
            (7.0, 8.0),
        )
        self.assertEqual(mai("[-3, 40]"), (-3.0, 40.0))
        self.assertIsNone(mai("no point here"))

        guided = argparse.Namespace(vlm_protocol="mai", use_guide_text=True)
        coords, infeasible, _ = pipeline.parse_protocol_output(guided, "250, 500]}}")
        self.assertEqual(coords, (0.25, 0.5))
        self.assertFalse(infeasible)
        plain = argparse.Namespace(vlm_protocol="mai", use_guide_text=False)
        coords, _, _ = pipeline.parse_protocol_output(plain, "[-3, 40]")
        self.assertEqual(coords, (0.0, 0.04))
        coords, _, _ = pipeline.parse_protocol_output(plain, "nothing")
        self.assertIsNone(coords)

        qwen = pipeline.extract_qwen_coordinates
        self.assertEqual(qwen("(1, 1)"), (0.001, 0.001))
        self.assertEqual(qwen("(0, 0)"), (0.0, 0.0))
        self.assertEqual(qwen("(0.5, 1)"), (0.5, 1.0))
        x, y = qwen("(500.5, 200)")
        self.assertAlmostEqual(x, 0.5005)
        self.assertAlmostEqual(y, 0.2)
        self.assertIsNone(qwen("(1001, 5)"))

    def test_resolve_output_paths_honours_each_explicit_path(self):
        r, p = reranker.resolve_output_paths(
            "/o/run.json", "ssprov2", "uniform", "3x3", "/x/scores.json", ""
        )
        self.assertEqual(r, "/x/scores.json")
        self.assertEqual(p, "/o/run_uniform_3x3_prepared.json")
        r, p = reranker.resolve_output_paths(
            "/o/run.json", "uivision", "overlap", "2x2", "", "/x/prep.json"
        )
        self.assertEqual(r, "/o/run_overlap_2x2_reranker.json")
        self.assertEqual(p, "/x/prep.json")
        argv = [
            "pipeline",
            "--dataset",
            "ssprov2",
            "--reranker_grid",
            "3x3",
            "--reranker_output",
            "/o/run.json",
            "--prepared_json",
            "/x/prep.json",
        ]
        with patch.object(sys, "argv", argv):
            args = pipeline.parse_args()
        self.assertEqual(
            pipeline.resolve_reranker_paths(args),
            ("/o/run_overlap_3x3_reranker.json", "/x/prep.json"),
        )

    def test_force_reranker_forces_prepared_rebuild(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(sys, "argv", ["pipeline", "--force_reranker"]):
                args = pipeline.parse_args()
            args.reranker_output = str(Path(tmp) / "coverage.json")
            args.annotation_dir = args.image_dir = "/external"
            score, prepared = pipeline.resolve_reranker_paths(args)
            with patch.object(pipeline, "run_command") as command:
                pipeline.maybe_run_reranker_stage(args, score, prepared)
            argv = command.call_args.args[0]
            with patch.object(sys, "argv", ["rank"] + argv[4:]):
                self.assertTrue(reranker.parse_args().force_prepare)

    def test_run_basic_rebuilds_prepared_with_missing_crops(self):
        with tempfile.TemporaryDirectory() as tmp:
            prepared = Path(tmp) / "prepared.json"
            scores = Path(tmp) / "scores.json"
            stale = [
                {
                    "sample_id": "1",
                    "img_path": "x.png",
                    "instruction": "",
                    "sub_images": [
                        {"path": str(Path(tmp) / "gone.jpg"), "bbox": [0, 0, 1, 1]}
                    ],
                }
            ]
            prepared.write_text(json.dumps(stale), encoding="utf-8")
            scores.write_text("{}", encoding="utf-8")
            argv = [
                "rank",
                "--prepared-json",
                str(prepared),
                "--reranker-json",
                str(scores),
            ]
            with patch.object(sys, "argv", argv):
                args = reranker.parse_args()
            with (
                patch.object(reranker, "build_prepared_grid", return_value=[]) as build,
                patch.object(reranker, "run_score_subprocess"),
                patch.object(reranker.tempfile, "mkdtemp", return_value=tmp),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                reranker.run_basic(args, [], {}, str(scores), str(prepared))
            build.assert_called_once()
            self.assertEqual(json.loads(prepared.read_text(encoding="utf-8")), [])

    def test_score_crop_count_mismatch_is_skipped(self):
        subs = [{"bbox": [0, 0, 10, 10], "path": "p"}]
        with self.assertRaises(ValueError):
            pipeline.select_top1_crop({"scores": [1, 0]}, {"sub_images": subs})
        with self.assertRaises(ValueError):
            pipeline.select_top1_crop({"top1_idx": 3}, {"sub_images": subs})
        prepared = [{"sample_id": "1", "sub_images": subs}]
        samples_map = {"1": {"bbox": [1, 1, 2, 2]}}
        with contextlib.redirect_stdout(io.StringIO()):
            rich = reranker.build_rich_output(
                prepared, {"1": {"scores": [0.1, 0.2]}}, samples_map, {}
            )
            metrics = reranker.compute_coverage_metrics(
                prepared, {"1": {"scores": [0.1, 0.2]}}, samples_map
            )
        self.assertEqual(rich["details"], [])
        self.assertEqual(metrics["n_samples"], 0)
        problems = reranker.check_l1_consistency(
            prepared, {"1": {"scores": [0.1, 0.2]}, "2": {"scores": []}}
        )
        self.assertEqual(len(problems), 2)

    def test_vlm_devices_and_output_names(self):
        with (
            patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "3"}),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(pipeline.configure_vlm_devices("0,1"), 1)
        with patch.dict(os.environ, {}):
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            self.assertEqual(pipeline.configure_vlm_devices("0,1"), 2)
            self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "0,1")

        with patch.object(sys, "argv", ["pipeline", "--vlm_protocol", "mai"]):
            args = pipeline.parse_args()
        self.assertTrue(
            pipeline.default_vlm_output_path(args).endswith(
                "sspro_mai_ui_rankground_top1_2x.json"
            )
        )
        args.reranker_grid = "3x3"
        args.spatial_hint = True
        self.assertTrue(
            pipeline.default_vlm_output_path(args).endswith(
                "sspro_mai_ui_rankground_top1_overlap_3x3_2x_spatial.json"
            )
        )

    def test_direct_and_two_stage_load_same_sspro_samples(self):
        data = [
            {"id": 1, "gt_type": "positive", "bbox": [0, 0, 1, 1], "img_filename": "a"},
            {"id": 2, "gt_type": "negative", "bbox": None, "img_filename": "b"},
            {"id": 3, "bbox": [0, 0, 2, 2], "img_filename": "c"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "task.json").write_text(json.dumps(data), encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                direct = pipeline.load_sspro_samples(tmp)
                staged = reranker.load_sspro_samples(tmp, tmp)
        self.assertEqual([s["id"] for s in direct], [1, 3])
        self.assertEqual([s["id"] for s in staged], [1, 3])

    def test_protocol_registry_and_generic_adapter(self):
        from rankground.inference import protocols

        self.assertIn("qwen", protocols.list_protocols())
        self.assertIn("mai", protocols.list_protocols())
        self.assertIn("ui_venus", protocols.list_protocols())
        self.assertIn("generic", protocols.list_protocols())

        qwen = protocols.get_protocol("qwen")
        generic = protocols.get_protocol("generic")
        self.assertIn("mm_processor_kwargs", qwen.engine_kwargs(1000))
        self.assertEqual(generic.engine_kwargs(1000), {})

        class _FakeProcessor:
            def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
                self.last_messages = messages
                return "PROMPT"

        with tempfile.TemporaryDirectory() as tmp:
            img_path = os.path.join(tmp, "sample.jpg")
            Image.new("RGB", (64, 48), (10, 20, 30)).save(img_path)
            proc = _FakeProcessor()
            args = argparse.Namespace(
                vlm_protocol="generic",
                use_guide_text=True,
                spatial_hint=True,
            )
            # Generic protocol must load a PIL image without touching qwen_vl_utils.
            req = pipeline.prepare_vlm_input(
                args=args,
                processor=proc,
                sample={"instruction": "click ok", "img_size": [200, 100]},
                crop_path=img_path,
                crop_width=64,
                crop_height=48,
                crop_bbox=[0, 0, 100, 50],
            )
            self.assertEqual(req["prompt"], "PROMPT")
            self.assertIsInstance(req["multi_modal_data"]["image"], Image.Image)
            self.assertEqual(req["multi_modal_data"]["image"].size, (64, 48))

        coords, infeasible, _ = pipeline.parse_protocol_output(
            argparse.Namespace(vlm_protocol="generic", use_guide_text=False),
            "Answer: (250, 750)",
        )
        self.assertEqual(coords, (0.25, 0.75))
        self.assertFalse(infeasible)

    def test_custom_protocol_registration_and_dynamic_loading(self):
        from rankground.inference import protocols

        class _DummyProtocol(protocols.GroundingProtocol):
            name = "dummy_test_proto"
            tag = "dummy"
            default_model = "org/dummy-vlm"
            max_tokens = 32

            def build_messages(self, instruction, image_path, image_width, image_height, spatial_hint=""):
                return [{"role": "user", "content": instruction}]

            def parse_output(self, raw_text, use_guide_text=True):
                return (0.5, 0.5), False, raw_text

        try:
            protocols.register_protocol(_DummyProtocol())
            self.assertEqual(pipeline.protocol_max_tokens("dummy_test_proto"), 32)
            ns = argparse.Namespace(
                vlm_protocol="dummy_test_proto",
                vlm_model="",
                stage="all",
                dataset="sspro",
                reranker_strategy="overlap",
                reranker_grid="2x2",
                upsample_factor=2,
                spatial_hint=False,
                use_guide_text=True,
            )
            pipeline.resolve_vlm_defaults(ns)
            self.assertEqual(ns.vlm_model, "org/dummy-vlm")
            self.assertTrue(
                pipeline.default_vlm_output_path(ns).endswith("sspro_dummy_rankground_top1_2x.json")
            )
        finally:
            protocols.PROTOCOLS.pop("dummy_test_proto", None)

        # Dynamic module:Class loading and CLI error on unknown protocol.
        dyn = protocols.get_protocol("rankground.inference.protocols:GenericProtocol")
        self.assertEqual(dyn.name, "generic")

        generic_args = argparse.Namespace(vlm_protocol="generic", vlm_model="", stage="vlm")
        with self.assertRaises(ValueError):
            pipeline.resolve_vlm_defaults(generic_args)

        with patch.object(sys, "argv", ["pipeline", "--vlm-protocol", "no_such_proto"]):
            with self.assertRaises(SystemExit) as ctx:
                pipeline.parse_args()
            self.assertNotEqual(ctx.exception.code, 0)


if __name__ == "__main__":
    unittest.main()
