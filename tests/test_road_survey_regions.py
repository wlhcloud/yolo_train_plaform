import copy
import io
import json
import tempfile
import unittest
import zipfile
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from flask import Flask
from openpyxl import load_workbook
from test_road_survey import REGION, configuration
from test_road_survey_checkpoint import FrameCapture, FrameModel

from services import road_survey_service as service
from services.road_survey_regions import regions_for_file, role_coverage, segment_ranges


class RegionSegmentsTest(unittest.TestCase):
    def test_untouched_empty_role_is_ignored_but_partial_polygon_is_rejected(self):
        files, source = self.fixture()
        source["region_segments"][1]["regions"]["主路"] = {
            "polygon": [],
            "line": [],
            "arrow": [],
            "mode": "region",
        }
        config = configuration("test")
        config["directions"][0]["streams"][0].update(source)
        clean = service.validate_config(config, True)
        self.assertNotIn(
            "主路",
            clean["directions"][0]["streams"][0]["region_segments"][1]["regions"],
        )
        self.assertIn(
            "主路",
            config["directions"][0]["streams"][0]["region_segments"][1]["regions"],
        )
        config["directions"][0]["streams"][0]["region_segments"][1]["regions"]["主路"][
            "polygon"
        ] = [[0, 0]]
        with self.assertRaisesRegex(ValueError, "取景二.*主路.*三个顶点"):
            service.validate_config(config, True)

    def fixture(self):
        files = [
            {
                "path": str(i),
                "fps": 1,
                "width": 100,
                "height": 100,
                "duration": 6,
                "start": i * 6,
                "end": i * 6 + 6,
            }
            for i in range(2)
        ]
        source = {
            "region_segments": [
                {
                    "id": "a",
                    "name": "取景一",
                    "start_file": "0",
                    "end_file": "0",
                    "regions": {"主路": copy.deepcopy(REGION)},
                },
                {
                    "id": "b",
                    "name": "取景二",
                    "start_file": "1",
                    "end_file": "1",
                    "regions": {"辅路": copy.deepcopy(REGION)},
                },
            ]
        }
        # Synthetic cars must be inside both regions.
        for seg in source["region_segments"]:
            for region in seg["regions"].values():
                region.update(polygon=[[0, 0], [1, 0], [1, 1], [0, 1]], mode="region")
        return files, source

    def test_ranges_validate_missing_overlapping_and_unknown_files(self):
        files, source = self.fixture()
        self.assertEqual(set(regions_for_file(source, files, 1)), {"辅路"})
        for mutate, message in [
            (lambda s: s["region_segments"].pop(), "没有覆盖"),
            (lambda s: s["region_segments"][0].update(end_file="1"), "重叠"),
            (
                lambda s: s["region_segments"][1].update(start_file="removed"),
                "不在时间清单",
            ),
        ]:
            changed = copy.deepcopy(source)
            mutate(changed)
            with self.assertRaisesRegex(ValueError, message):
                segment_ranges(changed, files, True)
        self.assertEqual(
            role_coverage(source, files, [(2, 10)]),
            [
                {"road_type": "主路", "start": 2, "end": 6},
                {"road_type": "辅路", "start": 6, "end": 10},
            ],
        )

    def test_segment_polygons_are_validated_even_when_legacy_regions_exist(self):
        _, source = self.fixture()
        config = configuration("test")
        config["directions"][0]["streams"][0].update(source)
        service.validate_config(config, True)
        source = config["directions"][0]["streams"][0]
        source["region_segments"][1]["regions"]["辅路"]["polygon"] = [[0, 0]]
        with self.assertRaisesRegex(ValueError, "三个顶点"):
            service.validate_config(config, True)

    def test_review_export_inside_later_segment_keeps_unconfigured_role_blank(self):
        from services.road_survey_review_excel import build_review_zip

        files, source = self.fixture()
        files[0].update(start=0, end=300)
        files[1].update(start=300, end=600)
        stream = {"key": "0:0", "direction": "北向南", "files": files}
        config = configuration("test")
        audit = {
            "start": 300,
            "end": 600,
            "events": [],
            "coverage": [[300, 600]],
            "stream": stream,
            "config": config,
        }
        with zipfile.ZipFile(
            build_review_zip(
                audit, {"source": source, "stream": stream, "config": config}
            )
        ) as archive:
            main = next(n for n in archive.namelist() if "_主路_" in n)
            auxiliary = next(n for n in archive.namelist() if "_辅路_" in n)
            self.assertIsNone(
                load_workbook(io.BytesIO(archive.read(main)), data_only=True)["5分钟"][
                    "I3"
                ].value
            )
            self.assertEqual(
                load_workbook(io.BytesIO(archive.read(auxiliary)), data_only=True)[
                    "5分钟"
                ]["I3"].value,
                0,
            )

    def test_inference_resume_preview_and_coverage_use_file_specific_regions(self):
        files, source = self.fixture()
        stream = {"key": "0:0", "direction": "北向南", "files": files}
        config = {"class_mapping": {"car": "小客车"}}
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(service.cv2, "VideoCapture", FrameCapture),
            patch.object(service, "inference_settings", return_value=(640, 2)),
            patch(
                "services.road_survey_scheduler.predict_with_backoff",
                side_effect=lambda model, frames, *_: model.predict(frames),
            ),
        ):
            root = Path(directory)
            model = FrameModel()
            preview_roles = []

            def cancel():
                if len(model.inferred) >= 8:
                    raise service.Cancelled("stop")

            def preview(*args):
                preview_roles.append(set(args[2]))

            with self.assertRaises(service.Cancelled):
                service.run_stream(
                    model,
                    config,
                    stream,
                    source,
                    root / "audit.jsonl",
                    check_cancel=cancel,
                    preview=preview,
                    checkpoint_path=root / "state",
                )
            result = service.run_stream(
                FrameModel(),
                config,
                stream,
                source,
                root / "audit.jsonl",
                preview=preview,
                checkpoint_path=root / "state",
                resume=True,
            )
            baseline = service.run_stream(
                FrameModel(), config, stream, source, root / "baseline.jsonl"
            )
            self.assertEqual(result["buckets"], baseline["buckets"])
            self.assertEqual(result["coverage"], baseline["coverage"])
            self.assertEqual(
                [c["road_type"] for c in result["coverage"]], ["主路", "辅路"]
            )
            self.assertIn({"主路"}, preview_roles)
            self.assertIn({"辅路"}, preview_roles)
            events = [
                json.loads(line)
                for line in (root / "audit.jsonl").read_text().splitlines()
            ]
            self.assertEqual({e["region_segment"] for e in events}, {"a", "b"})

    def test_edit_archives_completed_results_and_blocks_stale_resume(self):
        import road_survey_routes as routes

        files, source = self.fixture()
        config = configuration("test")
        changed = copy.deepcopy(config)
        changed["directions"][0]["streams"][0].update(source)
        with tempfile.TemporaryDirectory() as directory:
            app = Flask(__name__, instance_path=directory)
            output = Path(directory) / "road_surveys" / "14"
            output.mkdir(parents=True)
            (output / "original.jsonl").write_text("original-counts")
            task = SimpleNamespace(
                id=14,
                name="test",
                status="finished",
                config=config,
                manifest={
                    "streams": [
                        {"direction_index": 0, "stream_index": 0, "files": files}
                    ]
                },
                result={"completed": {"0:0": {"count": 10}}},
                progress={"phase": "finished"},
                error=None,
                owner_host="test",
                updated_at=datetime.now(),
            )
            fake_db = SimpleNamespace(session=MagicMock())
            with (
                patch.object(routes, "task_for", return_value=task),
                patch.object(routes, "db", fake_db),
            ):
                with app.test_request_context(method="PUT", json=changed):
                    routes.detail(5, 14)
                self.assertTrue(task.result["stale"])
                backup = Path(task.result["archive_path"])
                self.assertEqual(
                    (backup / "outputs" / "original.jsonl").read_text(),
                    "original-counts",
                )
                self.assertEqual(
                    json.loads((backup / "task.json").read_text())["status"], "finished"
                )
                with app.test_request_context(
                    method="POST", json={"timeline_confirmed": True, "resume": True}
                ):
                    response, status = routes.start(5, 14)
                    self.assertEqual(status, 409)
                    self.assertIn("旧结果", response.get_json()["message"])
