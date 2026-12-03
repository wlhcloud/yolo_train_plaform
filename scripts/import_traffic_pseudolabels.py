"""Import a validated traffic pseudo-label dataset into an empty existing project.

Uses the application's PostgreSQL models, normalized YOLO centre coordinates,
independent editable file copies, and one database transaction. No inference.
"""

import argparse
import collections
import contextlib
import csv
import hashlib
import io
import json
import math
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--app-root", type=Path, default=Path("/opt/YOLOv8Web"))
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--project-id", type=int, required=True)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    root = args.app_root.resolve()
    source = args.dataset.resolve()
    rows = [
        json.loads(line)
        for line in (source / "manifest.jsonl").read_text().splitlines()
    ]
    names = json.loads((source / "classes.json").read_text())
    summary = json.loads((source / "summary.json").read_text())
    assert len(rows) == summary["ok"] == 3000 and not summary["errors"]
    assert len(names) == len(set(names)) == 13
    parsed = {}
    expected_counts = collections.Counter()
    for row in rows:
        relative = Path(row["image"])
        assert not relative.is_absolute() and ".." not in relative.parts
        assert relative.parts[:2] == ("images", row["split"])
        image = source / relative
        assert image.resolve().is_relative_to(source)
        assert hashlib.sha256(image.read_bytes()).hexdigest() == row["image_sha256"]
        label = source / "labels" / row["split"] / (relative.stem + ".txt")
        boxes = []
        for line in label.read_text().splitlines():
            fields = line.split()
            assert len(fields) == 5
            class_id = int(fields[0])
            x, y, width, height = map(float, fields[1:])
            assert 0 <= class_id < len(names)
            assert all(math.isfinite(v) for v in (x, y, width, height))
            assert 0 <= x <= 1 and 0 <= y <= 1 and 0 < width <= 1 and 0 < height <= 1
            assert x - width / 2 >= -1e-6 and x + width / 2 <= 1 + 1e-6
            assert y - height / 2 >= -1e-6 and y + height / 2 <= 1 + 1e-6
            boxes.append((class_id, x, y, width, height))
            expected_counts[names[class_id]] += 1
        assert relative.name not in parsed, "Ambiguous duplicate image filename"
        parsed[relative.name] = boxes
    assert sum(expected_counts.values()) == summary["boxes"]
    assert all(expected_counts[name] == summary["class_counts"][name] for name in names)
    sys.path.insert(0, str(root))
    with (
        contextlib.redirect_stdout(io.StringIO()),
        contextlib.redirect_stderr(io.StringIO()),
    ):
        from app import create_app

        app = create_app()
    from sqlalchemy import func, insert, select, text

    from models import Annotation, Image, Label, Project, db

    target = (
        root / "static" / "uploads" / str(args.project_id) / "locateanything-official13"
    )
    assert target.resolve().is_relative_to(root / "static" / "uploads")
    with app.app_context():
        project = db.session.execute(
            select(Project).where(Project.id == args.project_id).with_for_update()
        ).scalar_one()
        assert Image.query.filter_by(project_id=project.id).count() == 0, (
            "Project contains images; refusing to overwrite"
        )
        assert Label.query.filter_by(project_id=project.id).count() == 0, (
            "Project contains labels; refusing to remap"
        )
        assert not target.exists(), "Import directory exists; refusing to overwrite"
        if not args.apply:
            print(
                json.dumps(
                    {
                        "project": project.id,
                        "name": project.name,
                        "images": len(rows),
                        "boxes": sum(expected_counts.values()),
                        "classes": names,
                        "apply": False,
                    },
                    ensure_ascii=False,
                )
            )
            return
        # Older manually imported records may leave PostgreSQL sequences behind.
        # Serialize writers while moving each sequence forward, never backward.
        for table in ("image", "label", "annotation"):
            qualified = "yolov8_platform." + table
            db.session.execute(
                text("LOCK TABLE " + qualified + " IN SHARE ROW EXCLUSIVE MODE")
            )
            sequence = db.session.execute(
                text("SELECT pg_get_serial_sequence(:table, 'id')"),
                {"table": qualified},
            ).scalar()
            if sequence:
                maximum = db.session.execute(
                    text("SELECT coalesce(max(id), 0) FROM " + qualified)
                ).scalar()
                last = db.session.execute(
                    text("SELECT last_value FROM " + sequence)
                ).scalar()
                if maximum > last:
                    db.session.execute(
                        text(
                            "SELECT setval(CAST(:sequence AS regclass), :value, true)"
                        ),
                        {"sequence": sequence, "value": maximum},
                    )
        staged = target.with_name(target.name + ".staging")
        assert not staged.exists()
        staged.mkdir(parents=True)
        installed = False
        try:
            palette = [
                "#2563eb",
                "#dc2626",
                "#16a34a",
                "#9333ea",
                "#ea580c",
                "#0891b2",
                "#be185d",
                "#4f46e5",
                "#059669",
                "#ca8a04",
                "#7c3aed",
                "#0d9488",
                "#e11d48",
            ]
            labels = [
                Label(project_id=project.id, name=name, color=palette[i], target=name)
                for i, name in enumerate(names)
            ]
            db.session.add_all(labels)
            db.session.flush()
            images = []
            for row in rows:
                relative = Path(row["image"])
                dest = staged / row["split"] / relative.name
                dest.parent.mkdir(exist_ok=True)
                shutil.copy2(source / relative, dest)
                shutil.copy2(
                    source / "labels" / row["split"] / (relative.stem + ".txt"),
                    dest.with_suffix(".txt"),
                )
                path = (
                    (target / row["split"] / relative.name)
                    .relative_to(root / "static")
                    .as_posix()
                )
                assert len(path) <= 200
                images.append(
                    Image(
                        project_id=project.id,
                        filename=relative.name,
                        original_filename=relative.name,
                        path=path,
                        width=row["width"],
                        height=row["height"],
                        dataset_type=row["split"],
                    )
                )
            db.session.add_all(images)
            db.session.flush()
            mappings = []
            image_by_name = {image.filename: image for image in images}
            for image in images:
                for class_id, x, y, width, height in parsed[image.filename]:
                    mappings.append(
                        {
                            "image_id": image.id,
                            "label_id": labels[class_id].id,
                            "x": x,
                            "y": y,
                            "width": width,
                            "height": height,
                        }
                    )
            for start in range(0, len(mappings), 5000):
                db.session.execute(insert(Annotation), mappings[start : start + 5000])
            actual = dict(
                db.session.execute(
                    select(Label.name, func.count(Annotation.id))
                    .join(Annotation, Annotation.label_id == Label.id)
                    .join(Image, Image.id == Annotation.image_id)
                    .where(Image.project_id == project.id)
                    .group_by(Label.name)
                ).all()
            )
            assert all(actual.get(name, 0) == expected_counts[name] for name in names)
            review_rows = []
            with (source / "review_queue.csv").open(
                encoding="utf-8-sig", newline=""
            ) as handle:
                for row in csv.DictReader(handle):
                    image = image_by_name[Path(row["image"]).name]
                    review_rows.append(
                        {
                            **row,
                            "image_id": image.id,
                            "review_url": f"http://192.168.1.89:5555/project/{project.id}/annotate/{image.id}",
                        }
                    )
            with (staged / "review_queue.csv").open(
                "w", encoding="utf-8-sig", newline=""
            ) as handle:
                writer = csv.DictWriter(handle, fieldnames=list(review_rows[0]))
                writer.writeheader()
                writer.writerows(review_rows)
            report = {
                "project_id": project.id,
                "project_name": project.name,
                "source": str(source),
                "images": len(images),
                "annotations": len(mappings),
                "splits": dict(
                    collections.Counter(image.dataset_type for image in images)
                ),
                "classes": [
                    {
                        "yolo_id": i,
                        "label_id": label.id,
                        "name": label.name,
                        "boxes": expected_counts[label.name],
                    }
                    for i, label in enumerate(labels)
                ],
                "first_image_id": images[0].id,
                "review_queue_images": len(review_rows),
                "human_verified": False,
                "imported_at": datetime.now(UTC).isoformat(),
            }
            (staged / "import-report.json").write_text(
                json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            staged.rename(target)
            installed = True
            db.session.commit()
            print(json.dumps(report, ensure_ascii=False), flush=True)
        except Exception:
            db.session.rollback()
            cleanup = target if installed else staged
            assert cleanup.resolve().is_relative_to(root / "static" / "uploads")
            if cleanup.exists():
                shutil.rmtree(cleanup)
            raise


if __name__ == "__main__":
    main()
