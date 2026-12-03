"""Keep pre-edit outputs outside the live task directory before configuration changes."""

import json
import shutil
import uuid
from pathlib import Path


def archive_task(instance_path, task):
    root = Path(instance_path) / "road_surveys"
    source = root / str(task.id)
    target = root / "history" / str(task.id) / uuid.uuid4().hex
    target.mkdir(parents=True)
    if source.is_dir():
        shutil.copytree(source, target / "outputs")
    (target / "task.json").write_text(
        json.dumps(
            {
                "config": task.config,
                "manifest": task.manifest,
                "result": task.result,
                "progress": task.progress,
                "status": task.status,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return str(target)
