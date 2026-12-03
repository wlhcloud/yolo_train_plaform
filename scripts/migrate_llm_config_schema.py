"""Idempotent PostgreSQL migration for the general/vision LLM config model."""

import argparse
import contextlib
import io
import json
import sys
from datetime import UTC, datetime
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--app-root", type=Path, default=Path("/opt/YOLOv8Web"))
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, str(args.app_root.resolve()))
    with (
        contextlib.redirect_stdout(io.StringIO()),
        contextlib.redirect_stderr(io.StringIO()),
    ):
        from app import create_app

        app = create_app()
    from sqlalchemy import inspect, text

    from models import LLMConfig, db

    with app.app_context():
        columns = inspect(db.engine).get_columns("llm_config", schema="yolov8_platform")
        existing = {column["name"]: column for column in columns}
        statements = []
        for name, sql_type in [
            ("model_type", "VARCHAR(10)"),
            ("model_path", "VARCHAR(200)"),
        ]:
            if name not in existing:
                statements.append(
                    f"ALTER TABLE yolov8_platform.llm_config ADD COLUMN IF NOT EXISTS {name} {sql_type}"
                )
        for name in ["name", "base_url", "api_key"]:
            if name in existing and not existing[name]["nullable"]:
                statements.append(
                    f"ALTER TABLE yolov8_platform.llm_config ALTER COLUMN {name} DROP NOT NULL"
                )
        before = db.session.execute(
            text("SELECT count(*) FROM yolov8_platform.llm_config")
        ).scalar()
        if not args.apply:
            print(
                json.dumps(
                    {"sql": statements, "existing_configs": before}, ensure_ascii=False
                )
            )
            return
        backup = (
            args.app_root
            / "instance"
            / "schema-migrations"
            / ("llm-config-" + datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + ".json")
        )
        backup.parent.mkdir(parents=True, exist_ok=True)
        backup.write_text(
            json.dumps(
                {
                    "columns": [
                        {
                            "name": c["name"],
                            "type": str(c["type"]),
                            "nullable": c["nullable"],
                        }
                        for c in columns
                    ],
                    "statements": statements,
                    "row_count": before,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        try:
            db.session.execute(text("SET LOCAL lock_timeout = '5s'"))
            for statement in statements:
                db.session.execute(text(statement))
            db.session.execute(
                text(
                    "UPDATE yolov8_platform.llm_config SET model_type='general' WHERE model_type IS NULL AND model_path IS NULL AND base_url IS NOT NULL"
                )
            )
            assert (
                db.session.execute(
                    text("SELECT count(*) FROM yolov8_platform.llm_config")
                ).scalar()
                == before
            )
            db.session.commit()
        except Exception:
            db.session.rollback()
            raise
        # Verify the ORM query and both variants without persisting test configs.
        assert LLMConfig.query.count() == before
        db.session.add(
            LLMConfig(
                name="schema-check-general",
                model_type="general",
                base_url="http://127.0.0.1",
                api_key="",
                model="schema-check",
            )
        )
        db.session.add(
            LLMConfig(
                name="schema-check-vision",
                model_type="vision",
                model_path="schema-check.pt",
                model="schema-check",
            )
        )
        try:
            db.session.flush()
            assert LLMConfig.query.count() == before + 2
        finally:
            db.session.rollback()
        assert LLMConfig.query.count() == before
        print(
            json.dumps(
                {
                    "applied_statements": len(statements),
                    "existing_configs_preserved": before,
                    "general_and_vision_rollback_check": True,
                    "schema_backup": str(backup),
                },
                ensure_ascii=False,
            )
        )


if __name__ == "__main__":
    main()
