"""Shared model selection for road workers, spawned cameras and review clips."""

from pathlib import Path


def checked_file(folder, filename):
    name = str(filename or "")
    if (
        not name
        or name in (".", "..")
        or any(c in name for c in "/\\:")
        or Path(name).suffix.lower() != ".pt"
    ):
        raise ValueError("请选择有效的 .pt 模型文件")
    folder = Path(folder).resolve()
    path = (folder / name).resolve()
    if not path.is_relative_to(folder) or not path.is_file():
        raise ValueError("所选模型文件不存在，请重新上传或选择")
    if path.stat().st_size == 0:
        raise ValueError("模型文件为空，请重新上传完整的模型文件")
    return path


def resolve_model_path(project_id, config, root, vision_lookup=None):
    root = Path(root).resolve()
    kind = config.get("model_type", "system")
    if kind == "system":
        name = config.get("system_model", "best.pt")
        first = root / "static/datasets" / str(project_id) / "train_results/weights"
        try:
            return checked_file(first, name)
        except ValueError:
            return checked_file(
                root / "static/models" / str(project_id) / "train/weights", name
            )
    if kind == "uploaded":
        return checked_file(
            root / "projects" / str(project_id) / "uploaded_models",
            config.get("uploaded_model"),
        )
    if kind == "existing":
        return checked_file(
            root / "static/models" / str(project_id), config.get("existing_model")
        )
    if kind == "vision":
        identifier = config.get("vision_config_id")
        if isinstance(identifier, bool) or not isinstance(identifier, int):
            raise ValueError("请选择已配置的视觉模型")
        if vision_lookup is None:
            from models import LLMConfig, db

            vision_lookup = lambda key: db.session.get(LLMConfig, key)
        record = vision_lookup(identifier)
        if record is None or record.model_type != "vision" or not record.model_path:
            raise ValueError("视觉模型配置已不存在，请重新选择")
        path = Path(record.model_path)
        path = (path if path.is_absolute() else root / path).resolve()
        if (
            not path.is_relative_to(root)
            or not path.is_file()
            or path.suffix.lower() != ".pt"
        ):
            raise ValueError("视觉模型文件不存在，请到大模型配置重新上传")
        if path.stat().st_size == 0:
            raise ValueError("视觉模型文件为空，请重新上传完整文件")
        return path
    raise ValueError("不支持的模型来源")


def model_choices(project_id, root):
    from models import LLMConfig

    root = Path(root).resolve()
    choices = []
    for name in ["best.pt", "last.pt"]:
        try:
            resolve_model_path(project_id, {"system_model": name}, root)
            available = True
        except ValueError:
            available = False
        choices.append(
            {
                "value": "system:" + name,
                "label": name + ("" if available else "（未训练）"),
                "group": "系统模型",
                "disabled": not available,
            }
        )
    for kind, folder, group in [
        (
            "uploaded",
            root / "projects" / str(project_id) / "uploaded_models",
            "项目上传模型",
        ),
        ("existing", root / "static/models" / str(project_id), "项目已有模型"),
    ]:
        if folder.is_dir():
            for path in sorted(folder.iterdir()):
                if not path.is_file() or path.suffix.lower() != ".pt":
                    continue
                try:
                    checked_file(folder, path.name)
                except ValueError:
                    continue
                choices.append(
                    {
                        "value": kind + ":" + path.name,
                        "label": path.name,
                        "group": group,
                        "disabled": False,
                    }
                )
    for record in (
        LLMConfig.query.filter_by(model_type="vision").order_by(LLMConfig.id).all()
    ):
        try:
            resolve_model_path(
                project_id,
                {"model_type": "vision", "vision_config_id": record.id},
                root,
                lambda key, record=record: record,
            )
        except ValueError:
            continue
        choices.append(
            {
                "value": "vision:" + str(record.id),
                "label": record.name or record.model,
                "group": "已配置视觉模型",
                "disabled": False,
            }
        )
    return choices


def validate_selection(project_id, config, root):
    # Legacy drafts can be scanned/edited before their system weights exist.
    if config.get("model_type", "system") == "system":
        if config.get("system_model", "best.pt") not in {"best.pt", "last.pt"}:
            raise ValueError("请选择有效的系统模型")
        return config
    resolve_model_path(project_id, config, root)
    if config.get("model_type", "system") != "system":
        key = {
            "uploaded": "uploaded_model",
            "existing": "existing_model",
            "vision": "vision_config_id",
        }[config["model_type"]]
        value = config["model_type"] + ":" + str(config[key])
        choice = next(
            (c for c in model_choices(project_id, root) if c["value"] == value), None
        )
        if choice:
            config["model_name"] = choice["label"]
    return config


def load_survey_model(project_id, config):
    from flask import current_app

    from inference_manager import InferenceManager

    path = resolve_model_path(project_id, config, current_app.root_path)
    return InferenceManager(project_id).load_model(
        model_path=str(path), prefer_engine=False
    )
