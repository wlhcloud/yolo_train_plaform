"""Publish complete model uploads atomically, leaving no empty/truncated files."""

import hashlib
import os
import uuid
import zipfile
from pathlib import Path


def save_model_upload(upload, destination):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(
        "." + destination.name + "." + uuid.uuid4().hex + ".upload"
    )
    try:
        if upload.stream.seekable():
            upload.stream.seek(0)
        upload.save(str(temporary))
        size = temporary.stat().st_size
        if size == 0:
            raise ValueError("模型文件为空，请重新选择并上传完整的模型文件")
        with temporary.open("rb") as handle:
            header = handle.read(2)
        if destination.suffix.lower() in {".pt", ".pth"} and header == b"PK":
            try:
                with zipfile.ZipFile(temporary) as archive:
                    if archive.testzip() is not None:
                        raise ValueError("模型文件校验失败，请重新上传完整文件")
            except zipfile.BadZipFile as error:
                raise ValueError("模型文件不完整，请重新上传完整文件") from error
        digest = hashlib.sha256(temporary.read_bytes()).hexdigest()
        os.replace(temporary, destination)
        return {"size_bytes": size, "sha256": digest}
    finally:
        temporary.unlink(missing_ok=True)
