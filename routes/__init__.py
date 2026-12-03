from concurrent.futures import as_completed
import os
import io
import sys
import json
import tempfile
from typing import List
import uuid
import yaml
import shutil
import zipfile
import threading
import cv2
import math
import traceback
import posixpath
from PIL import Image as PILImage
from datetime import datetime
from managers.rtsp_threadpool_manager import rtsp_manager
from flask import (
    Blueprint,
    abort,
    render_template,
    request,
    redirect,
    url_for,
    flash,
    jsonify,
    current_app,
    send_file,
    Response,
)
from models import (
    AnnotationTask,
    AnnotationTaskItem,
    ReasoningMaterial,
    db,
    Project,
    Image,
    Label,
    Annotation,
    ExportRecord,
    LLMConfig,
    ModelVersion,
)
from werkzeug.utils import secure_filename
from sqlalchemy import and_, not_, text, update
from sqlalchemy.exc import SQLAlchemyError
from app import project_task_locks, executor
from services.inference_service import inference_service
from services.video_service import video_service
from services.camera_service import camera_service
from services.reasoning_material_service import (
    ReasoningMaterialService,
    reasoning_material_service,
)
from utils import base64_to_custom_image_file, extract_first_frame, save_yolobase_model
from project_dir_manager import ProjectDirManager
from loguru import logger as log

from inference_manager import InferenceManager

import importlib.util

# Import and initialize all services
training_service_spec = importlib.util.spec_from_file_location(
    "training_service",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "services", "training_service.py"),
)
training_service = importlib.util.module_from_spec(training_service_spec)
training_service_spec.loader.exec_module(training_service)

dataset_service_spec = importlib.util.spec_from_file_location(
    "dataset_service",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "services", "dataset_service.py"),
)
dataset_service = importlib.util.module_from_spec(dataset_service_spec)
dataset_service_spec.loader.exec_module(dataset_service)

annotation_service_spec = importlib.util.spec_from_file_location(
    "annotation_service",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "services", "annotation_service.py"),
)
annotation_service = importlib.util.module_from_spec(annotation_service_spec)
annotation_service_spec.loader.exec_module(annotation_service)

export_service_spec = importlib.util.spec_from_file_location(
    "export_service",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "services", "export_service.py"),
)
export_service = importlib.util.module_from_spec(export_service_spec)
export_service_spec.loader.exec_module(export_service)

video_service_spec = importlib.util.spec_from_file_location(
    "video_service",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "services", "video_service.py"),
)
video_service = importlib.util.module_from_spec(video_service_spec)
video_service_spec.loader.exec_module(video_service)

image_service_spec = importlib.util.spec_from_file_location(
    "image_service",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "services", "image_service.py"),
)
image_service = importlib.util.module_from_spec(image_service_spec)
image_service_spec.loader.exec_module(image_service)

# Initialize service instances
training_service_instance = training_service.TrainingService()
dataset_service_instance = dataset_service.DatasetService()
annotation_service_instance = annotation_service.AnnotationService()
export_service_instance = export_service.ExportService()
image_service_instance = image_service.ImageService()

# Global dict for RTSP streams
rtsp_streams = {}


def register_all_blueprints(bp):
    """Register all routes with the Flask app."""
    from routes import project, image, annotation, dataset, train, capture, inference, llm, task, material

    project.register_routes(bp)
    image.register_routes(bp)
    annotation.register_routes(bp)
    dataset.register_routes(bp)
    train.register_routes(bp)
    capture.register_routes(bp)
    inference.register_routes(bp)
    llm.register_routes(bp)
    task.register_routes(bp)
    material.register_routes(bp)
