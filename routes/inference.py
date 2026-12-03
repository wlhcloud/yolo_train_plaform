import threading
import time
import os
import cv2
from flask import Response
from routes import (
    os,render_template, request, jsonify, current_app, db,
    Project, Label, ReasoningMaterial, ModelVersion,
    InferenceManager, inference_service, project_task_locks, executor,
    rtsp_manager, reasoning_material_service, log,
    base64_to_custom_image_file,
)
from services.model_api_log_callback import new_trace_id, post_model_api_log


_YOLO_MODEL_CACHE = {}
_YOLO_MODEL_CACHE_LOCK = threading.Lock()
_YOLO_PREDICT_LOCK = threading.Lock()


def generate_error_frame(message):
    import numpy as np
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.7
    color = (0, 0, 255)
    thickness = 2
    text_size = cv2.getTextSize(message, font, font_scale, thickness)[0]
    text_x = (frame.shape[1] - text_size[0]) // 2
    text_y = (frame.shape[0] + text_size[1]) // 2
    cv2.putText(frame, message, (text_x, text_y), font, font_scale, color, thickness)
    return frame


def register_routes(bp):
    app_name = os.getenv("APP_NAME", "")  # 如果没读到，默认为 ""
    # 如果app_name不为空就加上/{app_name}
    if app_name:
        app_name = f"/{app_name}"

    def _active_model_version(project_id):
        return (
            ModelVersion.query.filter_by(project_id=project_id, is_active=True)
            .order_by(ModelVersion.released_at.desc(), ModelVersion.id.desc())
            .first()
        )

    def _resolve_model_path(model_path):
        if os.path.isabs(model_path):
            return model_path
        return os.path.join(current_app.root_path, "static", model_path)

    def _verify_yolo_api_key():
        expected_key = os.environ.get("JD_TRAIN_YOLO_API_KEY")
        if not expected_key:
            log.error("JD_TRAIN_YOLO_API_KEY 未配置，拒绝YOLO base64接口请求")
            return jsonify({"success": False, "message": "YOLO接口鉴权未配置"}), 503

        actual_key = request.headers.get("X-API-Key") or request.headers.get("Authorization", "")
        if actual_key.startswith("Bearer "):
            actual_key = actual_key[7:]
        if actual_key != expected_key:
            return jsonify({"success": False, "message": "未授权的YOLO推理请求"}), 401
        return None

    def _get_cached_yolo_model(inference_manager, version, model_path):
        cache_key = (version.id, model_path)
        with _YOLO_MODEL_CACHE_LOCK:
            cached_model = _YOLO_MODEL_CACHE.get(cache_key)
            if cached_model is not None:
                return cached_model

            model = inference_manager.load_model(model_path=model_path)
            _YOLO_MODEL_CACHE[cache_key] = model
            if len(_YOLO_MODEL_CACHE) > 2:
                oldest_key = next(iter(_YOLO_MODEL_CACHE))
                if oldest_key != cache_key:
                    _YOLO_MODEL_CACHE.pop(oldest_key, None)
            return model

    def _as_bool(value, default=True):
        if value is None:
            return default
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            return value.strip().lower() in ("1", "true", "yes", "y", "on")
        return bool(value)

    def _as_float(value, default=None):
        if value is None:
            return default
        try:
            return float(value)
        except (TypeError, ValueError):
            return default

    def _model_class_name(model, cls_id):
        names = getattr(model, "names", {}) or {}
        cls_id = int(cls_id)
        if isinstance(names, dict):
            return names.get(cls_id, str(cls_id))
        if 0 <= cls_id < len(names):
            return names[cls_id]
        return str(cls_id)

    def _crop_detection_base64(image_file, bbox):
        import base64
        import io
        from PIL import Image

        image = Image.open(io.BytesIO(image_file.image_bytes)).convert("RGB")
        img_w, img_h = image.size
        x1, y1, x2, y2 = bbox
        x1 = max(0, min(int(round(x1)), img_w))
        y1 = max(0, min(int(round(y1)), img_h))
        x2 = max(0, min(int(round(x2)), img_w))
        y2 = max(0, min(int(round(y2)), img_h))
        if x2 <= x1 or y2 <= y1:
            return None

        crop = image.crop((x1, y1, x2, y2))
        buffer = io.BytesIO()
        crop.save(buffer, format="PNG")
        return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("utf-8")

    def _format_detection_items(
        model,
        inference_manager,
        raw_detections,
        image_file,
        include_crops,
        crop_confidence_threshold,
    ):
        img_w, img_h = image_file.image_size
        items = []
        for index, det in enumerate(raw_detections or [], start=1):
            if not isinstance(det, list) or len(det) < 6:
                continue

            x1, y1, x2, y2, conf, cls_id = det[:6]
            class_name = _model_class_name(model, cls_id)
            label = inference_manager.labels_target_map.get(class_name, class_name)
            width = max(0.0, float(x2) - float(x1))
            height = max(0.0, float(y2) - float(y1))
            item = {
                "index": index,
                "label": label,
                "class_name": class_name,
                "class_id": int(cls_id),
                "confidence": round(float(conf), 6),
                "bbox": [
                    round(float(x1), 2),
                    round(float(y1), 2),
                    round(float(x2), 2),
                    round(float(y2), 2),
                ],
                "x": round((float(x1) + float(x2)) / 2 / img_w, 6),
                "y": round((float(y1) + float(y2)) / 2 / img_h, 6),
                "width": round(width / img_w, 6),
                "height": round(height / img_h, 6),
            }

            should_include_crop = (
                include_crops
                and (
                    crop_confidence_threshold is None
                    or float(conf) < crop_confidence_threshold
                )
            )
            if should_include_crop:
                item["crop_image"] = _crop_detection_base64(
                    image_file, [float(x1), float(y1), float(x2), float(y2)]
                )

            items.append(item)
        return items

    def _is_yolo_mock_enabled():
        return _as_bool(os.environ.get("JD_TRAIN_YOLO_MOCK"), default=False)

    def _mock_yolo_response(
        project_id,
        image_file,
        filename,
        include_crops,
        crop_confidence_threshold,
        start_time,
    ):
        img_w, img_h = image_file.image_size
        raw_items = [
            ("简", "mock_jiandu_1", 0, 0.96, 0.22, 0.28, 0.18, 0.30),
            ("牍", "mock_jiandu_2", 1, 0.92, 0.48, 0.30, 0.18, 0.28),
            ("文字残片", "mock_fragment", 2, 0.86, 0.70, 0.36, 0.20, 0.32),
        ]
        detections = []
        for index, (label, class_name, class_id, confidence, cx, cy, bw, bh) in enumerate(raw_items, start=1):
            x1 = max(0, (cx - bw / 2) * img_w)
            y1 = max(0, (cy - bh / 2) * img_h)
            x2 = min(img_w, (cx + bw / 2) * img_w)
            y2 = min(img_h, (cy + bh / 2) * img_h)
            item = {
                "index": index,
                "label": label,
                "class_name": class_name,
                "class_id": class_id,
                "confidence": confidence,
                "bbox": [
                    round(x1, 2),
                    round(y1, 2),
                    round(x2, 2),
                    round(y2, 2),
                ],
                "x": round(cx, 6),
                "y": round(cy, 6),
                "width": round(bw, 6),
                "height": round(bh, 6),
            }
            if (
                include_crops
                and crop_confidence_threshold is not None
                and confidence < crop_confidence_threshold
            ):
                item["crop_image"] = _crop_detection_base64(
                    image_file, [x1, y1, x2, y2]
                )
            detections.append(item)

        duration_ms = round((time.time() - start_time) * 1000, 2)
        log.warning(
            "jd_ai YOLO mock推理已启用: "
            f"project_id={project_id}, filename={filename}, "
            f"detections={len(detections)}, duration_ms={duration_ms}"
        )
        return jsonify({
            "success": True,
            "mock": True,
            "project_id": project_id,
            "model": {
                "version_id": None,
                "version": "mock",
                "model_path": None,
                "released_at": None,
            },
            "image": {
                "width": img_w,
                "height": img_h,
                "result_url": None,
            },
            "detections": detections,
            "class_counts": {
                "简": 1,
                "牍": 1,
                "文字残片": 1,
            },
            "total_count": len(detections),
            "region_stats": {},
        })

    @bp.route("/api/project/<int:project_id>/yolo/detect", methods=["POST"])
    def api_yolo_detect(project_id):
        """面向 jd_ai 的轻量图片推理接口：使用项目当前发布模型，输入 base64，输出结构化检测结果。"""
        start_time = time.time()
        try:
            auth_error = _verify_yolo_api_key()
            if auth_error:
                return auth_error

            project = Project.query.filter_by(id=project_id).first()
            if not project:
                log.error(f"jd_ai YOLO图片推理失败: project_id={project_id} 不存在")
                return jsonify({
                    "success": False,
                    "code": "PROJECT_NOT_FOUND",
                    "message": (
                        f"jd_train 当前数据库中不存在项目 {project_id}，"
                        "请检查 jd_ai 的 jiandu-yolo.server.project-id "
                        "是否与 jd_train 当前环境一致"
                    ),
                    "project_id": project_id,
                }), 404

            data = request.get_json(silent=True) or {}
            image_data = data.get("image_data") or data.get("imageData")
            if not image_data:
                return jsonify({
                    "success": False,
                    "code": "IMAGE_DATA_REQUIRED",
                    "message": "缺少 image_data",
                }), 400

            filename = data.get("filename") or "jd_ai_input.jpg"
            include_crops = _as_bool(data.get("include_crops"), default=True)
            crop_confidence_threshold = _as_float(
                data.get("crop_confidence_threshold")
                or data.get("cropConfidenceThreshold"),
                default=None,
            )
            image_file = base64_to_custom_image_file(image_data, filename)

            version = _active_model_version(project_id)
            if not version:
                if _is_yolo_mock_enabled():
                    return _mock_yolo_response(
                        project_id,
                        image_file,
                        filename,
                        include_crops,
                        crop_confidence_threshold,
                        start_time,
                    )
                return jsonify({
                    "success": False,
                    "code": "ACTIVE_MODEL_NOT_FOUND",
                    "message": f"项目 {project_id} 没有已发布模型，请先发布一个模型版本",
                    "project_id": project_id,
                }), 400

            labels = Label.query.filter_by(project_id=project_id).all()
            inference_manager = InferenceManager(project_id, labels=labels)
            model_path = _resolve_model_path(version.model_path)
            model = _get_cached_yolo_model(inference_manager, version, model_path)
            with _YOLO_PREDICT_LOCK:
                result = inference_manager.inference_image(model, image_file)
            detections = _format_detection_items(
                model,
                inference_manager,
                result.get("detections", []),
                image_file,
                include_crops,
                crop_confidence_threshold,
            )
            low_confidence_count = len(
                [
                    item
                    for item in detections
                    if crop_confidence_threshold is not None
                    and item.get("confidence", 1) < crop_confidence_threshold
                ]
            )
            crop_count = len([item for item in detections if item.get("crop_image")])
            duration_ms = round((time.time() - start_time) * 1000, 2)
            log.info(
                "jd_ai YOLO图片推理完成: "
                f"project_id={project_id}, version_id={version.id}, "
                f"detections={len(detections)}, low_confidence={low_confidence_count}, "
                f"crops={crop_count}, duration_ms={duration_ms}"
            )

            return jsonify({
                "success": True,
                "project_id": project_id,
                "model": {
                    "version_id": version.id,
                    "version": version.version,
                    "model_path": version.model_path,
                    "released_at": version.released_at.isoformat() if version.released_at else None,
                },
                "image": {
                    "width": image_file.image_size[0],
                    "height": image_file.image_size[1],
                    "result_url": result.get("image_url"),
                },
                "detections": detections,
                "class_counts": result.get("class_counts", {}),
                "total_count": result.get("total_count", len(detections)),
                "region_stats": result.get("region_stats", {}),
            })
        except Exception as e:
            log.exception(f"jd_ai YOLO图片推理失败：{str(e)}")
            return jsonify({"success": False, "message": str(e)}), 500

    @bp.route("/project/<int:project_id>/inference")
    def model_inference(project_id):
        project = Project.query.get_or_404(project_id)
        inference_manager = InferenceManager(project_id)
        existing_models = inference_manager.get_existing_models()
        uploaded_models = inference_manager.get_uploaded_models()
        project_labels = Label.query.filter_by(project_id=project_id).all()
        inference_labels = [label for label in project_labels if label.target]
        model_versions = ModelVersion.query.filter_by(project_id=project_id).order_by(ModelVersion.id.desc()).all()

        page = request.args.get("page", 1, type=int)
        per_page = request.args.get("per_page", 10, type=int)
        pagination = (
            ReasoningMaterial.query.filter_by(project_id=project_id, material_type=1)
            .order_by(ReasoningMaterial.created_at.desc())
            .paginate(page=page, per_page=per_page, error_out=False)
        )
        materials = pagination.items
        for m in materials:
            if m.result and isinstance(m.result, dict) and m.result.get("success"):
                m.total_count = m.result.get("result", {}).get("total_count", 0)
            else:
                m.total_count = 0
            if m.status == 0:
                m.status_text = "未开始，已配置" if m.config else "未开始"
                m.status_class = "bg-secondary"
            elif m.status == 1:
                m.status_text = "推理中"
                m.status_class = "bg-warning"
            elif m.status == 2:
                m.status_text = "已推理"
                m.status_class = "bg-success"
            else:
                m.status_text = "未知"
                m.status_class = "bg-secondary"

        return render_template(
            "inference.html",
            project=project,
            app_name=app_name,
            existing_models=existing_models,
            uploaded_models=uploaded_models,
            project_labels=project_labels,
            inference_labels=inference_labels,
            model_versions=model_versions,
            materials=materials,
            pagination=pagination,
            current_nav_key="inference",
            current_page="模型推理",
        )

    @bp.route("/project/<int:project_id>/inference/run", methods=["POST"])
    def run_inference(project_id):
        request_start = time.perf_counter()
        trace_id = new_trace_id(project_id)
        project = Project.query.get_or_404(project_id)
        project_lock = threading.Lock()
        with project_lock:
            if project_id in project_task_locks and project_task_locks[project_id]["is_running"]:
                duration_ms = round((time.perf_counter() - request_start) * 1000, 2)
                log.info(
                    f"inference/run 提交被拒绝：project_id={project_id}, "
                    f"reason=running, duration_ms={duration_ms}"
                )
                post_model_api_log(
                    response_status="REJECTED",
                    request_info={"project_id": project_id, "form": request.form.to_dict()},
                    response_info={"message": f"项目 {project_id} 已有运行中的推理任务"},
                    error_msg="running",
                    duration_ms=duration_ms,
                    trace_id=trace_id,
                    external_project_id=project_id,
                )
                return jsonify({
                    "success": False,
                    "message": f"项目 {project_id} 已有运行中的推理任务",
                    "duration_ms": duration_ms,
                }), 409
            project_task_locks[project_id] = {
                "is_running": True,
                "total_materials": 0,
                "completed_materials": 0,
                "stop_event": threading.Event(),
            }

        try:
            model_type = request.form.get("model_type")
            system_model = request.form.get("system_model")
            uploaded_model = request.form.get("uploaded_model")
            existing_model = request.form.get("existing_model")
            material_id = request.form.get("material_id")
            model_file = request.files.get("model_file")

            labels = Label.query.filter_by(project_id=project_id).all()
            uploaded_model_path = None

            if material_id is not None:
                materials = [ReasoningMaterial.query.get_or_404(material_id)]
            else:
                materials = ReasoningMaterial.query.filter_by(project_id=project_id, status=0).all()

            if not materials:
                with project_lock:
                    project_task_locks[project_id]["is_running"] = False
                    del project_task_locks[project_id]
                duration_ms = round((time.perf_counter() - request_start) * 1000, 2)
                log.info(
                    f"inference/run 提交失败：project_id={project_id}, "
                    f"reason=no_materials, duration_ms={duration_ms}"
                )
                post_model_api_log(
                    response_status="FAIL",
                    request_info={"project_id": project_id, "form": request.form.to_dict()},
                    response_info={"message": "没有需要推理的素材！"},
                    error_msg="no_materials",
                    duration_ms=duration_ms,
                    trace_id=trace_id,
                    external_project_id=project_id,
                )
                return jsonify({
                    "success": False,
                    "message": "没有需要推理的素材！",
                    "duration_ms": duration_ms,
                }), 400

            if model_type == "upload":
                if not model_file or not model_file.filename:
                    with project_lock:
                        project_task_locks[project_id]["is_running"] = False
                        del project_task_locks[project_id]
                    return jsonify({"success": False, "message": "请上传模型文件"}), 400

                inference_manager = InferenceManager(project_id)
                uploaded_model_path = os.path.abspath(
                    inference_manager.save_uploaded_model(model_file)
                )

            # 系统模型：system_model 现在存的是 ModelVersion.model_path
            modeel_obj = {
                "model_type": model_type,
                "uploaded_model": uploaded_model,
                "existing_model": existing_model,
                "system_model": system_model,
                "model_file": None,
                "model_path": (
                    uploaded_model_path
                    if model_type == "upload"
                    else (system_model if model_type == "system" else None)
                ),
                "labels": labels,
                "trace_id": trace_id,
            }
            executor.submit(
                inference_service.background_inference_controller,
                project_id,
                materials,
                modeel_obj,
            )

            duration_ms = round((time.perf_counter() - request_start) * 1000, 2)
            log.info(
                f"inference/run 任务已提交：project_id={project_id}, "
                f"total_materials={len(materials)}, duration_ms={duration_ms}"
            )
            post_model_api_log(
                response_status="SUBMITTED",
                request_info={
                    "project_id": project_id,
                    "form": request.form.to_dict(),
                    "material_ids": [item.id for item in materials],
                },
                response_info={
                    "message": "推理任务已提交至后台运行",
                    "total_materials": len(materials),
                },
                duration_ms=duration_ms,
                trace_id=trace_id,
                external_project_id=project_id,
            )
            return jsonify({
                "success": True,
                "project_id": project_id,
                "message": "推理任务已提交至后台运行",
                "total_materials": len(materials),
                "duration_ms": duration_ms,
            }), 202

        except Exception as e:
            error_msg = f"任务提交失败：{str(e)}"
            duration_ms = round((time.perf_counter() - request_start) * 1000, 2)
            current_app.logger.error(f"{error_msg}，duration_ms={duration_ms}")
            with project_lock:
                if project_id in project_task_locks:
                    project_task_locks[project_id]["is_running"] = False
                    del project_task_locks[project_id]
            post_model_api_log(
                response_status="FAIL",
                request_info={"project_id": project_id, "form": request.form.to_dict()},
                response_info={"message": error_msg},
                error_msg=str(e),
                duration_ms=duration_ms,
                trace_id=trace_id,
                external_project_id=project_id,
            )
            return jsonify({
                "success": False,
                "message": error_msg,
                "duration_ms": duration_ms,
            }), 500

    @bp.route("/project/<int:project_id>/inference/runInferenceComplex", methods=["POST"])
    def run_inference_complex(project_id):
        project = Project.query.get_or_404(project_id)
        try:
            model_type = request.form.get("model_type")
            inference_type = request.form.get("inference_type")
            system_model = request.form.get("system_model")
            uploaded_model = request.form.get("uploaded_model")
            existing_model = request.form.get("existing_model")
            model_file = request.files.get("model_file")
            image_file = request.files.get("image_file")
            video_file = request.files.get("video_file")
            rtsp_url = request.form.get("rtsp_url")

            inference_manager = InferenceManager(project_id)

            if model_type == "uploaded":
                model = inference_manager.load_model("uploaded", model_file=uploaded_model)
            else:
                model = inference_manager.load_model(model_type, system_model, model_file, existing_model)

            if inference_type == "image":
                if not image_file or image_file.filename == "":
                    return jsonify({"success": False, "error": "未选择图片文件"})
                result = inference_manager.inference_image(model, image_file)
                result["detections"] = None
                return jsonify({"success": True, "result": result})
            elif inference_type == "video":
                if not video_file or video_file.filename == "":
                    return jsonify({"success": False, "error": "未选择视频文件"})
                result = inference_manager.inference_video(model, video_file)
                return jsonify({"success": True, "result": result})
            elif inference_type == "rtsp":
                if not rtsp_url:
                    return jsonify({"success": False, "error": "RTSP地址不能为空"})
                result = inference_manager.inference_rtsp(model, rtsp_url)
                return jsonify({"success": True, "result": result})
            else:
                return jsonify({"success": False, "error": f"不支持的推理类型: {inference_type}"})
        except Exception as e:
            return jsonify({"success": False, "error": str(e)})

    @bp.route("/project/<int:project_id>/stop_inference", methods=["POST"])
    def stop_inference(project_id):
        log.info(f"开始执行停止推理任务")
        try:
            data = request.get_json() or {}
            material_id = data.get("materialId")
            if not material_id:
                task = project_task_locks.get(project_id)
                if not task:
                    return
                task["stop_event"].set()
                task["is_running"] = False
            else:
                reasoning_material_service.update_material(material_id=material_id, status=2)
                stop_result = rtsp_manager.stop_rtsp_task(task_id=material_id)
                if not stop_result:
                    return jsonify({"success": False, "message": "停止推理失败!"}), 404

            return jsonify({"success": True, "message": "停止推理成功"}), 200
        except Exception as e:
            db.session.rollback()
            log.error(f"停止推理失败：{str(e)}")
            return jsonify({"success": False, "message": f"停止推理失败：{str(e)}"}), 500

    @bp.route("/project/<int:project_id>/inference/status", methods=["GET"])
    def get_inference_status(project_id):
        if project_id in project_task_locks:
            task_info = project_task_locks[project_id]
            total = task_info["total_materials"]
            completed = task_info["completed_materials"]
            return jsonify({
                "success": True,
                "status": "running",
                "progress": {
                    "total": total,
                    "completed": completed,
                    "processing": total - completed,
                    "percent": round(completed / total * 100, 2) if total > 0 else 0,
                },
            }), 200

        materials = ReasoningMaterial.query.filter_by(project_id=project_id).all()
        if materials:
            success = len([m for m in materials if m.status == 2])
            failed = len([m for m in materials if m.status == 3])
            total = len(materials)
            return jsonify({
                "success": True,
                "status": "finished",
                "summary": {"total": total, "success": success, "failed": failed},
            }), 200

        return jsonify({"success": True, "message": "任务不存在"}), 200

    @bp.route("/project/<int:project_id>/rtsp_stream")
    def rtsp_stream_page(project_id):
        project = Project.query.get_or_404(project_id)
        inference_manager = InferenceManager(project_id)
        model_status = inference_manager.check_system_models()
        existing_models = inference_manager.get_existing_models()
        return render_template(
            "rtsp_stream.html",
            project=project,
            app_name=app_name,
            best_model_exists=model_status["best_model_exists"],
            last_model_exists=model_status["last_model_exists"],
            existing_models=existing_models,
        )

    @bp.route("/project/<int:project_id>/rtsp_stream/video_feed")
    def rtsp_video_feed(project_id):
        rtsp_url = request.args.get("rtsp_url")
        model_type = request.args.get("model_type", "system")
        system_model = request.args.get("system_model")
        existing_model = request.args.get("existing_model")
        uploaded_model = request.args.get("uploaded_model")

        from routes import rtsp_streams
        stream_id = f"{project_id}_{rtsp_url}_{model_type}_{system_model or existing_model or uploaded_model}"

        if stream_id in rtsp_streams:
            print(f"停止之前的流: {stream_id}")
            rtsp_streams[stream_id]["stop_flag"] = True

        rtsp_streams[stream_id] = {"stop_flag": False}

        try:
            print("正在加载模型...")
            inference_manager = InferenceManager(project_id)
            if model_type == "uploaded":
                model = inference_manager.load_model("uploaded", model_file=uploaded_model)
            else:
                model = inference_manager.load_model(model_type, system_model, uploaded_model, existing_model)
            print("模型加载成功")
        except Exception as e:
            print(f"模型加载失败: {e}")
            def error_generator():
                error_frame = generate_error_frame(f"模型加载失败: {str(e)}")
                ret, buffer = cv2.imencode(".jpg", error_frame)
                if ret:
                    yield (b"--frame\r\n" b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n")
            return Response(error_generator(), mimetype="multipart/x-mixed-replace; boundary=frame")

        def generate_frames(rtsp_url, model_type, system_model, existing_model, model, inference_manager, stream_id):
            cap = None
            try:
                if not rtsp_url:
                    return
                print(f"正在连接RTSP流: {rtsp_url}")
                cap = cv2.VideoCapture(rtsp_url)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                cap.set(cv2.CAP_PROP_FPS, 30)

                if not cap.isOpened():
                    error_frame = generate_error_frame("无法连接RTSP流，请检查地址和网络连接")
                    ret, buffer = cv2.imencode(".jpg", error_frame)
                    if ret:
                        yield (b"--frame\r\n" b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n")
                    return

                print("RTSP流连接成功，开始处理帧...")
                frame_count = 0

                while True:
                    if stream_id in rtsp_streams and rtsp_streams[stream_id]["stop_flag"]:
                        break
                    ret, frame = cap.read()
                    if not ret:
                        error_frame = generate_error_frame("视频流中断，正在尝试重连...")
                        ret, buffer = cv2.imencode(".jpg", error_frame)
                        if ret:
                            yield (b"--frame\r\n" b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n")
                        time.sleep(1)
                        continue

                    frame_count += 1
                    results = model(frame)
                    annotated_frame = results[0].plot()
                    ret, buffer = cv2.imencode(".jpg", annotated_frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                    if not ret:
                        continue
                    yield (b"--frame\r\n" b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n")
                    time.sleep(0.033)

            except Exception as e:
                print(f"RTSP流处理错误: {e}")
                try:
                    error_frame = generate_error_frame(f"处理错误: {str(e)}")
                    ret, buffer = cv2.imencode(".jpg", error_frame)
                    if ret:
                        yield (b"--frame\r\n" b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n")
                except:
                    pass
            finally:
                if cap is not None:
                    cap.release()
                if stream_id in rtsp_streams:
                    del rtsp_streams[stream_id]

        return Response(
            generate_frames(rtsp_url, model_type, system_model, existing_model, model, inference_manager, stream_id),
            mimetype="multipart/x-mixed-replace; boundary=frame",
        )

    @bp.route("/api/project/<int:project_id>/rtsp_stream/stop", methods=["POST"])
    def api_stop_rtsp_stream(project_id):
        try:
            data = request.get_json() or {}
            rtsp_url = data.get("rtsp_url", "")
            model_type = data.get("model_type", "system")
            system_model = data.get("system_model", "yolov8n")
            existing_model = data.get("existing_model")
            uploaded_model = data.get("uploaded_model")

            stream_id = f"{project_id}_{rtsp_url}_{model_type}_{system_model or existing_model or uploaded_model}"

            from routes import rtsp_streams
            if stream_id in rtsp_streams:
                rtsp_streams[stream_id]["stop_flag"] = True
                return jsonify({"success": True, "message": "停止信号已发送"})
            else:
                return jsonify({"success": True, "message": "未找到活动流"})
        except Exception as e:
            return jsonify({"success": False, "error": str(e)}), 500
