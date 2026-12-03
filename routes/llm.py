from datetime import datetime
from routes import (
    os, render_template, request, jsonify, current_app, db,
    Project, Label, LLMConfig,
    InferenceManager, secure_filename,
    save_yolobase_model, base64_to_custom_image_file,
)


def register_routes(bp):
    app_name = os.getenv("APP_NAME", "")  # 如果没读到，默认为 ""
    # 如果app_name不为空就加上/{app_name}
    if app_name:
        app_name = f"/{app_name}"

    @bp.route("/llm-config")
    def llm_config():
        return render_template("llm_config.html")

    @bp.route("/api/llm-configs", methods=["GET"])
    def api_get_llm_configs():
        try:
            configs = LLMConfig.query.order_by(LLMConfig.created_at.desc()).all()
            config_list = []
            for config in configs:
                config_list.append({
                    "id": config.id,
                    "name": config.name,
                    "base_url": config.base_url,
                    "model": config.model,
                    "is_active": config.is_active,
                    "model_type": config.model_type,
                    "model_path": config.model_path,
                    "created_at": config.created_at.isoformat(),
                })
            return jsonify({"success": True, "configs": config_list})
        except Exception as e:
            return jsonify({"success": False, "message": str(e)}), 500

    @bp.route("/api/llm-configs", methods=["POST"])
    def api_create_llm_config():
        try:
            data = request.form
            model_type = data.get("model_type")

            if model_type == "general":
                required_fields = ["name", "base_url", "model"]
                for field in required_fields:
                    if not data.get(field):
                        return jsonify({"success": False, "message": f"{field} 是必填字段"}), 400
                api_key = data.get("api_key", "")
                config = LLMConfig(
                    name=data["name"],
                    base_url=data["base_url"],
                    api_key=api_key,
                    model_type=model_type,
                    model=data["model"],
                )
            else:
                model_file = request.files.get("model_file")
                if not model_file or not model_file.filename:
                    raise ValueError("未提供上传的模型文件")
                model_path = save_yolobase_model(model_file)
                config = LLMConfig(
                    name=data["name"],
                    model_type=model_type,
                    model_path=model_path,
                    model=data["model"],
                )

            db.session.add(config)
            db.session.commit()
            return jsonify({"success": True, "message": "配置创建成功", "config_id": config.id})
        except Exception as e:
            db.session.rollback()
            return jsonify({"success": False, "message": str(e)}), 500

    @bp.route("/api/llm-configs/<int:config_id>", methods=["GET"])
    def api_get_llm_config(config_id):
        try:
            config = LLMConfig.query.get_or_404(config_id)
            return jsonify({
                "success": True,
                "config": {
                    "id": config.id, "name": config.name, "base_url": config.base_url,
                    "api_key": config.api_key, "model": config.model, "is_active": config.is_active,
                    "model_type": config.model_type, "model_path": config.model_path,
                },
            })
        except Exception as e:
            return jsonify({"success": False, "message": str(e)}), 500

    @bp.route("/api/llm-configs/<int:config_id>", methods=["PUT"])
    def api_update_llm_config(config_id):
        try:
            config = LLMConfig.query.get_or_404(config_id)
            if request.is_json:
                data = request.get_json(silent=True) or {}
            else:
                data = request.form

            model_type = data.get("model_type", config.model_type)
            if model_type:
                config.model_type = model_type
            if data.get("name") is not None:
                config.name = data.get("name")
            if data.get("base_url") is not None:
                config.base_url = data.get("base_url")
            if data.get("api_key") is not None:
                config.api_key = data.get("api_key")
            if data.get("model") is not None:
                config.model = data.get("model")

            if config.model_type == "vision":
                model_file = request.files.get("model_file")
                if model_file and model_file.filename:
                    config.model_path = save_yolobase_model(model_file)
            config.updated_at = datetime.utcnow()
            db.session.commit()
            return jsonify({"success": True, "message": "配置更新成功"})
        except Exception as e:
            db.session.rollback()
            return jsonify({"success": False, "message": str(e)}), 500

    @bp.route("/api/llm-configs/<int:config_id>", methods=["DELETE"])
    def api_delete_llm_config(config_id):
        try:
            config = LLMConfig.query.get_or_404(config_id)
            db.session.delete(config)
            db.session.commit()
            return jsonify({"success": True, "message": "配置删除成功"})
        except Exception as e:
            db.session.rollback()
            return jsonify({"success": False, "message": str(e)}), 500

    @bp.route("/api/llm-configs/<int:config_id>/activate", methods=["POST"])
    def api_activate_llm_config(config_id):
        try:
            LLMConfig.query.update({"is_active": False})
            config = LLMConfig.query.get_or_404(config_id)
            config.is_active = True
            config.updated_at = datetime.utcnow()
            db.session.commit()
            return jsonify({"success": True, "message": "配置激活成功"})
        except Exception as e:
            db.session.rollback()
            return jsonify({"success": False, "message": str(e)}), 500

    @bp.route("/api/llm-configs/active", methods=["GET"])
    def api_get_active_llm_config():
        try:
            config = LLMConfig.query.filter_by(is_active=True).first()
            if config:
                return jsonify({
                    "success": True,
                    "config": {
                        "id": config.id, "name": config.name, "base_url": config.base_url,
                        "api_key": config.api_key, "model": config.model,
                        "model_type": config.model_type, "model_path": config.model_path,
                    },
                })
            else:
                return jsonify({"success": False, "message": "没有激活的LLM配置"}), 404
        except Exception as e:
            return jsonify({"success": False, "message": str(e)}), 500

    @bp.route("/api/llm/config/active", methods=["GET"])
    def get_active_llm_config():
        try:
            config = LLMConfig.query.filter_by(is_active=True).first()
            if config:
                return jsonify({
                    "success": True,
                    "config": {
                        "id": config.id, "name": config.name, "base_url": config.base_url,
                        "model": config.model, "model_type": config.model_type,
                        "model_path": config.model_path,
                    },
                })
            else:
                return jsonify({"success": False, "message": "没有激活的LLM配置"})
        except Exception as e:
            return jsonify({"success": False, "message": str(e)})

    @bp.route("/api/project/<int:project_id>/upload_model", methods=["POST"])
    def upload_model(project_id):
        try:
            Project.query.get_or_404(project_id)
            if "model_file" not in request.files:
                return jsonify({"success": False, "error": "没有选择文件"})
            file = request.files["model_file"]
            if file.filename == "":
                return jsonify({"success": False, "error": "没有选择文件"})

            allowed_extensions = {".pt", ".pth", ".onnx"}
            file_ext = os.path.splitext(file.filename)[1].lower()
            if file_ext not in allowed_extensions:
                return jsonify({"success": False, "error": f'不支持的文件格式。支持的格式: {", ".join(allowed_extensions)}'})

            upload_dir = os.path.join("projects", str(project_id), "uploaded_models")
            os.makedirs(upload_dir, exist_ok=True)

            filename = secure_filename(file.filename)
            if os.path.exists(os.path.join(upload_dir, filename)):
                name, ext = os.path.splitext(filename)
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = f"{name}_{timestamp}{ext}"

            file_path = os.path.join(upload_dir, filename)
            file.save(file_path)
            return jsonify({"success": True, "filename": filename, "message": "模型上传成功"})
        except Exception as e:
            return jsonify({"success": False, "error": str(e)})

    @bp.route("/api/project/<int:project_id>/uploaded_models", methods=["GET"])
    def get_uploaded_models(project_id):
        try:
            Project.query.get_or_404(project_id)
            inference_manager = InferenceManager(project_id)
            models = inference_manager.get_uploaded_models()
            return jsonify({"success": True, "models": models})
        except Exception as e:
            return jsonify({"success": False, "error": str(e), "models": []}), 500

    @bp.route("/api/project/<int:project_id>/ai-assist", methods=["GET"])
    def api_get_project_ai_assist(project_id):
        project = Project.query.get_or_404(project_id)
        return jsonify({"ai_assist_enabled": project.ai_assist_enabled})

    @bp.route("/api/project/<int:project_id>/ai-assist", methods=["PUT"])
    def api_update_project_ai_assist(project_id):
        project = Project.query.get_or_404(project_id)
        data = request.get_json()
        if "ai_assist_enabled" in data:
            project.ai_assist_enabled = bool(data["ai_assist_enabled"])
            db.session.commit()
            return jsonify({"success": True, "ai_assist_enabled": project.ai_assist_enabled})
        return jsonify({"error": "缺少必要参数"}), 400

    @bp.route("/api/llm/detect", methods=["POST"])
    def llm_detect():
        try:
            data = request.get_json()
            project_id = data.get("project_id")
            image_data = data.get("image_data")

            if not project_id or not image_data:
                return jsonify({"success": False, "message": "缺少必要参数"}), 400

            project = Project.query.get_or_404(project_id)
            labels = Label.query.filter_by(project_id=project_id).all()

            if not labels:
                return jsonify({"success": False, "message": "项目中没有标签，请先创建标签"}), 400

            active_config = LLMConfig.query.filter_by(is_active=True).first()

            if active_config.model_type == "general":
                from services.llm_service import LLMService
                llm_service = LLMService()
                detections = llm_service.detect_objects_from_base64(image_data, labels)
            else:
                inference_manager = InferenceManager(project_id)
                model = inference_manager.load_model(model_path=active_config.model_path)
                image_file = base64_to_custom_image_file(image_data, "input_image.jpg")
                result = inference_manager.inference_image(model, image_file)
                detections = inference_manager.convert_llm_detections(model, result["detections"], image_file)
                print(f"使用视觉模型推理的结果：{detections}")

            return jsonify({"success": True, "detections": detections})
        except Exception as e:
            return jsonify({"success": False, "message": str(e)}), 500

    @bp.route("/api/llm/detect-by-transcription", methods=["POST"])
    def llm_detect_by_transcription():
        try:
            data = request.get_json()
            project_id = data.get("project_id")
            image_data = data.get("image_data")
            transcription = data.get("transcription", "")

            if not project_id or not image_data or not transcription.strip():
                return jsonify({"success": False, "message": "缺少必要参数"}), 400

            Project.query.get_or_404(project_id)
            active_config = LLMConfig.query.filter_by(is_active=True).first()
            if not active_config:
                return jsonify({"success": False, "message": "请先激活一个大模型配置"}), 400

            if active_config.model_type != "general":
                return jsonify({"success": False, "message": "释文AI识别需要使用通用视觉大模型配置"}), 400

            from services.llm_service import LLMService
            llm_service = LLMService()
            detections = llm_service.detect_objects_by_transcription_from_base64(
                image_data,
                transcription
            )

            detected_label_names = []
            for detection in detections:
                label_name = str(detection.get("label", "")).strip()
                if label_name and label_name not in detected_label_names:
                    detected_label_names.append(label_name)

            existing_label_names = {
                label.name for label in Label.query.filter_by(project_id=project_id).all()
            }
            palette = [
                "#A81111", "#0066ff", "#00a86b", "#f59e0b", "#8b5cf6",
                "#ef4444", "#0ea5e9", "#10b981", "#f97316", "#6366f1",
            ]
            created_labels = []

            for index, label_name in enumerate(detected_label_names):
                if label_name in existing_label_names:
                    continue
                label = Label(
                    name=label_name,
                    color=palette[(len(existing_label_names) + index) % len(palette)],
                    project_id=project_id,
                )
                db.session.add(label)
                db.session.flush()
                existing_label_names.add(label_name)
                created_labels.append({
                    "id": label.id,
                    "name": label.name,
                    "color": label.color,
                })

            if created_labels:
                db.session.commit()

            return jsonify({
                "success": True,
                "detections": detections,
                "created_labels": created_labels,
            })
        except Exception as e:
            db.session.rollback()
            return jsonify({"success": False, "message": str(e)}), 500
