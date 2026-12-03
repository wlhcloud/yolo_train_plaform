import json
import tempfile
import zipfile
from datetime import datetime
from routes import (
    os, render_template, request, jsonify, current_app, send_file, db,
    Project, Label, ReasoningMaterial,
    ReasoningMaterialService, reasoning_material_service,
    ProjectDirManager, log,
)


def register_routes(bp):
    app_name = os.getenv("APP_NAME", "")  # 如果没读到，默认为 ""
    # 如果app_name不为空就加上/{app_name}
    if app_name:
        app_name = f"/{app_name}"

    @bp.route("/api/material/<int:project_id>/page")
    def inference_material(project_id):
        project = Project.query.get_or_404(project_id)
        return render_template("reasoning_material.html", project=project, app_name=app_name)

    @bp.route("/api/material/<int:project_id>/image")
    def infer_image_material(project_id):
        project = Project.query.get_or_404(project_id)
        page = request.args.get("page", 1, type=int)
        per_page = request.args.get("per_page", 10, type=int)

        pagination = (
            ReasoningMaterial.query.filter_by(project_id=project_id, material_type=1)
            .order_by(ReasoningMaterial.created_at.desc())
            .paginate(page=page, per_page=per_page, error_out=False)
        )
        materials = pagination.items

        for m in materials:
            m.size_kb = f"{(m.size_bytes or 0) / 1024:.1f} KB"
            if m.status == 0:
                m.status_text = "未开始，已配置" if m.config else "未开始"
                m.status_class = "badge-not-start"
            elif m.status == 1:
                m.status_text = "推理中"
                m.status_class = "badge-inferring"
            elif m.status == 2:
                m.status_text = "已推理"
                m.status_class = "badge-completed"
            else:
                m.status_text = "未知"
                m.status_class = "badge-secondary"

        return render_template("infer/image_material.html", project=project, app_name=app_name, materials=materials, pagination=pagination)

    @bp.route("/api/material/<int:project_id>/video")
    def infer_video_material(project_id):
        project = Project.query.get_or_404(project_id)
        page = request.args.get("page", 1, type=int)
        per_page = request.args.get("per_page", 10, type=int)

        pagination = (
            ReasoningMaterial.query.filter_by(project_id=project_id, material_type=2)
            .order_by(ReasoningMaterial.created_at.desc())
            .paginate(page=page, per_page=per_page, error_out=False)
        )
        materials = pagination.items

        for m in materials:
            m.size_kb = f"{(m.size_bytes or 0) / 1024:.1f} KB"
            if m.status == 0:
                m.status_text = "未开始，已配置" if m.config else "未开始"
                m.status_class = "badge-not-start"
            elif m.status == 1:
                m.status_text = "推理中"
                m.status_class = "badge-inferring"
            elif m.status == 2:
                m.status_text = "已推理"
                m.status_class = "badge-completed"
            else:
                m.status_text = "未知"
                m.status_class = "badge-secondary"

        return render_template("infer/video_material.html", project=project, app_name=app_name, materials=materials, pagination=pagination)

    @bp.route("/api/material/<int:project_id>/rtsp")
    def infer_rtsp_material(project_id):
        project = Project.query.get_or_404(project_id)
        page = request.args.get("page", 1, type=int)
        per_page = request.args.get("per_page", 10, type=int)

        pagination = (
            ReasoningMaterial.query.filter_by(project_id=project_id, material_type=3)
            .order_by(ReasoningMaterial.created_at.desc())
            .paginate(page=page, per_page=per_page, error_out=False)
        )
        materials = pagination.items

        for m in materials:
            if m.status == 0:
                m.status_text = "未开始，已配置" if m.config else "未开始"
                m.status_class = "badge-not-start"
            elif m.status == 1:
                m.status_text = "推理中"
                m.status_class = "badge-inferring"
            elif m.status == 2:
                m.status_text = "已推理"
                m.status_class = "badge-completed"
            else:
                m.status_text = "未知"
                m.status_class = "badge-secondary"

        return render_template("infer/rtsp_material.html", project=project, app_name=app_name, materials=materials, pagination=pagination)

    @bp.route("/api/material/<int:project_id>/upload_images", methods=["POST"])
    def upload_images_material(project_id):
        project = Project.query.get_or_404(project_id)
        upload_base = ProjectDirManager.ensure_project_material_dir(project_id)

        if "zip_file" in request.files and request.files["zip_file"].filename != "":
            zip_file = request.files["zip_file"]
            zip_path = os.path.join(upload_base, zip_file.filename)
            os.makedirs(upload_base, exist_ok=True)
            zip_file.save(zip_path)
            with zipfile.ZipFile(zip_path, "r") as zip_ref:
                zip_ref.extractall(upload_base)
            os.remove(zip_path)

            for root, dirs, files in os.walk(upload_base):
                for file in files:
                    if file.lower().endswith(tuple(ReasoningMaterialService.IMAGE_EXTS)):
                        file_path = os.path.join(root, file)
                        reasoning_material_service.save_material_file(
                            src_path=file_path, project_id=project_id, upload_base=upload_base,
                            material_type=1, origin_filename=file,
                        )
            db.session.commit()

        if "imageFiles" in request.files:
            images = request.files.getlist("imageFiles")
            for image_file in images:
                if image_file.filename != "":
                    temp_path = os.path.join(upload_base, image_file.filename)
                    os.makedirs(upload_base, exist_ok=True)
                    image_file.save(temp_path)
                    reasoning_material_service.save_material_file(
                        src_path=temp_path, project_id=project_id, upload_base=upload_base,
                        material_type=1, origin_filename=image_file.filename,
                    )
                    os.remove(temp_path)
            db.session.commit()

        return jsonify({"success": True}), 200

    @bp.route("/api/material/<int:project_id>/delete", methods=["POST"])
    def delete_material(project_id):
        project = Project.query.get_or_404(project_id)
        data = request.get_json()

        if not data or "ids" not in data:
            return jsonify({"success": False, "message": "缺少参数 ids"}), 400

        ids = data["ids"]
        if not isinstance(ids, list) or len(ids) == 0:
            return jsonify({"success": False, "message": "ids 必须是非空列表"}), 400

        materials = ReasoningMaterial.query.filter(
            ReasoningMaterial.project_id == project_id, ReasoningMaterial.id.in_(ids)
        ).all()

        if not materials:
            return jsonify({"success": False, "message": "没有找到可删除的素材"}), 404

        try:
            for m in materials:
                if m.material_type in (1, 2):
                    if m.path and os.path.exists(m.path):
                        os.remove(m.path)
                if m.cover_image and os.path.exists(m.cover_image):
                    os.remove(m.cover_image)
                db.session.delete(m)
            db.session.commit()
            return jsonify({"success": True, "message": f"成功删除 {len(materials)} 个素材"})
        except Exception as e:
            db.session.rollback()
            current_app.logger.error(f"delete_material error: {e}")
            return jsonify({"success": False, "message": f"删除失败: {str(e)}"}), 500

    @bp.route("/api/material/<int:project_id>/config/<int:id>", methods=["GET"])
    def material_config_page(project_id, id):
        project = Project.query.get_or_404(project_id)
        materials = ReasoningMaterial.query.filter_by(id=id, project_id=project_id).first_or_404()
        material_config_str = json.dumps(materials.config, ensure_ascii=False) if materials.config else ""
        return render_template("material_config.html", project=project, app_name=app_name, materials=materials, material_config=material_config_str)

    @bp.route("/api/material/<int:project_id>/config/save", methods=["POST"])
    def save_material_config(project_id):
        data = request.get_json()
        if not data or "config" not in data:
            return jsonify({"success": False, "message": "缺少参数 config"}), 400

        annotations = data["config"]["annotations"]
        labels = data["config"]["labels"]
        material_id = data.get("id")

        if len(labels) == 0 or len(annotations) == 0:
            return jsonify({"success": False, "message": "请先配置区域信息！"}), 400

        material = ReasoningMaterial.query.filter_by(id=material_id, project_id=project_id).first()
        material.config = data["config"]
        material.updated_at = datetime.utcnow()
        db.session.commit()
        return jsonify({"success": True}), 200

    @bp.route("/api/material/<int:project_id>/config/sync", methods=["POST"])
    def sync_material_config(project_id):
        data = request.get_json()
        if not data or "config" not in data:
            return jsonify({"success": False, "message": "缺少参数 config"}), 400

        config = data["config"]
        annotations = config.get("annotations", [])
        labels = config.get("labels", [])

        if not labels or not annotations:
            return jsonify({"success": False, "message": "请先配置区域信息！"}), 400

        materials = ReasoningMaterial.query.filter_by(project_id=project_id).all()
        if not materials:
            return jsonify({"success": False, "message": "该项目下暂无素材"}), 404

        now = datetime.utcnow()
        try:
            for material in materials:
                material.config = config
                material.updated_at = now
            db.session.commit()
        except Exception as e:
            db.session.rollback()
            return jsonify({"success": False, "message": "同步失败"}), 500

        return jsonify({"success": True, "count": len(materials)}), 200

    @bp.route("/api/material/<int:project_id>/upload_videos", methods=["POST"])
    def upload_videos_material(project_id):
        project = Project.query.get_or_404(project_id)
        upload_base = ProjectDirManager.ensure_project_material_dir(project_id)

        if "videoFiles" in request.files:
            videos = request.files.getlist("videoFiles")
            for video_file in videos:
                if video_file.filename != "":
                    temp_path = os.path.join(upload_base, video_file.filename)
                    os.makedirs(upload_base, exist_ok=True)
                    video_file.save(temp_path)
                    reasoning_material_service.save_material_file(
                        src_path=temp_path, project_id=project_id, upload_base=upload_base,
                        material_type=2, origin_filename=video_file.filename,
                    )
                    os.remove(temp_path)
            db.session.commit()

        return jsonify({"success": True}), 200

    @bp.route("/api/material/<int:project_id>/upload_rtsp", methods=["POST"])
    def upload_rtsp_material(project_id):
        project = Project.query.get_or_404(project_id)
        upload_base = ProjectDirManager.ensure_project_material_dir(project_id)

        try:
            filename = request.form.get("rtspName")
            rtsp_url = request.form.get("rtspUrl")
            start_time = request.form.get("startTime")
            end_time = request.form.get("endTime")

            if not filename:
                return jsonify({"success": False, "message": "参数 rtspName 不能为空"}), 400
            if not rtsp_url:
                return jsonify({"success": False, "message": "参数 rtspUrl 不能为空"}), 400

            reasoning_material_service.save_material_file(
                src_path=rtsp_url, project_id=project_id, upload_base=upload_base,
                material_type=3, origin_filename=filename,
                rtsp_url=rtsp_url, start_time=start_time, end_time=end_time,
            )
            db.session.commit()
            return jsonify({"success": True}), 200
        except Exception as e:
            current_app.logger.error(f"upload_rtsp_material error: {e}")
            db.session.rollback()
            return jsonify({"success": False, "message": str(e)}), 500

    @bp.route("/api/inference/labels/<int:label_id>/update", methods=["POST"])
    def api_inference_update_label(label_id):
        target = request.form.get("target")
        label = Label.query.get_or_404(label_id)
        label.target = target
        db.session.commit()
        return jsonify({"success": True}), 200

    @bp.route("/api/inference/<int:project_id>/material", methods=["GET"])
    def api_inference_material_page(project_id):
        page = request.args.get("page", 1, type=int)
        per_page = request.args.get("per_page", 10, type=int)
        project = Project.query.get_or_404(project_id)

        pagination = (
            ReasoningMaterial.query.filter_by(project_id=project_id)
            .order_by(ReasoningMaterial.created_at.desc())
            .paginate(page=page, per_page=per_page, error_out=False)
        )
        materials = pagination.items

        for m in materials:
            if m.result and m.result.get("success"):
                m.total_count = m.result.get("result", {}).get("total_count", 0)
            else:
                m.total_count = 0
            if m.status == 0:
                m.status_text = "未开始，已配置" if m.config else "未开始"
                m.status_class = "badge-not-start"
            elif m.status == 1:
                m.status_text = "推理中"
                m.status_class = "badge-inferring"
            elif m.status == 2:
                m.status_text = "已推理"
                m.status_class = "badge-completed"
            else:
                m.status_text = "未知"
                m.status_class = "badge-secondary"

        return render_template("infer/inference_material.html", project=project, app_name=app_name, materials=materials, pagination=pagination)

    @bp.route("/api/inference/complex/reasoning")
    def api_complex_reasoning_page():
        return render_template("/infer/complex_reasoning.html")

    @bp.route("/api/inference/<int:project_id>/start", methods=["GET"])
    def api_inference_start(project_id):
        project = Project.query.get_or_404(project_id)
        return jsonify({"success": True}), 200

    @bp.route("/api/inference/<int:project_id>/result/<int:id>", methods=["GET"])
    def inference_result_page(project_id, id):
        project = Project.query.get_or_404(project_id)
        material = ReasoningMaterial.query.filter_by(id=id, project_id=project_id).first_or_404()
        return render_template("infer/inference_result.html", project=project,app_name=app_name, material=material, material_result=material.result)

    @bp.route("/api/inference/<int:project_id>/duration-stats", methods=["GET"])
    def api_inference_duration_stats(project_id):
        Project.query.get_or_404(project_id)
        count = request.args.get("count", type=int)
        if count is None:
            count = request.args.get("limit", 20, type=int)
        count = min(max(count or 20, 1), 200)

        material_type_text = {
            1: "图片",
            2: "视频",
            3: "RTSP",
        }
        materials = (
            ReasoningMaterial.query.filter(
                ReasoningMaterial.project_id == project_id,
                ReasoningMaterial.start_time.isnot(None),
            )
            .order_by(ReasoningMaterial.start_time.desc(), ReasoningMaterial.id.desc())
            .limit(count)
            .all()
        )

        rows = []
        for material in materials:
            result = material.result if isinstance(material.result, dict) else {}
            duration_ms = result.get("duration_ms")
            if duration_ms is None and material.start_time and material.end_time:
                duration_ms = round(
                    (material.end_time - material.start_time).total_seconds() * 1000,
                    2,
                )

            rows.append({
                "material_id": material.id,
                "filename": material.filename,
                "material_type": material.material_type,
                "material_type_text": material_type_text.get(material.material_type, "未知"),
                "call_time": material.start_time.strftime("%Y-%m-%d %H:%M:%S") if material.start_time else None,
                "end_time": material.end_time.strftime("%Y-%m-%d %H:%M:%S") if material.end_time else None,
                "duration_seconds": round(duration_ms / 1000, 2) if duration_ms is not None else None,
                "duration_ms": duration_ms,
                "success": result.get("success"),
                "status": material.status,
            })

        return jsonify({
            "success": True,
            "project_id": project_id,
            "count": len(rows),
            "rows": rows,
        }), 200

    @bp.route("/api/server/parse", methods=["POST"])
    def parse_server_dir():
        path = request.form.get("path")
        file_type = request.form.get("type")

        if not path:
            return jsonify({"success": False, "message": "请填写合法路径"})

        abs_path = os.path.abspath(path)

        if not abs_path.startswith(ReasoningMaterialService.BASE_DIR):
            return jsonify({"success": False, "message": "非法路径"}), 403

        if not os.path.isdir(abs_path):
            return jsonify({"success": False, "message": "路径不是目录"})

        if file_type == "image":
            allow_exts = ReasoningMaterialService.IMAGE_EXTS
        elif file_type == "video":
            allow_exts = ReasoningMaterialService.VIDEO_EXTS
        else:
            allow_exts = ReasoningMaterialService.IMAGE_EXTS | ReasoningMaterialService.VIDEO_EXTS

        items = []
        for name in os.listdir(abs_path):
            full = os.path.join(abs_path, name)
            if os.path.isdir(full):
                items.append({"name": name, "path": full, "is_dir": True})
            else:
                ext = os.path.splitext(name)[1].lower()
                if ext not in allow_exts:
                    continue
                items.append({"name": name, "path": full, "is_dir": False})

        return jsonify({"success": True, "data": {"path": path, "items": items, "show_modal": True}})

    @bp.route("/api/server/<int:project_id>/save", methods=["POST"])
    def save_server_files(project_id):
        log.info(f"开始保存服务器素材")
        dirs = request.form.getlist("files")
        file_type = request.form.get("type")

        if dirs is None or len(dirs) == 0:
            return jsonify({"success": False, "message": "请先选择素材分类"})

        upload_base = ProjectDirManager.ensure_project_material_dir(project_id)

        if file_type == "image":
            allow_exts = ReasoningMaterialService.IMAGE_EXTS
            material_type = 1
        elif file_type == "video":
            allow_exts = ReasoningMaterialService.VIDEO_EXTS
            material_type = 2
        else:
            allow_exts = ReasoningMaterialService.IMAGE_EXTS | ReasoningMaterialService.VIDEO_EXTS

        for dir_path in dirs:
            if not os.path.isdir(dir_path):
                continue
            source_type = os.path.basename(dir_path.rstrip("/"))

            for name in os.listdir(dir_path):
                full_path = os.path.join(dir_path, name)
                if not os.path.isfile(full_path):
                    continue
                ext = os.path.splitext(name)[1].lower()
                if ext not in allow_exts:
                    continue
                reasoning_material_service.save_material_file(
                    src_path=full_path, project_id=project_id, upload_base=upload_base,
                    material_type=material_type, source_type=source_type, origin_filename=name,
                )
        db.session.commit()
        log.info(f"结束保存服务器素材")
        return jsonify({"success": True})

    @bp.route("/api/project/<int:project_id>/export_zip", methods=["GET"])
    def export_materials_zip(project_id):
        project = Project.query.get_or_404(project_id)

        base_dir = tempfile.mkdtemp(prefix=f"export_project_{project_id}_")

        excel_map = {1: "image_excel.xlsx", 2: "video_excel.xlsx", 3: "rtsp_excel.xlsx"}
        excel_paths = []

        for material_type, excel_name in excel_map.items():
            materials = ReasoningMaterial.query.filter(
                ReasoningMaterial.project_id == project_id,
                ReasoningMaterial.material_type == material_type,
                ReasoningMaterial.status == 2,
            ).all()

            if not materials:
                continue

            data = ReasoningMaterialService.aggregate_by_category(materials, project.name)
            excel_path = os.path.join(base_dir, excel_name)
            ReasoningMaterialService.build_excel(data, excel_path)
            excel_paths.append(excel_path)

        zip_name = f"materials_export_{project.name}.zip"
        zip_path = os.path.join(base_dir, zip_name)

        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zipf:
            for path in excel_paths:
                zipf.write(path, arcname=os.path.basename(path))

        return send_file(zip_path, as_attachment=True, download_name=zip_name, mimetype="application/zip")
