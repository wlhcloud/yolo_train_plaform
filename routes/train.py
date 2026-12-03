from datetime import datetime
from routes import (
    os, render_template, request, jsonify, current_app, send_file,
    db, Project, ModelVersion,
    training_service_instance, export_service_instance,
)


def register_routes(bp):
    app_name = os.getenv("APP_NAME", "")  # 如果没读到，默认为 ""
    # 如果app_name不为空就加上/{app_name}
    if app_name:
        app_name = f"/{app_name}"

    @bp.route("/project/<int:project_id>/train")
    def project_train(project_id):
        project = Project.query.get_or_404(project_id)
        status = training_service_instance.get_training_status(project_id)
        versions = ModelVersion.query.filter_by(project_id=project_id).order_by(ModelVersion.id.desc()).all()
        return render_template("train.html", project=project, app_name=app_name, status=status, versions=versions)



    @bp.route("/api/project/<int:project_id>/train", methods=["POST"])
    def api_start_training(project_id):
        try:
            data = request.get_json()
            epochs = data.get("epochs", 20)
            model_arch = data.get("model_arch", "yolov8n.pt")
            img_size = data.get("img_size", 640)
            batch_size = data.get("batch_size", 16)
            use_gpu = data.get("use_gpu", True)

            result = training_service_instance.start_training(
                project_id, epochs, model_arch, img_size, batch_size, use_gpu
            )
            return jsonify(result)
        except Exception as e:
            return jsonify({"success": False, "message": f"启动训练失败: {str(e)}"})

    @bp.route("/api/project/<int:project_id>/train/stop", methods=["POST"])
    def api_stop_training(project_id):
        result = training_service_instance.stop_training(project_id)
        return jsonify(result)

    @bp.route("/api/project/<int:project_id>/train/status")
    def api_train_status(project_id):
        status = training_service_instance.get_training_status(project_id)
        return jsonify(status)

    @bp.route("/api/project/<int:project_id>/models")
    def api_model_versions(project_id):
        versions = ModelVersion.query.filter_by(project_id=project_id).order_by(ModelVersion.id.desc()).all()
        return jsonify({
            "success": True,
            "versions": [{
                "id": v.id,
                "version": v.version,
                "model_path": v.model_path,
                "description": v.description,
                "epochs": v.epochs,
                "img_size": v.img_size,
                "batch_size": v.batch_size,
                "model_arch": v.model_arch,
                "metrics": v.metrics,
                "is_active": v.is_active,
                "released_at": v.released_at.strftime("%Y-%m-%d %H:%M") if v.released_at else None,
                "created_at": v.created_at.strftime("%Y-%m-%d %H:%M") if v.created_at else None,
            } for v in versions]
        })

    @bp.route("/api/project/<int:project_id>/models/<int:version_id>/publish", methods=["POST"])
    def api_publish_model_version(project_id, version_id):
        version = ModelVersion.query.filter_by(id=version_id, project_id=project_id).first_or_404()
        ModelVersion.query.filter_by(project_id=project_id).update({"is_active": False})
        version.is_active = True
        version.released_at = datetime.now()
        project = Project.query.get_or_404(project_id)
        project.model_path = version.model_path
        db.session.commit()
        return jsonify({"success": True, "message": f"版本 {version.version} 已发布"})

    @bp.route("/api/project/<int:project_id>/models/<int:version_id>/unpublish", methods=["POST"])
    def api_unpublish_model_version(project_id, version_id):
        version = ModelVersion.query.filter_by(id=version_id, project_id=project_id).first_or_404()
        if not version.is_active:
            return jsonify({"success": False, "message": "该版本未发布"})
        version.is_active = False
        db.session.commit()
        return jsonify({"success": True, "message": f"版本 {version.version} 已取消发布"})

    @bp.route("/api/project/<int:project_id>/models/<int:version_id>/update", methods=["POST"])
    def api_update_model_version(project_id, version_id):
        import shutil
        version = ModelVersion.query.filter_by(id=version_id, project_id=project_id).first_or_404()
        data = request.get_json()
        new_version = data.get("version", "").strip()
        if not new_version:
            return jsonify({"success": False, "message": "版本号不能为空"})
        if new_version == version.version:
            return jsonify({"success": True, "message": "版本号未变化"})

        old_dir = os.path.join(current_app.root_path, "static", "models", str(project_id), version.version)
        new_dir = os.path.join(current_app.root_path, "static", "models", str(project_id), new_version)

        # 重命名版本目录
        if os.path.exists(old_dir):
            os.rename(old_dir, new_dir)

        old_model_path = version.model_path
        old_version = version.version
        version.version = new_version
        version.model_path = old_model_path.replace(f"/{old_version}/", f"/{new_version}/")
        db.session.commit()
        return jsonify({"success": True, "message": "版本号已更新"})

    @bp.route("/api/project/<int:project_id>/models/<int:version_id>", methods=["DELETE"])
    def api_delete_model_version(project_id, version_id):
        import shutil
        version = ModelVersion.query.filter_by(id=version_id, project_id=project_id).first_or_404()
        # 删除整个版本目录: static/models/<project_id>/<version>/weights/  -> 删 static/models/<project_id>/<version>/
        version_dir = os.path.join(current_app.root_path, "static", "models", str(project_id), version.version)
        if os.path.exists(version_dir):
            shutil.rmtree(version_dir)
        db.session.delete(version)
        db.session.commit()
        return jsonify({"success": True, "message": f"版本 {version.version} 已删除"})

    @bp.route("/project/<int:project_id>/export")
    def project_export(project_id):
        project = Project.query.get_or_404(project_id)
        root_path = current_app.root_path
        return render_template("export.html", project=project, app_name=app_name, root_path=root_path)

    @bp.route("/api/project/<int:project_id>/export/<format>", methods=["POST"])
    def api_export_model(project_id, format):
        result = export_service_instance.export_model(project_id, format)
        return jsonify(result)

    @bp.route("/download/<path:filename>")
    def download_file(filename):
        full_path = os.path.join(current_app.root_path, filename)

        if not os.path.exists(full_path):
            return "文件不存在", 404

        mimetype = "application/octet-stream"
        download_name = os.path.basename(filename)

        if filename.endswith(".onnx"):
            download_name = filename.split("/")[-1]
        elif filename.endswith(".pt"):
            download_name = filename.split("/")[-1]
        elif filename.endswith(".torchscript"):
            download_name = filename.split("/")[-1]

        return send_file(
            full_path, as_attachment=True, mimetype=mimetype, download_name=download_name
        )
