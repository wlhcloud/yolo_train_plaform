import tempfile
import zipfile
from flask import send_file
from routes import (
    os, render_template, request, jsonify, current_app,
    db, Project, Image, text,
    dataset_service_instance,
)


def register_routes(bp):
    app_name = os.getenv("APP_NAME", "")  # 如果没读到，默认为 ""
    # 如果app_name不为空就加上/{app_name}
    if app_name:
        app_name = f"/{app_name}"

    @bp.route("/project/<int:project_id>/dataset")
    def project_dataset(project_id):
        project = Project.query.get_or_404(project_id)
        page = request.args.get("page", 1, type=int)
        per_page = request.args.get("per_page", 50, type=int)
        per_page = min(per_page, 100)

        images_pagination = Image.query.filter_by(project_id=project_id).paginate(
            page=page, per_page=per_page, error_out=False
        )
        images = images_pagination.items
        train_count = Image.query.filter_by(
            project_id=project_id, dataset_type="train"
        ).count()
        val_count = Image.query.filter_by(project_id=project_id, dataset_type="val").count()
        test_count = Image.query.filter_by(
            project_id=project_id, dataset_type="test"
        ).count()
        unassigned_count = Image.query.filter_by(
            project_id=project_id, dataset_type="unassigned"
        ).count()

        return render_template(
            "dataset.html",
            project=project,
            app_name=app_name,
            train_count=train_count,
            images=images,
            pagination=images_pagination,
            val_count=val_count,
            test_count=test_count,
            unassigned_count=unassigned_count,
        )

    @bp.route("/api/project/<int:project_id>/dataset/update", methods=["POST"])
    def api_update_dataset(project_id):
        data = request.get_json()
        image_ids = data.get("image_ids", [])
        dataset_type = data.get("dataset_type")

        result = dataset_service_instance.update_dataset(
            project_id, image_ids, dataset_type
        )
        return jsonify(result)

    @bp.route("/api/project/<int:project_id>/dataset/auto_assign", methods=["POST"])
    def api_auto_assign_dataset(project_id):
        result = dataset_service_instance.auto_assign_dataset(project_id)
        return jsonify(result)

    @bp.route("/api/project/<int:project_id>/dataset/download")
    def api_download_dataset(project_id):
        try:
            project = Project.query.get_or_404(project_id)

            project_dir = os.path.join(
                current_app.root_path, "static/datasets", str(project_id)
            )
            if not os.path.exists(project_dir):
                dataset_service_instance.organize_dataset_directories(project_id)

            if not os.path.exists(project_dir):
                return jsonify({"success": False, "message": "数据集目录不存在"}), 404

            temp_dir = tempfile.mkdtemp()
            zip_filename = f"dataset_{project_id}.zip"
            zip_filepath = os.path.join(temp_dir, zip_filename)

            with zipfile.ZipFile(zip_filepath, "w", zipfile.ZIP_DEFLATED) as zipf:
                for root, dirs, files in os.walk(project_dir):
                    for file in files:
                        file_path = os.path.join(root, file)
                        arcname = os.path.relpath(file_path, project_dir)
                        zipf.write(file_path, arcname)

            return send_file(
                zip_filepath,
                as_attachment=True,
                download_name=zip_filename,
                mimetype="application/zip",
            )

        except Exception as e:
            print(f"下载数据集时出错: {e}")
            return jsonify({"success": False, "message": str(e)}), 500
