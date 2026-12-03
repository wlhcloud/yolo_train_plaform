import json
import posixpath
from PIL import Image as PILImage
from datetime import datetime
from routes import (
    os, shutil, flash, redirect, url_for, render_template, request,
    current_app, jsonify, db, Project, Image, text, zipfile,
    image_service_instance,
)


def register_routes(bp):
    app_name = os.getenv("APP_NAME", "")  # 如果没读到，默认为 ""
     # 如果app_name不为空就加上/{app_name}
    if app_name:
        app_name = f"/{app_name}"
    @bp.route("/project/<int:project_id>/images")
    def project_images(project_id):
        project = Project.query.get_or_404(project_id)
        imgs_count = Image.query.filter_by(project_id=project_id).count()
        page = request.args.get("page", 1, type=int)
        per_page = request.args.get("per_page", 50, type=int)
        per_page = min(per_page, 100)
        keyword = request.args.get("keyword", "").strip()
        annotate_status = request.args.get("annotate_status", "")

        query = Image.query.filter_by(project_id=project_id)
        if keyword:
            query = query.filter(Image.original_filename.ilike(f"%{keyword}%"))
        if annotate_status == "annotated":
            query = query.filter(Image.annotations.any())
        elif annotate_status == "unannotated":
            query = query.filter(~Image.annotations.any())

        images_pagination = query.order_by(
            Image.id.desc()
        ).paginate(page=page, per_page=per_page, error_out=False)

        sql = """
        SELECT i.project_id, COUNT(i.*) AS label_count
        FROM jiandu_yolo.image i
        WHERE i.project_id = :project_id
        and i.id in (select image_id from jiandu_yolo.annotation group by image_id )
        GROUP BY i.project_id
    """
        result = db.session.execute(text(sql), {"project_id": project_id}).fetchall()

        sql = """
        SELECT i.project_id, COUNT(a.*) AS annotation_count
        FROM jiandu_yolo.annotation a left join  jiandu_yolo.image i on a.image_id=i.id
        WHERE i.project_id = :project_id
        GROUP BY i.project_id
    """
        annotationresult = db.session.execute(
            text(sql), {"project_id": project_id}
        ).fetchall()

        return render_template(
            "images.html",
            project=project,
            app_name=app_name,
            page=page,
            per_page=per_page,
            keyword=keyword,
            annotate_status=annotate_status,
            images=images_pagination,
            imgs_count=imgs_count,
            label_count=result
            and result[0]
            or {"project_id": project_id, "label_count": 0},
            annotation_count=annotationresult
            and annotationresult[0]
            or {"project_id": project_id, "annotation_count": 0},
            pagination=images_pagination,
        )

    @bp.route("/project/<int:project_id>/images/upload")
    def images_upload(project_id):
        project = Project.query.get_or_404(project_id)
        imgs_count = Image.query.filter_by(project_id=project_id).count()
        page = request.args.get("page", 1, type=int)
        per_page = request.args.get("per_page", 50, type=int)
        per_page = min(per_page, 100)

        images_pagination = Image.query.filter_by(project_id=project_id).paginate(
            page=page, per_page=per_page, error_out=False
        )

        sql = """
        SELECT i.project_id, COUNT(i.*) AS label_count
        FROM jiandu_yolo.image i
        WHERE i.project_id = :project_id
        and i.id in (select image_id from jiandu_yolo.annotation group by image_id )
        GROUP BY i.project_id
    """
        result = db.session.execute(text(sql), {"project_id": project_id}).fetchall()

        sql = """
        SELECT i.project_id, COUNT(a.*) AS annotation_count
        FROM jiandu_yolo.annotation a left join  jiandu_yolo.image i on a.image_id=i.id
        WHERE i.project_id = :project_id
        GROUP BY i.project_id
    """
        annotationresult = db.session.execute(
            text(sql), {"project_id": project_id}
        ).fetchall()

        return render_template(
            "images_upload.html",
            project=project,
            app_name=app_name,
            page=page,
            per_page=per_page,
            images=images_pagination,
            imgs_count=imgs_count,
            label_count=result
            and result[0]
            or {"project_id": project_id, "label_count": 0},
            annotation_count=annotationresult
            and annotationresult[0]
            or {"project_id": project_id, "annotation_count": 0},
            pagination=images_pagination,
        )

    @bp.route("/project/<int:project_id>/image/<int:image_id>/delete", methods=["POST"])
    def delete_image(project_id, image_id):
        project = Project.query.get_or_404(project_id)
        image = Image.query.get_or_404(image_id)

        if image.project_id != project_id:
            flash("无效的图片ID", "error")
            return redirect(url_for(".images_upload", project_id=project_id))

        image_path = os.path.join(current_app.root_path, image.path)

        try:
            db.session.delete(image)
            db.session.commit()

            if os.path.exists(image_path):
                os.remove(image_path)

            txt_file_path = os.path.splitext(image_path)[0] + ".txt"
            if os.path.exists(txt_file_path):
                os.remove(txt_file_path)

            flash(f'图片 "{image.original_filename}" 已删除', "success")
        except Exception as e:
            db.session.rollback()
            flash(f"删除图片时出错: {str(e)}", "error")

        return redirect(url_for(".project_images", project_id=project_id))

    @bp.route("/project/<int:project_id>/upload_images", methods=["POST"])
    def upload_images(project_id):
        project = Project.query.get_or_404(project_id)

        if "zip_file" in request.files:
            zip_file = request.files["zip_file"]
            if zip_file.filename != "":
                zip_path = os.path.join(
                    "static/uploads", f"{project_id}_{zip_file.filename}"
                )
                zip_file.save(zip_path)

                with zipfile.ZipFile(zip_path, "r") as zip_ref:
                    extract_path = os.path.join("static/uploads", str(project_id))
                    os.makedirs(extract_path, exist_ok=True)
                    zip_ref.extractall(extract_path)

                os.remove(zip_path)

                for root, dirs, files in os.walk(extract_path):
                    for file in files:
                        if file.lower().endswith((".png", ".jpg", ".jpeg")):
                            file_path = os.path.join(root, file)
                            relative_path = os.path.relpath(file_path, "static")
                            relative_path = posixpath.join(*relative_path.split(os.sep))
                            img = PILImage.open(file_path)
                            width, height = img.size

                            image = Image(
                                filename=file,
                                original_filename=file,
                                path=relative_path,
                                project_id=project_id,
                                width=width,
                                height=height,
                            )
                            db.session.add(image)

                db.session.commit()
                flash("ZIP文件上传并解压成功", "success")
                return redirect(url_for(".project_images", project_id=project_id))

        if "images" in request.files:
            images = request.files.getlist("images")
            for image_file in images:
                if image_file.filename != "":
                    filename = f"{project_id}_{int(datetime.now().timestamp()*1000)}_{image_file.filename}"
                    file_path = os.path.join("static/uploads", filename)
                    image_file.save(file_path)

                    img = PILImage.open(file_path)
                    width, height = img.size

                    relative_path = os.path.join("uploads", filename)
                    relative_path = posixpath.join(*relative_path.split(os.sep))
                    image = Image(
                        filename=filename,
                        original_filename=image_file.filename,
                        path=relative_path,
                        project_id=project_id,
                        width=width,
                        height=height,
                    )
                    db.session.add(image)

            db.session.commit()
            flash("图片上传成功", "success")

        return redirect(url_for(".project_images", project_id=project_id))

    @bp.route("/project/<int:project_id>/delete_selected_images", methods=["POST"])
    def delete_selected_images(project_id):
        project = Project.query.get_or_404(project_id)

        try:
            image_ids_json = request.form.get("image_ids", "[]")
            image_ids = json.loads(image_ids_json)

            if not image_ids:
                flash("未选择任何图片", "warning")
                return redirect(url_for(".project_images", project_id=project_id))

            deleted_count, errors = image_service_instance.delete_images(image_ids)

            if errors:
                for error in errors:
                    flash(error, "error")

            if deleted_count > 0:
                flash(f"成功删除 {deleted_count} 张图片", "success")
            elif not errors:
                flash("未删除任何图片", "warning")

        except Exception as e:
            flash(f"批量删除图片时出错: {str(e)}", "error")

        return redirect(url_for(".project_images", project_id=project_id))

    @bp.route("/project/<int:project_id>/delete_unannotated_images", methods=["POST"])
    def delete_unannotated_images(project_id):
        project = Project.query.get_or_404(project_id)

        try:
            deleted_count, errors = image_service_instance.delete_unannotated_images(
                project_id
            )

            if errors:
                for error in errors:
                    flash(error, "error")

            if deleted_count > 0:
                flash(f"成功删除 {deleted_count} 张未标注的图片", "success")
            elif deleted_count == 0:
                flash("没有未标注的图片需要删除", "info")

        except Exception as e:
            flash(f"删除未标注图片时出错: {str(e)}", "error")

        return redirect(url_for(".project_images", project_id=project_id))

    @bp.route("/api/project/<int:project_id>/images/delete_selected", methods=["POST"])
    def api_delete_selected_images(project_id):
        try:
            project = Project.query.get_or_404(project_id)
            data = request.get_json()
            image_ids = data.get("image_ids", [])

            if not image_ids:
                return jsonify({"success": False, "message": "未提供图片ID"})

            deleted_count, errors = image_service_instance.delete_images(image_ids)

            if errors:
                return jsonify({"success": False, "message": "; ".join(errors)})

            return jsonify(
                {
                    "success": True,
                    "deleted_count": deleted_count,
                    "message": f"成功删除 {deleted_count} 张图片",
                }
            )
        except Exception as e:
            return jsonify({"success": False, "message": f"删除图片时出错: {str(e)}"})

    @bp.route("/api/project/<int:project_id>/images/delete_unannotated", methods=["POST"])
    def api_delete_unannotated_images(project_id):
        try:
            project = Project.query.get_or_404(project_id)

            deleted_count, errors = image_service_instance.delete_unannotated_images(
                project_id
            )

            if errors:
                return jsonify({"success": False, "message": "; ".join(errors)})

            return jsonify(
                {
                    "success": True,
                    "deleted_count": deleted_count,
                    "message": f"成功删除 {deleted_count} 张未标注图片",
                }
            )
        except Exception as e:
            return jsonify({"success": False, "message": f"删除未标注图片时出错: {str(e)}"})
