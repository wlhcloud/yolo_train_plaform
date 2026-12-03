from routes import (
    os,render_template, request, jsonify, db, Project, Image,
    AnnotationTask, AnnotationTaskItem, update, annotation_service_instance,
)
import requests


def _apply_annotate_list_filters(query):
    keyword = request.args.get("keyword", "").strip()
    annotate_status = request.args.get("annotate_status", "")
    review_status = request.args.get("review_status", "")

    if keyword:
        query = query.filter(Image.original_filename.ilike(f"%{keyword}%"))
    if annotate_status == "annotated":
        query = query.filter(Image.annotations.any())
    elif annotate_status == "unannotated":
        query = query.filter(~Image.annotations.any())
    if review_status in {"pending", "approved", "rejected"}:
        query = query.filter(Image.review_status == review_status)

    return query, keyword, annotate_status, review_status


def register_routes(bp):
    # 1. 从 .env 中读取 APP_NAME 变量
    app_name = os.getenv("APP_NAME", "")  # 如果没读到，默认为 ""
     # 如果app_name不为空就加上/{app_name}
    if app_name:
        app_name = f"/{app_name}"
    @bp.route("/project/<int:project_id>/annotate_list")
    def annotate_list(project_id):
        project = Project.query.get_or_404(project_id)
        imgs_count = Image.query.filter_by(project_id=project_id).count()
        page = request.args.get("page", 1, type=int)
        per_page = request.args.get("per_page", 50, type=int)
        per_page = min(per_page, 100)
        keyword = request.args.get("keyword", "").strip()
        annotate_status = request.args.get("annotate_status", "")
        review_status = request.args.get("review_status", "")

        query, keyword, annotate_status, review_status = _apply_annotate_list_filters(
            Image.query.filter_by(project_id=project_id)
        )

        images_pagination = query.order_by(Image.id.desc()).paginate(
            page=page, per_page=per_page, error_out=False
        )

        from routes import text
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
            "annotate_list.html",
            project=project,
            page=page,
            app_name=app_name,
            per_page=per_page,
            keyword=keyword,
            annotate_status=annotate_status,
            review_status=review_status,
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

    @bp.route("/api/project/<int:project_id>/images/<int:image_id>/review/approve", methods=["POST"])
    def api_approve_image_review(project_id, image_id):
        image = Image.query.filter_by(id=image_id, project_id=project_id).first_or_404()
        if not image.annotations:
            return jsonify({"success": False, "message": "图片没有标注，不能审核通过"}), 400

        image.review_status = "approved"
        db.session.add(image)
        db.session.commit()
        return jsonify({"success": True, "review_status": image.review_status})

    @bp.route("/project/<int:project_id>/annotate")
    def annotate(project_id, page=1, per_page=10):
        project = Project.query.get_or_404(project_id)
        images = Image.query.filter_by(project_id=project_id).all()

        task_annotate_list = AnnotationTask.query.filter_by(project_id=project_id)

        task_annotate_pagination = task_annotate_list.order_by(
            AnnotationTask.created_at.desc()
        ).paginate(page=page, per_page=per_page, error_out=False)

        return render_template(
            "task_annotate.html",
            project=project,
            app_name=app_name,
            images=images,
            pagination=task_annotate_pagination,
            task_list=task_annotate_pagination.items,
        )

    @bp.route("/project/<int:project_id>/annotate/<int:image_id>")
    def annotate_image(project_id, image_id, page=1, per_page=10):
        project = Project.query.get_or_404(project_id)
        query, keyword, annotate_status, review_status = _apply_annotate_list_filters(
            Image.query.filter_by(project_id=project_id)
        )
        images = query.order_by(Image.id.desc()).all()
        current_image = Image.query.filter_by(id=image_id, project_id=project_id).first_or_404()

        return render_template(
            "annotate.html",
            project=project,
            app_name=app_name,
            images=images,
            current_image=current_image,
            keyword=keyword,
            annotate_status=annotate_status,
            review_status=review_status,
        )

    @bp.route("/project/<int:project_id>/annotate_task_image/<int:image_id>")
    def annotate_task_image(project_id, image_id, page=1, per_page=10):
        project = Project.query.get_or_404(project_id)
        images = Image.query.filter_by(project_id=project_id).all()
        current_image = Image.query.get_or_404(image_id)

        return render_template(
            "annotate_task_image.html",
            project=project,
            app_name=app_name,
            images=images,
            current_image=current_image,
        )

    @bp.route("/api/rare-chars")
    def api_rare_chars():
        rare_char_api = "http://192.168.1.239:9093/icms/rareCharInfoController.do?getDataListAi"
        stroke_order = request.args.get("stroke_order", "").strip()
        structure = request.args.get("structure", "").strip()

        try:
            response = requests.get(rare_char_api, timeout=8)
            response.raise_for_status()
            data = response.json()
            rows = data.get("obj") or []

            if stroke_order:
                rows = [
                    row for row in rows
                    if stroke_order in str(row.get("char_stroke_order", ""))
                ]
            if structure:
                rows = [
                    row for row in rows
                    if structure in str(row.get("char_structure", ""))
                ]

            return jsonify({
                "success": True,
                "msg": data.get("msg", "查询成功"),
                "obj": rows,
            })
        except Exception as exc:
            return jsonify({
                "success": False,
                "msg": f"生僻字数据获取失败: {str(exc)}",
                "obj": [],
            }), 502

    @bp.route("/api/project/<int:project_id>/labels")
    def api_labels(project_id):
        labels_data = annotation_service_instance.get_labels(project_id)
        return jsonify(labels_data)

    @bp.route("/api/project/<int:project_id>/labels/create", methods=["POST"])
    def api_create_label(project_id):
        data = request.get_json(silent=True) or {}
        name = data.get("name")
        color = data.get("color", "#0066ff")

        result = annotation_service_instance.create_label(project_id, name, color)
        return jsonify(result)

    @bp.route(
        "/api/project/<int:project_id>/labels/<int:label_id>/delete", methods=["POST"]
    )
    def api_delete_label(project_id, label_id):
        result = annotation_service_instance.delete_label(label_id)
        return jsonify(result)

    @bp.route(
        "/api/project/<int:project_id>/labels/<int:label_id>/update", methods=["POST"]
    )
    def api_update_label(project_id, label_id):
        data = request.get_json(silent=True) or {}
        name = data.get("name")
        color = data.get("color")

        result = annotation_service_instance.update_label(label_id, name, color)
        return jsonify(result)

    @bp.route("/api/image/<int:image_id>/annotations", methods=["GET"])
    def api_annotations(image_id):
        annotations_data = annotation_service_instance.get_annotations(image_id)
        return jsonify(annotations_data)

    @bp.route("/api/image/<int:image_id>/annotations/save", methods=["POST"])
    def api_save_annotations(image_id):
        data = request.get_json(silent=True) or {}
        annotations = data.get("annotations", [])

        task_item: AnnotationTaskItem = AnnotationTaskItem.query.filter_by(
            image_id=image_id
        ).first()
        if task_item:
            if annotations and len(annotations) > 0:
                if not task_item.annotate_status:
                    task_item.annotate_status = 1
                    db.session.add(task_item)
                    task_id = task_item.task_id
                    db.session.execute(
                        update(AnnotationTask)
                        .where(AnnotationTask.id == task_id)
                        .values(completed_count=AnnotationTask.completed_count + 1)
                    )
            else:
                if task_item.annotate_status:
                    task_item.annotate_status = 0
                    db.session.add(task_item)
                    task_id = task_item.task_id
                    db.session.execute(
                        update(AnnotationTask)
                        .where(AnnotationTask.id == task_id)
                        .values(completed_count=AnnotationTask.completed_count - 1)
                    )

        result = annotation_service_instance.save_annotations(image_id, annotations)
        return jsonify(result)
