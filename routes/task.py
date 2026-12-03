from datetime import datetime
from typing import List
from sqlalchemy import and_, not_
from routes import (
    os,render_template, request, jsonify, url_for, db,
    Project, Image, AnnotationTask, AnnotationTaskItem,
    SQLAlchemyError,
)


def register_routes(bp):
    app_name = os.getenv("APP_NAME", "")  # 如果没读到，默认为 ""
    # 如果app_name不为空就加上/{app_name}
    if app_name:
        app_name = f"/{app_name}"

    @bp.route("/api/task-annotation", methods=["POST"])
    def create_task_annotation():
        try:
            if not request.is_json:
                return jsonify({"success": False, "message": "请求格式错误，请使用JSON格式提交数据"}), 400

            req_data = request.get_json()
            project_id = req_data.get("project_id")
            start_time_str = req_data.get("start_time")
            end_time_str = req_data.get("end_time")
            principal = req_data.get("principal")
            image_ids = req_data.get("image_ids", [])

            missing_params = []
            if not project_id:
                missing_params.append("project_id")
            if not start_time_str:
                missing_params.append("start_time")
            if not end_time_str:
                missing_params.append("end_time")
            if not principal:
                missing_params.append("principal")
            if not isinstance(image_ids, list) or len(image_ids) == 0:
                missing_params.append("image_ids（需为非空列表）")

            if missing_params:
                return jsonify({"success": False, "message": f"缺少必要参数：{', '.join(missing_params)}"}), 400

            try:
                start_time = datetime.strptime(start_time_str, "%Y-%m-%d").date()
                end_time = datetime.strptime(end_time_str, "%Y-%m-%d").date()
            except ValueError:
                return jsonify({"success": False, "message": "日期格式错误，请使用YYYY-MM-DD格式"}), 400

            if start_time > end_time:
                return jsonify({"success": False, "message": "开始时间不能晚于结束时间"}), 400

            valid_image_ids = []
            for image_id in image_ids:
                image = Image.query.filter_by(id=image_id, project_id=project_id).first()
                if image:
                    valid_image_ids.append(image_id)

            if len(valid_image_ids) == 0:
                return jsonify({"success": False, "message": "未找到有效图片，无法创建任务明细"}), 400

            new_task = AnnotationTask(
                project_id=project_id,
                start_time=start_time,
                end_time=end_time,
                principal=principal,
                total_count=len(valid_image_ids),
                completed_count=0,
                is_submitted=0,
                created_at=datetime.utcnow(),
                updated_at=datetime.utcnow(),
            )
            db.session.add(new_task)
            db.session.flush()

            task_items = []
            for image_id in valid_image_ids:
                task_item = AnnotationTaskItem(
                    task_id=new_task.id,
                    image_id=image_id,
                    annotate_status=0,
                    created_at=datetime.utcnow(),
                    updated_at=datetime.utcnow(),
                )
                task_items.append(task_item)

            if task_items:
                db.session.add_all(task_items)

            db.session.commit()

            return jsonify({
                "success": True,
                "message": "标注任务创建成功",
                "data": {
                    "task_id": new_task.id,
                    "project_id": new_task.project_id,
                    "principal": new_task.principal,
                    "item_count": len(task_items),
                    "redirect_url": url_for(".project_detail", project_id=project_id),
                },
            }), 201

        except SQLAlchemyError as e:
            db.session.rollback()
            return jsonify({"success": False, "message": f"数据库操作失败：{str(e)}"}), 500
        except Exception as e:
            return jsonify({"success": False, "message": f"创建任务失败：{str(e)}"}), 500

    @bp.route("/api/task-annotation/<int:task_id>", methods=["PUT"])
    def update_task_annotation(task_id):
        try:
            req_data = request.get_json()
            task: AnnotationTask = AnnotationTask.query.get(task_id)
            if not task:
                return jsonify({"success": False, "message": f"未找到ID为{task_id}的标注任务"}), 404

            if task.is_submitted == 1:
                return jsonify({"success": False, "message": "该任务已提交，禁止修改"}), 403

            start_time_str = req_data.get("start_time")
            end_time_str = req_data.get("end_time")
            principal = req_data.get("principal")
            image_ids = req_data.get("image_ids", [])

            start_time = datetime.strptime(start_time_str, "%Y-%m-%d").date()
            end_time = datetime.strptime(end_time_str, "%Y-%m-%d").date()

            task.start_time = start_time
            task.end_time = end_time
            task.principal = principal
            task.total_count = len(image_ids)
            task.completed_count = 0
            task.updated_at = datetime.utcnow()

            AnnotationTaskItem.query.filter_by(task_id=task_id).delete(synchronize_session=False)
            new_task_items = []
            for image_id in image_ids:
                task_item = AnnotationTaskItem(
                    task_id=task.id,
                    image_id=image_id,
                    annotate_status=0,
                    created_at=datetime.utcnow(),
                    updated_at=datetime.utcnow(),
                )
                new_task_items.append(task_item)

            if new_task_items:
                db.session.add_all(new_task_items)

            db.session.commit()

            return jsonify({
                "success": True,
                "message": "标注任务修改成功",
                "data": {
                    "task_id": task.id,
                    "project_id": task.project_id,
                    "start_time": task.start_time.strftime("%Y-%m-%d"),
                    "end_time": task.end_time.strftime("%Y-%m-%d"),
                    "principal": task.principal,
                },
            }), 200

        except SQLAlchemyError as e:
            db.session.rollback()
            return jsonify({"success": False, "message": f"数据库操作失败：{str(e)}"}), 500
        except Exception as e:
            return jsonify({"success": False, "message": f"修改任务失败：{str(e)}"}), 500

    @bp.route("/api/task-annotation/<int:task_id>", methods=["DELETE"])
    def delete_task_annotation(task_id):
        try:
            task = AnnotationTask.query.get(task_id)
            if not task:
                return jsonify({"success": False, "message": f"未找到ID为{task_id}的标注任务"}), 404

            if task.is_submitted == 1:
                return jsonify({"success": False, "message": "该任务已提交，禁止删除"}), 403

            db.session.delete(task)
            AnnotationTaskItem.query.filter_by(task_id=task_id).delete(synchronize_session=False)
            db.session.commit()

            return jsonify({"success": True, "message": f"ID为{task_id}的标注任务及对应明细已成功删除"}), 200

        except SQLAlchemyError as e:
            db.session.rollback()
            return jsonify({"success": False, "message": f"数据库操作失败：{str(e)}"}), 500
        except Exception as e:
            return jsonify({"success": False, "message": f"删除任务失败：{str(e)}"}), 500

    @bp.route("/api/task-annotation/item", methods=["DELETE"])
    def delete_task_annotation_item():
        try:
            data = request.get_json()
            item_ids = data.get("item_ids", [])
            if not isinstance(item_ids, list) or len(item_ids) == 0:
                return jsonify({"success": False, "message": "item_ids必须是一个非空列表"}), 400

            deleted_count = AnnotationTaskItem.query.filter(
                AnnotationTaskItem.id.in_(item_ids)
            ).delete(synchronize_session=False)

            db.session.commit()

            return jsonify({"success": True, "message": f"成功删除{deleted_count}个任务明细项"}), 200

        except SQLAlchemyError as e:
            db.session.rollback()
            return jsonify({"success": False, "message": f"数据库操作失败：{str(e)}"}), 500
        except Exception as e:
            return jsonify({"success": False, "message": f"删除任务明细项失败：{str(e)}"}), 500

    @bp.route("/api/task-annotation/<int:task_id>", methods=["GET"])
    def get_task_annotation(task_id):
        page = request.args.get("page", 1, type=int)
        per_page = request.args.get("per_page", 20, type=int)
        try:
            task = AnnotationTask.query.get(task_id)
            if not task:
                return jsonify({"success": False, "message": f"未找到ID为{task_id}的标注任务"}), 404
            task_items_pagination = AnnotationTaskItem.query.filter_by(
                task_id=task_id
            ).paginate(page=page, per_page=per_page, error_out=False)
            task_items: List[AnnotationTaskItem] = task_items_pagination.items

            image_ids = [item.image_id for item in task_items]
            images = Image.query.filter(Image.id.in_(image_ids)).all()

            new_items = []
            for item in task_items:
                image: Image = next((img for img in images if img.id == item.image_id), None)
                new_items.append({
                    "id": item.id,
                    "image_id": item.image_id,
                    "original_filename": image.original_filename,
                    "path": image.path,
                    "width": image.width,
                    "height": image.height,
                    "annotate_status": item.annotate_status,
                })

            task_data = {
                "id": task.id,
                "project_id": task.project_id,
                "start_time": task.start_time.strftime("%Y-%m-%d"),
                "end_time": task.end_time.strftime("%Y-%m-%d"),
                "principal": task.principal,
                "is_submitted": task.is_submitted,
                "progress": "",
                "task_items": new_items,
                "task_items_pagination": {
                    "page": task_items_pagination.page,
                    "total_pages": task_items_pagination.pages,
                    "total_items": task_items_pagination.total,
                },
            }

            return jsonify({"success": True, "data": task_data}), 200

        except SQLAlchemyError as e:
            return jsonify({"success": False, "message": f"数据库操作失败：{str(e)}"}), 500

    @bp.route("/api/task-annotation/submit-multiple", methods=["POST"])
    def sub_task_annotation():
        try:
            data = request.get_json()
            task_ids = data.get("task_ids")
            if not isinstance(task_ids, list):
                return jsonify({"success": False, "message": "task_ids必须是一个列表"}), 400

            for task_id in task_ids:
                task = AnnotationTask.query.get(task_id)
                if not task:
                    db.session.rollback()
                    return jsonify({"success": False, "message": f"未找到ID为{task_id}的标注任务"}), 404
                if task.is_submitted == 1:
                    continue
                task.is_submitted = 1
                task.updated_at = datetime.utcnow()

            db.session.commit()

            return jsonify({"success": True, "message": f"选中的{len(task_ids)}个任务已成功提交"}), 200

        except SQLAlchemyError as e:
            db.session.rollback()
            return jsonify({"success": False, "message": f"数据库操作失败：{str(e)}"}), 500
        except Exception as e:
            return jsonify({"success": False, "message": f"提交任务失败：{str(e)}"}), 500

    @bp.route("/api/task-annotation/<int:project_id>/image-list")
    def task_image_list(project_id):
        project = Project.query.get_or_404(project_id)
        page = request.args.get("page", 1, type=int)
        per_page = request.args.get("per_page", 50, type=int)
        per_page = min(per_page, 100)

        subquery = (
            db.session.query(AnnotationTaskItem.image_id)
            .filter(AnnotationTaskItem.image_id == Image.id)
            .exists()
        )

        images_query = db.session.query(Image).filter(
            and_(
                Image.project_id == project_id,
                Image.dataset_type == "unassigned",
                not_(subquery),
            )
        )

        images_pagination = images_query.paginate(page=page, per_page=per_page, error_out=False)
        images: List[Image] = images_pagination.items

        return render_template(
            "task_image_select.html",
            project=project,
            app_name=app_name,
            pagination=images_pagination,
            images=images,
        )

    @bp.route("/api/task-annotation/<int:project_id>/image/<int:task_id>", methods=["GET"])
    def task_annotate_image(project_id, task_id, image_id=None):
        arg_image_id = request.args.get("image_id", type=int)
        image_id = arg_image_id if arg_image_id else image_id

        project = Project.query.get_or_404(project_id)

        task_image_relations = (
            db.session.query(AnnotationTaskItem, Image)
            .join(Image, AnnotationTaskItem.image_id == Image.id)
            .filter(AnnotationTaskItem.task_id == task_id)
            .order_by(AnnotationTaskItem.created_at.asc())
            .all()
        )

        images = []
        seen_image_ids = set()
        for relation, image in task_image_relations:
            if image.id not in seen_image_ids:
                seen_image_ids.add(image.id)
                image.task_item_id = relation.id
                images.append(image)

        current_image = None
        if image_id:
            current_image = Image.query.get_or_404(image_id)
        else:
            current_image = images[0] if images else None

        return render_template(
            "annotate_task_img.html",
            project=project,
            app_name=app_name,
            images=images,
            current_image=current_image,
            task_id=task_id,
        )
