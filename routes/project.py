from routes import (
    os, shutil, flash, redirect, url_for, render_template, request,
    db, Project, Image, text,
)


def register_routes(bp):
    # 1. 从 .env 中读取 APP_NAME 变量
    app_name = os.getenv("APP_NAME", "")  # 如果没读到，默认为 ""
    # 如果app_name不为空就加上/{app_name}
    if app_name:
        app_name = f"/{app_name}"

    @bp.route("/")
    def index():
        projects = Project.query.order_by(Project.created_at.desc()).all()
        return render_template("index.html", app_name=app_name, projects=projects)

    @bp.route("/project/create", methods=["POST"])
    def create_project():
        name = request.form.get("name")
        description = request.form.get("description")

        if not name:
            flash("项目名称不能为空", "error")
            return redirect(url_for(".index"))

        project = Project(name=name, description=description)
        db.session.add(project)
        db.session.commit()

        flash(f'项目 "{name}" 创建成功', "success")
        return redirect(url_for(".project_detail", project_id=project.id))

    @bp.route("/project/<int:project_id>")
    def project_detail(project_id):
        project = Project.query.get_or_404(project_id)
        # 图片总数
        imgs_count = Image.query.filter_by(project_id=project_id).count()
        # 分页查询
        images_pagination = Image.query.filter_by(project_id=project_id).paginate(
            page=1, per_page=48, error_out=False
        )
        # 查询总标注数
        sql = """
        SELECT i.project_id, COUNT(i.*) AS label_imgs_count
        FROM jiandu_yolo.image i
        WHERE i.project_id = :project_id
        and i.id in (select image_id from jiandu_yolo.annotation group by image_id )
        GROUP BY i.project_id
    """
        result = db.session.execute(text(sql), {"project_id": project_id}).fetchall()

        # 查询标注框数
        sql = """
        SELECT i.project_id, COUNT(a.*) AS annotation_count
        FROM jiandu_yolo.annotation a left join  jiandu_yolo.image i on a.image_id=i.id
        WHERE i.project_id = :project_id
        GROUP BY i.project_id
    """
        annotationresult = db.session.execute(
            text(sql), {"project_id": project_id}
        ).fetchall()

        sql = """
        SELECT i.project_id, COUNT(i.*) AS label_count
        FROM jiandu_yolo.label i
        WHERE i.project_id = :project_id
        GROUP BY i.project_id
    """
        labelresult = db.session.execute(text(sql), {"project_id": project_id}).fetchall()

        return render_template(
            "project_detail.html",
            project=project,
            app_name=app_name,
            label_imgs_count=len(result) > 0
            and result[0]
            or {
                "project_id": project_id,
                "label_imgs_count": 0,
            },
            imgs_count=imgs_count,
            annotation_count=len(annotationresult) > 0
            and annotationresult[0]
            or {
                "project_id": project_id,
                "annotation_count": 0,
            },
            label_count=len(labelresult) > 0
            and labelresult[0]
            or {
                "project_id": project_id,
                "label_count": 0,
            },
            images_pagination=images_pagination,
        )

    @bp.route("/project/<int:project_id>/delete", methods=["POST"])
    def delete_project(project_id):
        project = Project.query.get_or_404(project_id)
        project_name = project.name

        # 删除项目相关的所有文件
        project_path = os.path.join("static/datasets", str(project_id))
        if os.path.exists(project_path):
            shutil.rmtree(project_path)

        # 删除项目记录
        db.session.delete(project)
        db.session.commit()

        flash(f'项目 "{project_name}" 已删除', "success")
        return redirect(url_for(".index"))
