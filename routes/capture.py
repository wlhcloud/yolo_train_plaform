from routes import (
    os,render_template, request, jsonify, Project,
    camera_service, video_service,
)


def register_routes(bp):
    app_name = os.getenv("APP_NAME", "")  # 如果没读到，默认为 ""
    # 如果app_name不为空就加上/{app_name}
    if app_name:
        app_name = f"/{app_name}"

    @bp.route("/project/<int:project_id>/video/capture")
    def video_capture(project_id):
        project = Project.query.get_or_404(project_id)
        return render_template("video_capture.html", app_name=app_name, project=project)

    @bp.route("/project/<int:project_id>/rtsp")
    def rtsp_capture(project_id):
        project = Project.query.get_or_404(project_id)
        return render_template("rtsp_capture.html", app_name=app_name, project=project)

    @bp.route("/api/project/<int:project_id>/rtsp/start", methods=["POST"])
    def api_start_rtsp_capture(project_id):
        try:
            Project.query.get_or_404(project_id)
            data = request.get_json()
            rtsp_url = data.get("rtsp_url")
            interval = data.get("interval", 5)
            max_count = data.get("max_count", 10)
            result = camera_service.start_rtsp_capture(project_id, rtsp_url, interval, max_count)
            return jsonify(result)
        except Exception as e:
            return jsonify({"success": False, "message": str(e)})

    @bp.route("/api/project/<int:project_id>/rtsp/manual_capture")
    def api_rtsp_manual_capture(project_id):
        try:
            Project.query.get_or_404(project_id)
            data = request.get_json()
            screenshot_url = data.get("screenshot_url")
            result = camera_service.save_rtsp_manual_capture(project_id, screenshot_url)
            return jsonify(result)
        except Exception as e:
            return jsonify({"success": False, "message": str(e)})

    @bp.route("/api/project/<int:project_id>/rtsp/preview", methods=["POST"])
    def api_preview_rtsp(project_id):
        try:
            Project.query.get_or_404(project_id)
            data = request.get_json()
            rtsp_url = data.get("rtsp_url")
            result = camera_service.preview_rtsp_stream(project_id, rtsp_url)
            return jsonify(result)
        except Exception as e:
            return jsonify({"success": False, "message": str(e)})

    @bp.route("/api/project/<int:project_id>/rtsp/stop", methods=["POST"])
    def api_stop_rtsp_capture(project_id):
        result = camera_service.stop_rtsp_capture(project_id)
        return jsonify(result)

    @bp.route("/api/project/<int:project_id>/rtsp/stop_preview", methods=["POST"])
    def api_stop_rtsp_preview(project_id):
        result = camera_service.stop_rtsp_preview(project_id)
        return jsonify(result)

    @bp.route("/api/project/<int:project_id>/rtsp/status")
    def api_rtsp_status(project_id):
        result = camera_service.get_rtsp_status(project_id)
        return jsonify(result)

    @bp.route("/api/project/<int:project_id>/rtsp/preview_status")
    def api_rtsp_preview_status(project_id):
        result = camera_service.get_rtsp_preview_status(project_id)
        return jsonify(result)

    @bp.route("/api/project/<int:project_id>/video/start_auto_capture", methods=["POST"])
    def api_start_video_capture(project_id):
        try:
            Project.query.get_or_404(project_id)
            video_file = request.files.get("video")
            if not video_file or video_file.filename == "":
                return jsonify({"success": False, "message": "请上传有效的视频文件"}), 400
            video_file_content = video_file.read()
            if not video_file_content:
                return jsonify({"success": False, "message": "上传的视频文件为空"}), 400
            try:
                interval = int(request.form.get("interval", 5))
                max_count = int(request.form.get("max_count", 10))
            except ValueError:
                return jsonify({"success": False, "message": "截图间隔和最大数量必须为整数"}), 400

            start_time = request.form.get("start_time", None)
            if start_time is not None:
                try:
                    start_time = float(start_time)
                    if start_time < 0:
                        return jsonify({"success": False, "message": "开始时间必须大于等于0"}), 400
                except ValueError:
                    return jsonify({"success": False, "message": "开始时间必须为数字"}), 400
            else:
                start_time = 0.04
            end_time = request.form.get("end_time", None)
            if end_time is not None:
                try:
                    end_time = float(end_time)
                    if end_time <= 0:
                        return jsonify({"success": False, "message": "结束时间必须大于0"}), 400
                except ValueError:
                    return jsonify({"success": False, "message": "结束时间必须为数字"}), 400
            else:
                end_time = None

            result = video_service.start_video_capture(
                project_id=project_id,
                video_file_content=video_file_content,
                interval=interval,
                max_count=max_count,
                start_time=start_time,
                end_time=end_time,
            )
            return jsonify(result)
        except Exception as e:
            return jsonify({"success": False, "message": str(e)}), 500

    @bp.route("/api/project/<int:project_id>/video/manual_capture", methods=["POST"])
    def api_manual_video_capture(project_id):
        try:
            Project.query.get_or_404(project_id)
            video_file = request.files.get("video")
            if not video_file or video_file.filename == "":
                return jsonify({"success": False, "message": "请上传有效的视频文件"}), 400
            video_file_content = video_file.read()
            if not video_file_content:
                return jsonify({"success": False, "message": "上传的视频文件为空"}), 400
            video_current_time = float(request.form.get("video_current_time", 0))
            if video_current_time <= 0:
                return jsonify({"success": False, "message": "视频当前时间必须大于0"}), 400
            result = video_service.get_video_time_capture(
                project_id=project_id,
                video_file_content=video_file_content,
                video_current_time=video_current_time,
            )
            return jsonify(result)
        except Exception as e:
            return jsonify({"success": False, "message": str(e)}), 500

    @bp.route("/api/project/<int:project_id>/video/stop", methods=["POST"])
    def api_stop_video_capture(project_id):
        result = video_service.stop_video_capture(project_id)
        return jsonify(result)

    @bp.route("/api/project/<int:project_id>/video/status")
    def api_video_status(project_id):
        result = video_service.get_video_status(project_id)
        return jsonify(result)

    @bp.route("/api/onvif/discover")
    def api_discover_onvif_devices():
        result = camera_service.discover_onvif_devices()
        return jsonify(result)

    @bp.route("/api/onvif/<device_ip>/<device_port>/profiles", methods=["POST"])
    def api_get_onvif_profiles(device_ip, device_port):
        try:
            data = request.get_json()
            username = data.get("username")
            password = data.get("password")
            if not username or not password:
                return jsonify({"success": False, "message": "用户名和密码不能为空"})
            result = camera_service.get_onvif_profiles(device_ip, device_port, username, password)
            return jsonify(result)
        except Exception as e:
            return jsonify({"success": False, "message": str(e)})

    @bp.route("/api/project/<int:project_id>/onvif/start", methods=["POST"])
    def api_start_onvif_capture(project_id):
        try:
            Project.query.get_or_404(project_id)
            data = request.get_json()
            result = camera_service.start_onvif_capture(
                project_id,
                data.get("device_ip"),
                data.get("device_port"),
                data.get("username"),
                data.get("password"),
                data.get("profile_token"),
                data.get("interval", 5),
                data.get("max_count", 10),
            )
            return jsonify(result)
        except Exception as e:
            return jsonify({"success": False, "message": str(e)})

    @bp.route("/api/project/<int:project_id>/onvif/stop", methods=["POST"])
    def api_stop_onvif_capture(project_id):
        try:
            data = request.get_json()
            profile_token = data.get("profile_token")
            if not profile_token:
                return jsonify({"success": False, "message": "配置文件token不能为空"})
            result = camera_service.stop_onvif_capture(project_id, profile_token)
            return jsonify(result)
        except Exception as e:
            return jsonify({"success": False, "message": str(e)})

    @bp.route("/api/project/<int:project_id>/onvif/status", methods=["POST"])
    def api_onvif_status(project_id):
        try:
            data = request.get_json()
            profile_token = data.get("profile_token")
            if not profile_token:
                return jsonify({"success": False, "message": "配置文件token不能为空"})
            result = camera_service.get_onvif_status(project_id, profile_token)
            return jsonify(result)
        except Exception as e:
            return jsonify({"success": False, "message": str(e)})
