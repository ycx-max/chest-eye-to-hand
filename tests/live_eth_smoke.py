"""Explicitly read-only robot preview check. Never passes --execute."""
import json, subprocess, time, urllib.request, urllib.error
from pathlib import Path
root=Path(__file__).resolve().parents[1]
def request(path,token=None,body=None):
    headers={"X-Autocalib-Session":"1"}
    if token:headers["Authorization"]="Bearer "+token
    if body is not None:headers["Content-Type"]="application/json"
    req=urllib.request.Request("http://127.0.0.1:8772"+path,
        data=None if body is None else json.dumps(body).encode(),headers=headers)
    with urllib.request.urlopen(req,timeout=10) as response:return response.read()
log=root/"diagnostics"/"live_preview.log";log.parent.mkdir(exist_ok=True)
with log.open("w") as output:
    process=subprocess.Popen(["bash","run.sh","auto","--dry-run","--duration","35"],
        cwd=root,stdout=output,stderr=subprocess.STDOUT)
    try:
        session=None
        for _ in range(180):
            if process.poll() is not None:raise RuntimeError(log.read_text())
            try:session=json.loads(request("/api/session"));break
            except (OSError,ValueError):time.sleep(.2)
        if session is None:raise RuntimeError("只读网页未启动："+log.read_text())
        token=session["token"]
        status=json.loads(request("/api/status",token))
        assert status["dry_run"] and status["mode"]=="eye_to_hand"
        assert status["arm"]=="right" and status["camera_frame"]=="head_camera_color_optical_frame"
        assert status["reference_frame"]=="head_pitch_link"
        jpeg=request("/api/image",token)
        assert jpeg[:2]==b"\xff\xd8"
        try:
            request("/api/command",token,{"client":"readonly-smoke-check","command":"start","args":{}})
        except urllib.error.HTTPError as error:
            assert error.code==400
        else:raise AssertionError("dry-run accepted start")
        report={"robot":"example_robot","mode":status["mode"],"camera":status["camera_frame"],
            "arm":status["arm"],"reference":status["reference_frame"],"jpeg_bytes":len(jpeg),
            "status_http":200,"dry_run_start_rejected":True,"motion_sent":False}
        (root/"diagnostics"/"live_preview.json").write_text(json.dumps(report,indent=2))
        print(json.dumps(report,ensure_ascii=False))
    finally:
        process.terminate()
        process.wait(timeout=25)
