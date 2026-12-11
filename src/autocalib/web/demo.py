"""Read-only preview from selected real observations. Imports no ROS or driver."""
import json,secrets,hmac
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import yaml

ROOT=Path(__file__).resolve().parent
ASSETS=ROOT.parent/"resources"/"demo"
STAGES={"mount":(0,0,"MANUAL"),"training":(18,0,"RUNNING"),"validation":(30,5,"RUNNING"),"complete":(30,10,"DONE")}

def preview_state(stage):
    summary=json.loads((ASSETS/"recording.json").read_text())["result"]
    train,val,state=STAGES[stage]
    title="装夹界面示意 · 背景为首个实机采样图像" if stage=="mount" else "真实实机记录回放 · 不连接机器人"
    result=summary if stage=="complete" else None
    return {"state":state,"arm":"right","busy":False,"dry_run":True,"demo":True,
        "preview_label":title,"message":title+"；采样计数和完成指标来自已保存会话。",
        "mode":"eye_to_hand","mode_label":"眼在手外","camera_label":"头部相机",
        "camera_frame":"head_camera_color_optical_frame","reference_frame":"head_pitch_link",
        "board_label":"DFOptix Q12-150-10 · 11×8 内角点 · 10 mm","board_family":"checkerboard",
        "training":train,"training_target":30,"validation":val,"validation_target":10,
        "session":None if stage=="mount" else "recorded-preview/right/20261211_123142_618613666",
        "result":result,"task":"handeye","task_generation":list(STAGES).index(stage),
        "can_switch":False,"can_gripper":False,"can_confirm_mount":False,"can_jog":False,
        "mount_confirmed":stage!="mount","geometry_ready":True,"gripper_default_force_n":80,
        "gripper":{"width":.02024,"moving":False,"grasped":True},
        "gripper_capabilities":{"min_force":15,"max_force":90,"default_force_n":80},
        "setup_instructions":"记录回放仅用于界面预览；实际操作须先装夹确认，再人工点击自动采集。",
        "controller_occupation":{"external":[]},"speed_scale":1.0}

def make_server(port=8772):
    token=secrets.token_urlsafe(32)
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def reply(self,status,data,kind="application/json",headers=None):
            blob=json.dumps(data,ensure_ascii=False).encode() if kind=="application/json" else data
            self.send_response(status);self.send_header("Content-Type",kind)
            self.send_header("Content-Length",str(len(blob)));self.send_header("Cache-Control","no-store")
            self.send_header("X-Content-Type-Options","nosniff")
            self.send_header("Content-Security-Policy","default-src 'self'; img-src 'self' blob:; style-src 'self'; script-src 'self'; frame-ancestors 'none'")
            for k,v in (headers or {}).items():self.send_header(k,v)
            self.end_headers()
            try:self.wfile.write(blob)
            except (BrokenPipeError,ConnectionResetError):pass
        def local(self):
            host=self.headers.get("Host","")
            if host not in (f"127.0.0.1:{self.server.server_port}",f"localhost:{self.server.server_port}"):raise PermissionError("Host不允许")
            if self.headers.get("Origin") not in (None,"http://"+host):raise PermissionError("Origin不允许")
            if self.headers.get("Sec-Fetch-Site") not in (None,"same-origin","none"):raise PermissionError("跨站请求不允许")
        def do_GET(self):
            try:
                self.local()
                if self.path in ("/","/app.js","/style.css"):
                    name={"/":"index.html","/app.js":"app.js","/style.css":"style.css"}[self.path]
                    kind={"/":"text/html; charset=utf-8","/app.js":"text/javascript; charset=utf-8","/style.css":"text/css; charset=utf-8"}[self.path]
                    return self.reply(200,(ROOT/"static"/name).read_bytes(),kind)
                if self.path=="/api/session":
                    if self.headers.get("X-Autocalib-Session")!="1":raise PermissionError("需要工作台会话")
                    return self.reply(200,{"token":token,"read_only":True})
                if not hmac.compare_digest(self.headers.get("Authorization",""),"Bearer "+token):raise PermissionError("连接无效")
                stage=self.headers.get("X-Autocalib-Preview-Stage","complete")
                if stage not in STAGES:raise ValueError("预览阶段无效")
                if self.path=="/api/status":return self.reply(200,preview_state(stage))
                if self.path=="/api/image":return self.reply(200,(ASSETS/(stage+".png")).read_bytes(),"image/png")
                identity="20261211_123142_618613666"
                result=preview_state("complete")["result"]
                if self.path=="/api/results":
                    return self.reply(200,{"arm":"right","sessions":[{"id":identity,"filename":"recorded-preview-metrics-only.yaml","result":result}]})
                if self.path==f"/api/results/{identity}/handeye.yaml":
                    raw=yaml.safe_dump(result,allow_unicode=True,sort_keys=False).encode()
                    return self.reply(200,raw,"application/yaml; charset=utf-8",{"Content-Disposition":'attachment; filename="recorded-preview-metrics-only.yaml"'})
                self.reply(404,{"error":"接口不存在"})
            except PermissionError as e:self.reply(401,{"error":str(e)})
            except Exception as e:self.reply(400,{"error":str(e)})
        def do_POST(self):
            self.reply(403,{"error":"记录回放不提供机器人控制接口"})
    server=ThreadingHTTPServer(("127.0.0.1",port),Handler);server.daemon_threads=True
    return server

def serve_demo(port=8772):
    server=make_server(port)
    print(f"真实记录只读回放：http://127.0.0.1:{server.server_port}/",flush=True)
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:server.server_close()
