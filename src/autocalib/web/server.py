import errno,hmac,json,secrets,threading
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
import cv2
from ..storage import dumps

class Dashboard:
    def __init__(self,workflow,port=8766):
        self.workflow=workflow;self.token=secrets.token_urlsafe(32);self.owner=None;self.owner_lock=threading.Lock()
        from .results import ResultsCatalog
        flow=getattr(workflow,"flow",workflow)
        self.results=ResultsCatalog(flow.root,flow.cfg,flow.arm) if all(hasattr(flow,k) for k in ("root","cfg","arm")) else None
        owner=self
        class Handler(BaseHTTPRequestHandler):
            def log_message(self,*args):pass
            def reply(self,status,data,kind="application/json",headers=None):
                raw=dumps(data).encode() if kind=="application/json" else data
                self.send_response(status);self.send_header("Content-Type",kind);self.send_header("Content-Length",str(len(raw)))
                self.send_header("Cache-Control","no-store");self.send_header("X-Content-Type-Options","nosniff")
                self.send_header("Content-Security-Policy","default-src 'self'; img-src 'self' blob:; style-src 'self'; script-src 'self'; frame-ancestors 'none'")
                for name,value in (headers or {}).items():self.send_header(name,value)
                self.end_headers()
                try:self.wfile.write(raw)
                except (BrokenPipeError,ConnectionResetError):pass
            def local_request(self):
                host=self.headers.get("Host","")
                if host not in (f"127.0.0.1:{owner.port}",f"localhost:{owner.port}"):raise PermissionError("Host不允许")
                origin=self.headers.get("Origin")
                if origin and origin!="http://"+host:raise PermissionError("Origin不允许")
                site=self.headers.get("Sec-Fetch-Site")
                navigation=(self.command=="GET" and self.path=="/"
                    and self.headers.get("Sec-Fetch-Mode")=="navigate"
                    and self.headers.get("Sec-Fetch-Dest")=="document")
                if site and site not in ("same-origin","none") and not navigation:
                    raise PermissionError("不允许其他网页访问")
            def auth(self):
                self.local_request()
                if not hmac.compare_digest(self.headers.get("Authorization",""),"Bearer "+owner.token):
                    raise PermissionError("连接已失效，请刷新当前页面")
            def do_GET(self):
                try:
                    self.local_request()
                    if self.path in ("/","/app.js","/style.css"):
                        name={"/":"index.html","/app.js":"app.js","/style.css":"style.css"}[self.path]
                        kind={"/":"text/html; charset=utf-8","/app.js":"text/javascript; charset=utf-8","/style.css":"text/css; charset=utf-8"}[self.path]
                        return self.reply(200,(Path(__file__).parent/"static"/name).read_bytes(),kind)
                    if self.path=="/api/session":
                        # A custom header requires a CORS preflight from other origins; no CORS is enabled.
                        if self.headers.get("X-Autocalib-Session")!="1":raise PermissionError("请从标定工作台建立连接")
                        return self.reply(200,{"token":owner.token})
                    self.auth()
                    if self.path=="/api/results":
                        catalog=owner.result_catalog()
                        return self.reply(200,{"arm":catalog.arm if catalog else None,"sessions":catalog.list() if catalog else []})
                    if self.path.startswith("/api/results/") and owner.results:
                        parts=self.path.split("/")
                        if len(parts)!=5 or parts[4]!="handeye.yaml":raise ValueError("下载路径无效")
                        item,raw=owner.result_catalog().read(parts[3])
                        return self.reply(200,raw,"application/yaml; charset=utf-8",
                            {"Content-Disposition":'attachment; filename="'+item["filename"]+'"'})
                    if self.path=="/api/status":
                        result=owner.workflow.status()
                        try:result["gripper"]=owner.workflow.hw.gripper.gripper_state()
                        except Exception as e:result["gripper_error"]=str(e)
                        try:result["gripper_states"]={a:owner.workflow.hw.gripper.gripper_state(a) for a in owner.workflow.cfg["arms"]}
                        except Exception:pass
                        try:result["gripper_capabilities"]=owner.workflow.hw.gripper.gripper_capabilities()
                        except Exception as e:result["gripper_capabilities_error"]=str(e)
                        return self.reply(200,result)
                    if self.path=="/api/image":
                        f=owner.workflow.hw.camera.frame();image,detected=owner.workflow.detector.annotate(f.image)
                        active=getattr(owner.workflow,"flow",owner.workflow)
                        if hasattr(active,"annotate_probes"):
                            image=active.annotate_probes(image,f.image,f.intrinsics)
                        x0,y0,x1,y1=owner.workflow.cfg["capture"]["start_roi"];h,w=image.shape[:2]
                        cv2.rectangle(image,(int(x0*w),int(y0*h)),(int(x1*w),int(y1*h)),(30,30,230),2)
                        ok,jpeg=cv2.imencode(".jpg",image,[cv2.IMWRITE_JPEG_QUALITY,80])
                        if not ok:raise ValueError("图像编码失败")
                        return self.reply(200,jpeg.tobytes(),"image/jpeg")
                    self.reply(404,{"error":"接口不存在"})
                except PermissionError as e:self.reply(401,{"error":str(e)})
                except Exception as e:self.reply(400,{"error":str(e)})
            def do_POST(self):
                try:
                    self.auth()
                    if self.path!="/api/command":return self.reply(404,{"error":"接口不存在"})
                    size=int(self.headers.get("Content-Length","0"))
                    if not 0<size<4096:raise ValueError("请求长度无效")
                    data=json.loads(self.rfile.read(size));client=data.get("client")
                    if not isinstance(client,str) or not 10<=len(client)<=80:raise ValueError("客户端身份无效")
                    command=data.get("command")
                    with owner.owner_lock:
                        if owner.owner is None:owner.owner=client
                        # A reopened/observer page may always request an explicit stop.
                        if owner.owner!=client and command!="stop":raise ValueError("控制权属于另一个页面，请使用原页面")
                    # "heartbeat" is a harmless compatibility response for an already-open old page.
                    if command in ("claim","heartbeat"):pass
                    else:owner.workflow.submit(command,**data.get("args",{}))
                    self.reply(200,{"ok":True})
                except PermissionError as e:self.reply(401,{"error":str(e)})
                except Exception as e:self.reply(400,{"error":str(e)})
        try:self.http=ThreadingHTTPServer(("127.0.0.1",port),Handler)
        except OSError as e:
            if e.errno==errno.EADDRINUSE:
                raise RuntimeError(f"端口 {port} 已被占用，请先退出占用该端口的程序后重试；不会自动更换端口") from e
            raise
        self.http.daemon_threads=True
        self.port=self.http.server_address[1]
    def result_catalog(self):
        flow=getattr(self.workflow,"flow",self.workflow)
        if hasattr(flow,"arm") and hasattr(flow,"root"):
            if self.results is None or self.results.arm!=flow.arm:
                from .results import ResultsCatalog
                self.results=ResultsCatalog(flow.root,flow.cfg,flow.arm)
        return self.results
    @property
    def url(self):return f"http://127.0.0.1:{self.port}/"
    def serve(self):
        done=threading.Event()
        def watch_exit():
            while not done.wait(.1):
                if self.workflow.exit_ready.is_set():
                    self.http.shutdown()
                    return
        watcher=None
        if hasattr(self.workflow,"exit_ready"):
            watcher=threading.Thread(target=watch_exit,daemon=True);watcher.start()
        try:self.http.serve_forever(poll_interval=.2)
        finally:
            done.set()
            if watcher:watcher.join(timeout=2)

    def close(self):self.http.server_close()
