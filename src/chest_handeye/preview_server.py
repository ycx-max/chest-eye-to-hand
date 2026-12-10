"""Loopback-only observation page. No action endpoint."""
import json
import threading
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from .preview import PreviewCache
from .vision import Board

PAGE='''<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>胸部相机 · 眼在手外标定</title><link rel="stylesheet" href="/style.css">
<main><h1>胸部相机 · 左臂眼在手外标定</h1><p>只读预览。自动采集由终端中的 handeye plan / run 启动。</p>
<img id="camera" alt="等待胸部相机"><pre id="status">连接中…</pre>
<p>完整标定板应清晰入画；每个姿态停稳后采集7帧，只计为一个姿态。</p></main><script src="/app.js"></script></html>'''
JS='''const image=document.querySelector('#camera'), state=document.querySelector('#status');
async function refresh(){try{const r=await fetch('/status',{cache:'no-store'});state.textContent=JSON.stringify(await r.json(),null,2);}catch(e){state.textContent=String(e);}}
function frame(){image.src='/image.jpg?t='+Date.now();}
image.onload=()=>setTimeout(frame,100);image.onerror=()=>setTimeout(frame,500);frame();refresh();setInterval(refresh,1000);'''
CSS='body{background:#111a24;color:#e4edf4;font:16px system-ui;margin:0}main{max-width:1000px;margin:32px auto;padding:0 24px}h1{font-size:26px}p{color:#aebfcc}img{width:100%;border:1px solid #405366;border-radius:8px;min-height:240px}pre{overflow:auto;background:#1b2938;padding:16px;border-radius:8px}'

def serve(robot,config,port=8770):
    detector=Board(config['board'])
    preview=PreviewCache(robot.frame,detector.preview,robot.frame_age,fps=15.)
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def do_POST(self):
            self.send_error(405,'Read-only preview')
        def do_GET(self):
            try:
                host=self.headers.get('Host')
                if host not in ('127.0.0.1:'+str(port),'localhost:'+str(port)):
                    raise ValueError('Host mismatch; forward the same local port')
                if self.headers.get('Origin') not in (None,'http://'+host):
                    raise ValueError('Origin mismatch')
                if self.headers.get('Sec-Fetch-Site')=='cross-site' and self.path!='/':
                    raise ValueError('Cross-site request rejected')
                path=self.path.split('?',1)[0]
                if path=='/':body,kind=PAGE.encode(),'text/html; charset=utf-8'
                elif path=='/app.js':body,kind=JS.encode(),'text/javascript'
                elif path=='/style.css':body,kind=CSS.encode(),'text/css'
                elif path=='/image.jpg':body,_=preview.get();kind='image/jpeg'
                elif path=='/status':
                    state=robot.snapshot();_,camera,_=robot.frame()
                    body=json.dumps({'mode':'read_only','arm':'left','camera':camera['frame'],
                        'joint_positions_rad':{n:state['positions'][n] for n in robot.names('left')},
                        'gripper':robot.gripper('left')},ensure_ascii=False).encode()
                    kind='application/json'
                else:self.send_error(404);return
                self.send_response(200);self.send_header('Content-Type',kind)
                self.send_header('Cache-Control','no-store');self.send_header('Content-Length',str(len(body)))
                self.send_header('Content-Security-Policy',"default-src 'self'; img-src 'self'; frame-ancestors 'none'")
                self.end_headers();self.wfile.write(body)
            except (BrokenPipeError,ConnectionResetError):pass
            except Exception as error:
                self.send_error(400,str(error))
    server=ThreadingHTTPServer(('127.0.0.1',port),Handler)
    print('Read-only preview: http://127.0.0.1:'+str(port)+'/',flush=True)
    try:server.serve_forever(poll_interval=.2)
    finally:preview.close();server.server_close()
