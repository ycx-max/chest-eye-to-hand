import json,threading,urllib.request,urllib.error
from contextlib import contextmanager
from types import SimpleNamespace
import numpy as np
import pytest
from autocalib.web.server import Dashboard

class Fake:
    def __init__(self):self.calls=[];self.hw=SimpleNamespace(gripper=SimpleNamespace(gripper_state=lambda:{"grasped":np.bool_(False)}))
    def status(self):return {"state":"MANUAL","ready":np.bool_(True)}
    def submit(self,c,**args):self.calls.append(c)

@contextmanager
def running(port=0):
    server=Dashboard(Fake(),port)
    thread=threading.Thread(target=server.serve,daemon=True);thread.start()
    try:yield server
    finally:server.http.shutdown();server.close();thread.join()

def request(server,path,body=None,headers=None):
    headers=dict(headers or {})
    if body is not None:headers["Content-Type"]="application/json"
    req=urllib.request.Request(server.url.rstrip("/")+path,
        data=json.dumps(body).encode() if body is not None else None,headers=headers)
    try:
        response=urllib.request.urlopen(req,timeout=2)
    except urllib.error.HTTPError as error:response=error
    with response:
        data=response.read()
        if response.headers.get_content_type()=="application/json":data=json.loads(data)
        return response.status,data,response.headers

def session(server):
    code,data,headers=request(server,"/api/session",headers={"X-Autocalib-Session":"1","Sec-Fetch-Site":"same-origin"})
    assert code==200 and headers["Cache-Control"]=="no-store"
    assert "Access-Control-Allow-Origin" not in headers
    return data["token"]

def test_http_auth_owner_and_numpy_status():
    with running() as server:
        assert request(server,"/api/status")[0]==401
        token=session(server)
        assert not server.workflow.calls and server.owner is None
        headers={"Authorization":"Bearer "+token}
        assert request(server,"/api/status",headers=headers)[1]["ready"] is True
        assert request(server,"/api/command",{"client":"first-client-1","command":"claim"},headers)[0]==200
        assert request(server,"/api/command",{"client":"second-client2","command":"start"},headers)[0]==400
        assert server.workflow.calls==[]
        assert request(server,"/api/command",{"client":"first-client-1","command":"heartbeat"},headers)[0]==200
        assert server.workflow.calls==[]
        assert request(server,"/api/command",{"client":"second-client2","command":"stop"},headers)[0]==200
        assert server.workflow.calls==["stop"]

@pytest.mark.parametrize("headers",[
    {},
    {"X-Autocalib-Session":"1","Host":"attacker.invalid"},
    {"X-Autocalib-Session":"1","Origin":"https://attacker.invalid"},
    {"X-Autocalib-Session":"1","Sec-Fetch-Site":"cross-site"},
    {"X-Autocalib-Session":"1","Sec-Fetch-Site":"same-site"},
])
def test_session_rejects_foreign_or_plain_requests(headers):
    with running() as server:
        code,data,_=request(server,"/api/session",headers=headers)
        assert code==401 and "token" not in data
        assert server.owner is None and not server.workflow.calls

def test_url_survives_restart_but_old_token_does_not():
    with running() as first:
        port=first.port;url=first.url;old_token=session(first)
        assert url==f"http://127.0.0.1:{port}/"
        code,page,headers=request(first,"/")
        assert code==200 and b"/app.js" in page
        assert old_token.encode() not in page
        assert headers["Cache-Control"]=="no-store"
    with running(port) as second:
        assert second.url==url
        assert request(second,"/api/status",headers={"Authorization":"Bearer "+old_token})[0]==401
        new_token=session(second)
        assert new_token!=old_token
        assert request(second,"/api/status",headers={"Authorization":"Bearer "+new_token})[0]==200

def test_port_conflict_never_falls_back():
    with running() as first:
        with pytest.raises(RuntimeError,match=f"端口 {first.port} 已被占用"):
            Dashboard(Fake(),first.port)

def test_static_page_also_rejects_foreign_host():
    with running() as server:
        assert request(server,"/",headers={"Host":"attacker.invalid"})[0]==401


def test_external_link_can_open_page_but_not_access_api_or_embed():
    with running() as server:
        headers={"Sec-Fetch-Site":"cross-site","Sec-Fetch-Mode":"navigate","Sec-Fetch-Dest":"document"}
        assert request(server,"/",headers=headers)[0]==200
        headers["X-Autocalib-Session"]="1"
        assert request(server,"/api/session",headers=headers)[0]==401
        headers["Sec-Fetch-Dest"]="iframe"
        assert request(server,"/",headers=headers)[0]==401
