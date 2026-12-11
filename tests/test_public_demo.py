"""The distributable preview cannot construct a driver or send an action."""
import json
import threading
import urllib.request
import urllib.error
import pytest
from autocalib.web.demo import make_server

@pytest.fixture
def preview():
    server=make_server(0)
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    url=f"http://127.0.0.1:{server.server_port}"
    request=urllib.request.Request(url+"/api/session",headers={"X-Autocalib-Session":"1"})
    with urllib.request.urlopen(request) as response:
        session=json.load(response)
    assert session["read_only"] is True
    yield url,{"Authorization":"Bearer "+session["token"]}
    server.shutdown();server.server_close();thread.join()

def test_preview_status_uses_recorded_metrics_and_omits_extrinsics(preview):
    url,headers=preview
    request=urllib.request.Request(url+"/api/status",headers=headers)
    with urllib.request.urlopen(request) as response:data=json.load(response)
    assert data["demo"] and data["dry_run"]
    assert data["training"]==30 and data["validation"]==10
    assert data["result"]["validation"]["translation_rms_mm"]==pytest.approx(3.3367845327322563)
    assert not any(key.startswith("T_") for key in data["result"])

def test_preview_rejects_post_and_unauthenticated_read(preview):
    url,headers=preview
    for request in (
        urllib.request.Request(url+"/api/command",data=b'{"command":"start"}',headers=headers),
        urllib.request.Request(url+"/api/status"),
    ):
        with pytest.raises(urllib.error.HTTPError) as error:urllib.request.urlopen(request)
        assert error.value.code in (401,403)

def test_preview_serves_original_selected_image_and_labels_illustrative_mount(preview):
    url,headers=preview;headers={**headers,"X-Autocalib-Preview-Stage":"mount"}
    with urllib.request.urlopen(urllib.request.Request(url+"/api/status",headers=headers)) as response:
        data=json.load(response)
    assert "示意" in data["preview_label"] and data["session"] is None
    with urllib.request.urlopen(urllib.request.Request(url+"/api/image",headers=headers)) as response:
        assert response.headers["Content-Type"]=="image/png"
        assert response.read(8)==b"\x89PNG\r\n\x1a\n"
