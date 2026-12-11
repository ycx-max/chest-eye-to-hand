"""Read-only on-robot smoke. Starts dry-run UI, verifies HTTP/JPEG and exits."""
import argparse,json,re,subprocess,time,urllib.request,urllib.error
from pathlib import Path
parser=argparse.ArgumentParser();parser.add_argument("--arm",choices=["left","right"],default="left");args=parser.parse_args()
root=Path(__file__).resolve().parents[1]
log=root/"diagnostics"/("web_smoke_eye_in_hand_"+args.arm+".log")
with log.open("w") as output:
 proc=subprocess.Popen(["bash","run.sh","auto","--arm",args.arm,"--dry-run"],cwd=root,stdout=output,stderr=subprocess.STDOUT)
 try:
  end=time.monotonic()+18;match=None
  while time.monotonic()<end:
   match=re.search(r"网页：(http://127.0.0.1:8766/)[ \t]*$",log.read_text(),re.MULTILINE)
   if match:break
   if proc.poll() is not None:raise RuntimeError("UI exited before ready: "+log.read_text())
   time.sleep(.1)
  if not match:raise RuntimeError("UI did not print a URL")
  url=match.group(1);base=url.rstrip("/")
  bootstrap=urllib.request.Request(base+"/api/session",headers={"X-Autocalib-Session":"1","Sec-Fetch-Site":"same-origin"})
  with urllib.request.urlopen(bootstrap,timeout=5) as response:
   assert response.status==200 and response.headers.get("Cache-Control")=="no-store"
   token=json.loads(response.read())["token"]
  def request(path,data=None):
   req=urllib.request.Request(base+path,data=json.dumps(data).encode() if data else None,
     headers={"Authorization":"Bearer "+token,"Content-Type":"application/json"})
   with urllib.request.urlopen(req,timeout=5) as response:return response.status,response.read(),response.headers.get("Content-Type")
  status,body,_=request("/api/status");state=json.loads(body)
  assert status==200 and state["dry_run"] and not state["busy"]
  assert state["mode"]=="eye_in_hand" and state["camera_frame"]==args.arm+"_wrist_camera_color_optical_frame"
  assert not state["requires_held_board"]
  assert state["browser_heartbeat_required"] is False
  assert state["speed_scale"]==2.25 and state["planning_joint_range"]=="hardware_limits"
  assert state["board_family"]=="aprilgrid" and "55 mm" in state["board_label"]
  status,jpeg,kind=request("/api/image")
  assert status==200 and kind=="image/jpeg" and jpeg[:2]==b"\xff\xd8"
  request("/api/command",{"client":"live-smoke-check","command":"claim"})
  try:
   request("/api/command",{"client":"live-smoke-check","command":"start"})
   raise AssertionError("dry-run allowed a start")
  except urllib.error.HTTPError as error:
   assert error.code==400 and "无运动模式" in error.read().decode()
  result={"speed_scale":state["speed_scale"],"planning_joint_range":state["planning_joint_range"],"browser_heartbeat_required":False,"board_family":state["board_family"],"board_label":state["board_label"],"url":url,"session_bootstrap_http":200,"mode":"eye_in_hand","arm":args.arm,"camera_frame":state["camera_frame"],"status_http":200,"jpeg_bytes":len(jpeg),"dry_run_start_blocked":True,"robot_motion_sent":False}
  (root/"diagnostics"/("web_smoke_eye_in_hand_"+args.arm+".json")).write_text(json.dumps(result,indent=2))
  print(json.dumps(result))
 finally:
  proc.terminate()
  try:proc.wait(timeout=8)
  except subprocess.TimeoutExpired:proc.kill();proc.wait()
