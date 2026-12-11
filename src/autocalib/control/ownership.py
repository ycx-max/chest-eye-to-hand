import fcntl
import json
import os
import time
from pathlib import Path

def runtime_paths(ros_domain_id):
    """One local user/host/ROS-domain lock and receipts across checkout/data roots."""
    import hashlib,socket,tempfile
    domain=int(ros_domain_id)
    if not 0<=domain<=232:raise ValueError("ROS_DOMAIN_ID超出支持范围")
    identity=hashlib.sha256((socket.gethostname()+":"+str(domain)).encode()).hexdigest()[:20]
    root=Path(tempfile.gettempdir())/("autocalib-"+str(os.getuid())+"-"+identity)
    return {"lock":root/"robot.lock","motion":root/"unresolved_motion.json",
            "gripper":root/"unresolved_gripper.json"}

class RobotLease:
    def __init__(self, path, arm):
        path=Path(path)
        path.parent.mkdir(parents=True,exist_ok=True)
        self.file=path.open("a+")
        try:
            fcntl.flock(self.file,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            self.file.seek(0)
            owner=self.file.read(1000).strip()
            self.file.close()
            raise RuntimeError("已有标定进程占用机器人，请先结束原进程。"+(" 占用信息："+owner if owner else ""))
        self.file.seek(0);self.file.truncate()
        self.file.write(json.dumps({"pid":os.getpid(),"arm":arm,"started":time.strftime("%Y-%m-%d %H:%M:%S")}))
        self.file.flush()
    def close(self):
        self.file.close()
