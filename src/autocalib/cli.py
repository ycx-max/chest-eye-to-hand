import argparse,fcntl,json,signal,sys,time,os,re,tempfile
from pathlib import Path
import yaml
from .storage import atomic,dumps,digest
from .factory import create,resolve_config
from .calibration.modes import create_mode
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
RESOURCES=Path(__file__).resolve().parent/"resources"
def asset_path(value,relative_to=None):
    p=Path(value).expanduser()
    if p.is_absolute():return p
    candidates=([Path(relative_to)/p] if relative_to else [])+[Path.cwd()/p,ROOT/p,RESOURCES/p]
    return next((x for x in candidates if x.exists()),candidates[-1])
def load_config(path,arm="left",mode=None,board=None):
    p=asset_path(path)
    c=yaml.safe_load(p.read_text())
    tool_path=c.pop("tool_file",None)
    if tool_path:
        tool_path=asset_path(tool_path,p.parent)
        c["tool"]=yaml.safe_load(tool_path.read_text())
    default_board=c.pop("board_file")
    board_path=board or default_board
    if board_path in ("charuco","aprilgrid"):board_path="config/boards/"+board_path+".yaml"
    board_path=asset_path(board_path,p.parent)
    c["board"]=yaml.safe_load(board_path.read_text())
    from .vision.board import Board
    Board(c["board"], c["capture"])  # Reject invalid metric/layout settings before connecting hardware.
    if c["calibration"]["training_samples"]<12 or c["calibration"]["validation_samples"]<10:raise ValueError("训练至少12，独立验证至少10")
    resolved=resolve_config(c,arm,mode)
    if resolved["calibration"]["mode"]=="eye_to_hand":
        from .factory import arm_config
        resolved=arm_config(resolved,arm)
    return resolved

def doctor(hw,cfg,arm):
    from .planning.scene import CollisionScene
    checks={};blocking=[]
    def check(name,action):
        try:checks[name]={"ok":True,"detail":action()}
        except Exception as e:checks[name]={"ok":False,"error":str(e)};blocking.append(name)
    check("feedback",lambda:{"joints":len(hw.state.snapshot().positions)})
    check("camera",lambda:hw.camera.frame().intrinsics)
    check("controller",lambda:{"ready":bool(hw.motion.ready()),"capabilities":hw.motion.capabilities})
    check("gripper",hw.gripper.gripper_state)
    a=cfg["arms"][arm]
    mode=create_mode(cfg["calibration"]["mode"])
    check("frames",lambda:{"T_reference_ee":hw.model.fk(hw.state.snapshot().positions,a["end_effector_frame"],a["reference_frame"]),
        "T_ee_camera_nominal":hw.model.fk(hw.state.snapshot().positions,cfg["camera"]["frame"],mode.camera_parent(a))})
    def scene():
        s=CollisionScene(hw.model,a["joints"],cfg["collision"],hw.resolve_mesh)
        return {"links":len(s.entries),"checked_pairs":len(s.pairs),**s.check(hw.state.snapshot().positions)}
    check("self_collision",scene)
    def joint_limits():
        lo,hi=hw.model.bounds(a["joints"],cfg["motion"]["joint_margin_rad"])
        q=np.array([hw.state.snapshot().positions[n] for n in a["joints"]])
        margins=np.minimum(q-lo,hi-q)
        i=int(np.argmin(margins))
        if margins[i]<0:raise ValueError(f"第 {i+1} 关节进入限位保护范围："+a["joints"][i])
        return {"nearest_joint":i+1,"remaining_margin_deg":float(np.degrees(margins[i]))}
    check("joint_limits",joint_limits)
    if mode.requires_held_board and not cfg["tool"]["geometry_confirmed"]:blocking.append("board_geometry_not_confirmed")
    return {"robot":cfg["id"],"arm":arm,"mode":mode.name,"camera":cfg["camera_key"],"motion_sent":False,"checks":checks,"automatic_ready":not blocking,"blocking":blocking,
        "note":"只读本体检查；标定板识别、装夹确认和完整路径在启动时检查；automatic_ready不代表允许立即运动"}

def main():
    parser=argparse.ArgumentParser(description="独立自动眼在手外标定：头部/胸部固定相机＋左/右臂；默认只读")
    parser.add_argument("command",choices=["doctor","auto","ui","solve","test","simulate","demo"])
    parser.add_argument("session",nargs="?")
    parser.add_argument("--robot","--robot-config",default="config/robots/example_head.yaml")
    parser.add_argument("--board",help="标定板配置YAML")
    parser.add_argument("--arm",choices=["left","right"],default="right")
    parser.add_argument("--tool-geometry",help="当前所选末端坐标系下的实体包络YAML")
    parser.add_argument("--resume-session",help="校验并恢复本项目未采满的训练会话，启动后暂停")
    parser.add_argument("--sampling-rotation-deg",type=float)
    parser.add_argument("--sampling-translation-m",type=float)
    parser.add_argument("--fixed-grasp-plan",help="本轮未改变装夹的已审核接触基线计划")
    parser.add_argument("--mounted",action="store_true",help="本轮已确认板与末端牢固连接")
    parser.add_argument("--execute",action="store_true",help="取得共享运动锁并允许网页发起动作")
    parser.add_argument("--dry-run",action="store_true",help="只读预览（默认）")
    parser.add_argument("--port",type=int,default=8772)
    parser.add_argument("--duration",type=float,help="只读网页限时运行秒数")
    parser.add_argument("--data-dir",default=os.environ.get("AUTOCALIB_DATA_DIR",".autocalib"),help="可写运行目录（会话、日志和结果）")
    args=parser.parse_args()
    state_root=Path(args.data_dir).expanduser().resolve()
    if args.command=="demo":
        from .web.demo import serve_demo
        serve_demo(args.port);return
    if args.execute and (args.dry_run or args.command not in ("auto","ui")):
        parser.error("--execute仅用于auto/ui，不能与--dry-run同时使用")
    if args.resume_session and args.command not in ("auto","ui"):parser.error("恢复仅用于auto/ui")
    if args.sampling_rotation_deg is not None and not 2<=args.sampling_rotation_deg<=24:parser.error("采样转角需2～24度")
    if args.sampling_translation_m is not None and not 0<args.sampling_translation_m<=.045:parser.error("采样平移需在0～0.045米内")
    if args.execute and args.duration:parser.error("--duration只用于只读预览")
    if args.command=="test":
        import pytest
        raise SystemExit(pytest.main([str(ROOT/"tests"),"-q"]))
    if args.command=="simulate":
        from .simulate import run
        print(dumps(run(state_root/"diagnostics"/"synthetic")));return
    if args.command=="solve":
        if not args.session:parser.error("solve需要本程序采集的会话路径")
        from .report import solve_session
        print(dumps(solve_session(args.session)));return
    locks=[];hw=flow=web=None;timer=None
    try:
        cfg=load_config(args.robot,args.arm,"eye_to_hand",args.board)
        if args.tool_geometry:
            cfg["tool"]=yaml.safe_load(Path(args.tool_geometry).read_text())
        if args.fixed_grasp_plan:
            from .fixed_grasp import import_plan
            import_plan(cfg,args.fixed_grasp_plan,args.arm)
        if args.sampling_rotation_deg is not None:cfg["calibration"]["sampling_rotation_deg"]=args.sampling_rotation_deg
        if args.sampling_translation_m is not None:cfg["calibration"]["sampling_translation_m"]=args.sampling_translation_m
        cfg["tool"]["mount_confirmed"]=bool(args.mounted)
        if not re.fullmatch(r"[A-Za-z0-9_-]+",str(cfg["id"])):raise ValueError("机器人标识只能含字母数字、下划线和横线")
        from .control.ownership import runtime_paths
        shared=runtime_paths(cfg["ros_domain_id"])
        cfg["motion"]["lock_paths"]=[str(shared["lock"])]+[str(p if p.is_absolute() else state_root/p) for p in map(Path,cfg["motion"].get("lock_paths",[]))]
        cfg["motion"]["external_pending_paths"]=[str(p if p.is_absolute() else state_root/p) for p in map(Path,cfg["motion"].get("external_pending_paths",[]))]
        cfg["motion"]["unresolved_path"]=str(shared["motion"])
        cfg["motion"]["gripper_unresolved_path"]=str(shared["gripper"])
        (state_root/"logs").mkdir(parents=True,exist_ok=True)
        if args.execute:
            from .control.ownership import RobotLease
            for path in cfg["motion"]["lock_paths"]:
                locks.append(RobotLease(path,args.arm))
            for path in [cfg["motion"]["unresolved_path"],cfg["motion"]["gripper_unresolved_path"],*cfg["motion"].get("external_pending_paths",[])]:
                if Path(path).exists():raise RuntimeError("存在未决运动记录，先核对原动作终态："+path)
        hw=create(cfg,args.arm,dry_run=not args.execute)
        if args.command=="doctor":
            report=doctor(hw,cfg,args.arm)
            from .vision.board import Board
            try:
                frame=hw.camera.frame()
                obs=Board(cfg["board"],cfg["capture"]).estimate(frame.image,frame.intrinsics)
                report["board"]={"detected":True,"corners":len(obs["corner_ids"]),
                    "reprojection_rms_px":obs["reprojection_rms_px"]}
                try:
                    from .planning.scene import CollisionScene
                    from .tool_geometry import collision_boxes,check_board_inside
                    from .math3d import inverse
                    tool=cfg["tool"];arm_cfg=cfg["arms"][args.arm]
                    if tool.get("arm",args.arm)!=args.arm or tool.get("end_effector_frame",arm_cfg["end_effector_frame"])!=arm_cfg["end_effector_frame"]:
                        raise ValueError("默认包络与所选末端不匹配")
                    boxes=collision_boxes(tool)
                    paired=hw.state.state_at(frame.stamp,.04)
                    b=hw.model.fk(paired.positions,arm_cfg["end_effector_frame"],arm_cfg["reference_frame"])
                    x=hw.model.fk(paired.positions,cfg["camera"]["frame"],arm_cfg["reference_frame"])
                    mount=inverse(b) @ x @ np.asarray(obs["T_camera_board"])
                    check_board_inside(mount,cfg["board"],boxes)
                    scene=CollisionScene(hw.model,arm_cfg["joints"],cfg["collision"],hw.resolve_mesh)
                    if cfg.get("run_grasp"):
                        from .fixed_grasp import FixedGrasp
                        scene.fixed_grasp=FixedGrasp(hw.model,cfg,args.arm)
                    scene.attach_board(arm_cfg["end_effector_frame"],np.eye(4),boxes,arm_cfg["board_touch_links"])
                    report["checks"]["held_object"]={"ok":True,"detail":scene.check(paired.positions)}
                except Exception as error:
                    report["checks"]["held_object"]={"ok":False,"error":str(error)}
                    report["blocking"].append("held_object_geometry_or_collision")
            except Exception as error:
                report["board"]={"detected":False,"message":str(error)}
                report["blocking"].append("board_not_visible")
            if not args.mounted:report["blocking"].append("mount_not_confirmed")
            report["automatic_ready"]=not report["blocking"]
            atomic(state_root/"diagnostics"/("doctor_"+args.arm+".json"),report)
            print(dumps(report));return
        from .workflow import Workflow
        from .workbench import Workbench
        from .web.server import Dashboard
        def build():return Workflow(hw,hw.motion.cfg,hw.motion.arm,state_root/"sessions",not args.execute)
        active=build()
        if args.resume_session:
            from .resume import restore_training
            restore_training(active,args.resume_session)
        flow=Workbench(active,{"handeye":build},"handeye")
        web=Dashboard(flow,args.port)
        print(f"眼在手外 · {args.arm} · {cfg['camera']['frame']} → {cfg['arms'][args.arm]['reference_frame']}",flush=True)
        print("网页："+web.url,flush=True)
        print("启动不会移动机器人。"+("已允许网页操作；在网页开合夹爪、确认装夹后点击“自动采集”。" if args.execute else "当前为只读预览，全部运动接口禁用。"),flush=True)
        def interrupted(*_):raise KeyboardInterrupt
        signal.signal(signal.SIGTERM,interrupted)
        if args.duration:
            import threading
            timer=threading.Timer(args.duration,lambda:os.kill(os.getpid(),signal.SIGTERM))
            timer.daemon=True;timer.start()
        web.serve()
    except KeyboardInterrupt:print("已退出。")
    except Exception as error:
        print("错误："+str(error),file=sys.stderr);raise SystemExit(1)
    finally:
        if timer:timer.cancel()
        if flow:flow.close()
        if web:web.close()
        if hw:hw.close()
        for lock in reversed(locks):lock.close()
