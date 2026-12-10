"""Public CLI. Offline commands never import or instantiate ROS transport."""
import argparse
import json
import os
from pathlib import Path
import sys

def parser():
    p=argparse.ArgumentParser(prog='handeye',description='胸部相机、左臂眼在手外自动标定（30训练＋10验证）')
    p.add_argument('--version',action='version',version='chest-eye-to-hand 0.1.0')
    sub=p.add_subparsers(dest='command',required=True)
    init=sub.add_parser('init',help='生成需要本机填写的配置')
    init.add_argument('--output',default='robot.local.yaml')
    for name,help_text in [('doctor','只读检查，不移动'),('preview','只读网页预览'),('plan','规划当前装夹，不移动'),
                           ('run','执行已核验的计划'),('clear-stop','确认任务终止后清除停止请求')]:
        q=sub.add_parser(name,help=help_text)
        q.add_argument('--config',default='robot.local.yaml')
        q.add_argument('--workdir',default='runs')
        if name=='preview':q.add_argument('--port',type=int,default=8770)
        if name=='run':
            q.add_argument('--plan',required=True)
            q.add_argument('--execute',action='store_true',help='确认当前装夹/工位未变且操作员在场，允许左臂实际运动')
    for name in ('status','stop','demo'):
        q=sub.add_parser(name);q.add_argument('--workdir',default='runs')
    for name in ('evaluate','export'):
        q=sub.add_parser(name);q.add_argument('--session',required=True)
        if name=='export':q.add_argument('--output',required=True)
    return p

def doctor(robot,config):
    from .config import geometry_preflight,model_fingerprint
    from .vision import Board
    from .stable_capture import image_geometry
    report={'motion_sent':False,'checks':{}}
    def other_gripper():
        value=robot.gripper('right')
        if value['moving'] or value['grasped']:
            raise ValueError('非标定侧夹爪必须停稳且空载')
        return value
    operations={
        'other_gripper':other_gripper,
        'feedback':lambda: {'joint_names':robot.names('left'),'stamp':robot.snapshot()['stamp']},
        'controller':lambda: (robot.ready('left'),robot.controller_parameters('left')) and {'ready':True},
        'geometry':lambda: geometry_preflight(robot.model,robot.names('left')) or model_fingerprint(robot.model),
        'board':lambda: image_geometry(Board(config['board']).estimate(*robot.frame()[:2])),
        'configuration':lambda: {'geometry_verified':config['robot']['geometry_verified'],
                                 'fixture_verified':config['fixture']['verified'],
                                 'other_gripper_empty_confirmed':config['environment']['other_gripper_empty_confirmed'],
                                 'workspace_clear':config['environment']['confirmed_clear']}}
    for name,fn in operations.items():
        try:report['checks'][name]={'ok':True,'details':fn()}
        except Exception as e:report['checks'][name]={'ok':False,'error':str(e)}
    report['ready_for_planning']=all(x['ok'] for x in report['checks'].values()) and all(
        report['checks']['configuration'].get('details',{}).values())
    return report

def main(argv=None):
    args=parser().parse_args(argv)
    try:
        if args.command=='init':
            from importlib.resources import files
            dest=Path(args.output)
            with dest.open('x') as stream:stream.write(files('chest_handeye').joinpath('templates/k15_left_q12.yaml').read_text())
            print('已生成 '+str(dest)+'；填写本机及夹具配置后运行 doctor。');return 0
        root=Path(getattr(args,'workdir','runs')).resolve()
        if args.command=='demo':
            from .simulate import run_demo
            print(json.dumps(run_demo(root),ensure_ascii=False,indent=2));return 0
        if args.command=='status':
            file=root/'state.json'
            print(file.read_text() if file.exists() else '{"phase":"idle"}');return 0
        if args.command=='stop':
            root.mkdir(parents=True,exist_ok=True)
            (root/'stop.request').write_text('operator requested stop\n')
            print('已写入停止请求；执行器会取消本程序的动作。此命令不能代替实体急停。');return 0
        if args.command in ('evaluate','export'):
            from .results import evaluate,export_yaml
            result=(evaluate(args.session) if args.command=='evaluate'
                    else export_yaml(args.session,args.output))
            print(json.dumps(result['validation'] if args.command=='evaluate' else
                             {'output':args.output,'quality':result['quality']},ensure_ascii=False,indent=2));return 0
        from .config import load,require_setup
        config=load(args.config)
        if args.command=='clear-stop':
            import fcntl
            from .automation import control_paths,ensure_not_latched
            lock,_=control_paths(config)
            fd=os.open(lock,os.O_RDWR|os.O_CREAT|getattr(os,'O_NOFOLLOW',0),0o600)
            with os.fdopen(fd,'a+') as lease:
                fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
                ensure_not_latched(config)
                (root/'stop.request').unlink(missing_ok=True)
            print('停止请求已清除；执行前仍需重新规划当前装夹。');return 0
        plan=None
        if args.command in ('plan','run'):
            require_setup(config)
        if args.command=='run':
            if not args.execute:raise ValueError('缺少 --execute；未连接或移动机器人')
            from .planning import verify_plan
            plan=json.loads(Path(args.plan).read_text())
            verify_plan(plan,config)
        domain=str(config['robot']['domain'])
        if os.environ.get('ROS_DOMAIN_ID') not in (None,domain):
            raise ValueError('当前 ROS_DOMAIN_ID 与配置不符，请核对本机环境')
        os.environ['ROS_DOMAIN_ID']=domain
        from .robot import Robot
        robot=Robot(config)
        try:
            if args.command=='doctor':
                report=doctor(robot,config);print(json.dumps(report,ensure_ascii=False,indent=2))
                return 0 if report['ready_for_planning'] else 2
            if args.command=='preview':
                from .preview_server import serve
                serve(robot,config,args.port);return 0
            if args.command=='plan':
                from .planning import prepare
                prepare(robot,config,root);return 0
            if args.command=='run':
                from .automation import execute
                execute(robot,config,plan,root,confirmed=args.execute);return 0
        finally:robot.close()
    except KeyboardInterrupt:
        print('已中止。',file=sys.stderr);return 130
    except Exception as error:
        print('错误：'+str(error),file=sys.stderr);return 2

if __name__=='__main__':
    raise SystemExit(main())
