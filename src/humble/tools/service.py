"""Local-only scene service; checked PID identity and external logs."""
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import urllib.request
import webbrowser
from humble.envs.paths import WorkspacePaths


def fingerprint(pid):
    if os.name == 'nt':
        command = f"$p=Get-CimInstance Win32_Process -Filter 'ProcessId = {int(pid)}'; if($p){{Write-Output \"$($p.CreationDate.ToUniversalTime().Ticks) $($p.CommandLine)\"}}"
        args = ['powershell', '-NoProfile', '-NonInteractive', '-Command', command]
    else:
        args = ['ps', '-p', str(pid), '-o', 'lstart=,command=']
    try:return subprocess.check_output(args,text=True,stderr=subprocess.DEVNULL).strip()
    except (subprocess.CalledProcessError,FileNotFoundError):return ""


def listening(port):
    with socket.socket() as s:
        s.settimeout(.3)
        return s.connect_ex(("127.0.0.1",port))==0


def manage(action,scene="cart_brake_straight",port=8080,open_browser=False,*,mode='view',dataset_id='teleop_v1',video=None,robot='g1'):
    paths=WorkspacePaths.discover();record=paths.runtime/f"services/scenes-{port}.json"
    record.parent.mkdir(parents=True,exist_ok=True)
    info=json.loads(record.read_text()) if record.exists() else None
    if info and fingerprint(info["pid"])!=info["fingerprint"]:info=None
    url=f"http://localhost:{port}/"
    if action=="status":
        print(f"运行中：{url} (PID {info['pid']})" if info and listening(port) else "场景服务未运行。")
        return
    if action=="stop":
        if info:
            os.kill(info["pid"],signal.SIGTERM)
            for _ in range(50):
                if not listening(port):break
                time.sleep(.1)
            if listening(port):raise RuntimeError("服务未正常停止，请查看进程日志。")
        record.unlink(missing_ok=True);print("场景服务已停止。");return
    if not info:
        if listening(port):raise RuntimeError(f"端口 {port} 已被占用，未启动重复服务。")
        if mode=='teleop' and video is not False:
            from humble.tools.setup import ensure_profile
            ensure_profile('video',paths)
        log=paths.runtime/f"services/studio-{port}.console.log";log.parent.mkdir(parents=True,exist_ok=True)
        with log.open("ab") as stream:
            command=[sys.executable,"-m","humble.cli",mode,"--scene",scene,"--port",str(port),"--robot",robot]
            if mode=='teleop':
                command+=['--dataset-id',dataset_id]
                if video is False:command+=['--no-video']
            p=subprocess.Popen(command,
                cwd=paths.repo,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=os.name!='nt')
        ready=False
        for _ in range(150):
            if p.poll() is not None:raise RuntimeError(f"场景启动失败，请查看 {log}")
            if listening(port):
                try:
                    with urllib.request.urlopen(url,timeout=1) as response:ready=response.status==200
                except OSError:pass
            if ready:break
            time.sleep(.1)
        if not ready:p.terminate();raise RuntimeError(f"启动超时，请查看 {log}")
        info={"pid":p.pid,"fingerprint":fingerprint(p.pid),"initial_scene":scene,"port":port,'mode':mode,'robot':robot}
        record.write_text(json.dumps(info,indent=2)+"\n",encoding="utf8")
    print(f"场景服务已就绪：{url}；可在 Scene 下拉框切换场景。")
    if open_browser:webbrowser.open(url)
