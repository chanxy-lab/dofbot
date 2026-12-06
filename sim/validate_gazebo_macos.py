import argparse
import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from sim import dofbot_gz as native


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gui', action='store_true')
    args = parser.parse_args()
    directory = native.SIM_DIR
    stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    results = directory / ('validation_' + stamp)
    results.mkdir(parents=True, exist_ok=False)
    env = native.environment()
    env['PYTHONDONTWRITEBYTECODE'] = '1'

    def run_cli(arguments, check=True):
        done = subprocess.run([sys.executable, '-m', 'sim.dofbot_gz'] + arguments,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              universal_newlines=True, env=env, timeout=65)
        print(done.stdout, end='', flush=True)
        if check and done.returncode:
            raise RuntimeError('가상 이동 검증 실패')
        return done

    # This script owns only the server it starts, in its own Gazebo partition.
    env['GZ_PARTITION'] = 'dofbot_macos' if args.gui else 'dofbot_validation_' + stamp
    os.environ['GZ_PARTITION'] = env['GZ_PARTITION']
    if args.gui:
        try:
            native.read_positions(timeout=2)
        except RuntimeError:
            pass
        else:
            raise SystemExit('DOFBOT 서버가 이미 실행 중입니다. 종료한 뒤 GUI 검증을 실행하세요.')
    server_log = (results / 'server.log').open('w')
    server = subprocess.Popen([sys.executable, '-m', 'sim.dofbot_gz', 'server'],
                              env=env, stdout=server_log, stderr=subprocess.STDOUT,
                              start_new_session=True)
    print('검증 서버 PID:', server.pid, flush=True)
    completed = False
    try:
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline:
            if server.poll() is not None:
                raise RuntimeError('서버 종료. 로그: ' + str(results / 'server.log'))
            try:
                native.read_positions(timeout=3)
                break
            except RuntimeError:
                time.sleep(0.3)
        else:
            raise RuntimeError('서버 관절 상태 응답 없음. 로그: ' + str(results / 'server.log'))

        run_cli(['status'])
        combined = results / 'all_five.json'
        run_cli(['simulate', 'joint1=15', 'joint2=-10', 'joint3=5', 'joint4=10', 'joint5=20',
                 '--result', str(combined)])
        joint3 = results / 'joint3_minus5.json'
        run_cli(['simulate', 'joint3=-5', '--result', str(joint3)])
        run_cli(['simulate', 'joint1=0', 'joint2=0', 'joint3=0', 'joint4=0', 'joint5=0',
                 '--result', str(results / 'zero.json')])

        def pause(enabled):
            output = native.gz(['service', '-s', '/world/dofbot_world/control',
                                '--reqtype', 'gz.msgs.WorldControl', '--reptype', 'gz.msgs.Boolean',
                                '--timeout', '2000', '--req', 'pause: ' + ('true' if enabled else 'false')])
            if 'true' not in output.lower():
                raise RuntimeError('월드 pause 응답 실패: ' + output)

        pause(True)
        try:
            rejected = results / 'must_not_exist.json'
            failed = run_cli(['simulate', 'joint3=5', '--timeout', '2', '--result', str(rejected)], check=False)
            if failed.returncode == 0 or rejected.exists():
                raise RuntimeError('실패한 이동에서 결과 파일 생성 방지 검증 실패')
        finally:
            pause(False)
        # Clear the target sent during the paused test.
        run_cli(['simulate', 'joint3=0', '--result', str(results / 'after_pause_zero.json')])

        # An example calibration is used only for a dry run, not validated hardware calibration.
        calibration = results / 'dry_run_calibration.json'
        calibration.write_text(json.dumps({'joint3': {'zero_deg': 90, 'direction': 1,
                                                      'min_deg': 85, 'max_deg': 95}}), encoding='utf-8')
        dry = subprocess.run([sys.executable, '-m', 'common.dofbot_target', 'apply', str(joint3),
                              '--calibration', str(calibration)], stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, universal_newlines=True, env=env)
        print(dry.stdout, end='', flush=True)
        if dry.returncode:
            raise RuntimeError('기존 Jetson apply 형식 호환 검증 실패')

        report = {'server_pid': server.pid, 'partition': env['GZ_PARTITION'],
                  'checks': ['five_joint_targets', 'joint3_reverse', 'return_to_zero',
                             'no_result_on_failed_motion', 'legacy_apply_dry_run'],
                  'robot_motion_sent': False}
        (results / 'report.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
        if args.gui:
            gui_log = (results / 'gui.log').open('w')
            gui = subprocess.Popen([sys.executable, '-m', 'sim.dofbot_gz', 'gui'],
                                   env=env, stdout=gui_log, stderr=subprocess.STDOUT,
                                   start_new_session=True)
            time.sleep(4)
            if gui.poll() is not None:
                raise RuntimeError('GUI 종료. 로그: ' + str(results / 'gui.log'))
            report['gui_pid'] = gui.pid
            # The user's subsequent commands use the same partition.
            report['next_terminal_environment'] = {'GZ_PARTITION': env['GZ_PARTITION']}
        (results / 'report.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
        print('검증 통과:', results, flush=True)
        completed = True
    finally:
        if not (completed and args.gui):
            server.terminate()
            try:
                server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server.kill()
        server_log.close()


if __name__ == '__main__':
    main()
