import argparse
import io
import json
import math
from contextlib import redirect_stdout
from pathlib import Path
from time import sleep

from common.dofbot_target import GRIPPER_DURATION_MS, GRIPPER_ID, GRIPPER_TARGETS


SERVO_IDS = range(1, 6)
GRIPPER_TEST_STEP_DEG = 5
TESTED_OFFSETS = [20, 30, 25, 35, 40]


def pose_targets(args):
    result = json.loads(args.result.read_text(encoding='utf-8'))
    if not isinstance(result, dict) or result.get('model') != 'dofbot_shared':
        raise ValueError('DOFBOT Gazebo 결과 JSON을 지정하세요.')

    joints = ['joint{}'.format(servo_id) for servo_id in SERVO_IDS]
    angles = result.get('measured_deg')
    if not isinstance(angles, dict) or set(angles) != set(joints):
        raise ValueError('결과 JSON에 joint1~joint5의 measured_deg가 필요합니다.')

    if args.calibration:
        from common.dofbot_target import servo_targets

        calibration = json.loads(args.calibration.read_text(encoding='utf-8'))
        if not isinstance(calibration, dict):
            raise ValueError('보정 파일은 관절별 설정이 담긴 JSON 객체여야 합니다.')
        return {servo_id: goal for _, servo_id, _, goal in servo_targets(result, calibration)}

    offsets = [angles[joint] for joint in joints]
    if any(type(angle) not in (float, int) or not math.isfinite(angle) for angle in offsets):
        raise ValueError('measured_deg의 각도는 유한한 숫자여야 합니다.')
    if not args.preview and offsets != TESTED_OFFSETS:
        raise ValueError('기본 보정으로 확인한 가상 자세는 20, 30, 25, 35, 40°입니다. '
                         '다른 자세를 움직이려면 확인한 --calibration 파일을 지정하세요.')

    return {servo_id: 90 + angle for servo_id, angle in zip(SERVO_IDS, offsets)}


def connect_arm():
    from Arm_Lib import Arm_Device

    arm = Arm_Device()
    sleep(3)
    return arm


def move_and_read(targets, duration_ms, arm=None):
    if arm is None:
        arm = connect_arm()
    for servo_id, target in sorted(targets.items()):
        output = io.StringIO()
        with redirect_stdout(output):
            arm.Arm_serial_servo_write(servo_id, target, duration_ms)
        if output.getvalue().strip():
            raise RuntimeError('{}번 전송 오류: {}'.format(servo_id, output.getvalue().strip()))

    sleep(duration_ms / 1000 + 1)
    for servo_id, target in sorted(targets.items()):
        angle = arm.Arm_serial_servo_read(servo_id)
        print(f'{servo_id}번 목표 {target:g}° → 도착 조회각: {angle}', flush=True)
        sleep(0.5)


def check_gripper(args):
    delta = args.delta
    if delta is not None and not 0 < abs(delta) <= GRIPPER_TEST_STEP_DEG:
        raise ValueError('집게 시험 이동폭은 0°를 제외한 ±{}° 이내로 지정하세요.'.format(GRIPPER_TEST_STEP_DEG))
    arm = connect_arm()
    current = arm.Arm_serial_servo_read(GRIPPER_ID)
    if current is None or not 0 <= current <= 180:
        raise ValueError('6번 집게의 현재각을 읽지 못했습니다. 6번 연결을 확인하세요.')
    print(f'6번 집게 현재각: {current:g}°', flush=True)
    if args.target is None and delta is None:
        return
    target = args.target if args.target is not None else current + delta
    if not 0 <= target <= 180:
        raise ValueError('6번 집게 목표각은 0~180° 범위여야 합니다.')
    duration = args.duration_ms
    if duration is None:
        duration = GRIPPER_DURATION_MS if args.target is not None else 500
    move_and_read({GRIPPER_ID: target}, duration, arm=arm)


def main():
    parser = argparse.ArgumentParser(description='실물 DOFBOT 관절을 움직이거나 6번 집게를 시험합니다.')
    commands = parser.add_subparsers(dest='command')

    joint = commands.add_parser('joint', help='한 모터에 실물 절대 목표각을 보냅니다.')
    joint.add_argument('servo_id', type=int, choices=SERVO_IDS)
    joint.add_argument('angle', type=float, help='실물 서보의 절대 목표각(°)')

    pose = commands.add_parser('pose', help='저장한 Gazebo 자세를 실물 목표각으로 적용합니다.')
    pose.add_argument('result', type=Path, help='Gazebo가 저장한 자세 JSON')
    pose.add_argument('--calibration', type=Path, help='실물에서 확인한 관절별 보정 JSON')

    for command in (joint, pose):
        command.add_argument('--duration-ms', type=int, default=4000, help='이동 시간(ms), 기본 4000')
        command.add_argument('--preview', action='store_true', help='실물 목표각만 출력합니다.')

    gripper = commands.add_parser('gripper', help='6번 집게를 조회하거나 움직입니다.')
    gripper_action = gripper.add_mutually_exclusive_group()
    gripper_action.add_argument('delta', type=float, nargs='?', help='현재각 기준 ±5° 이내의 변화량')
    gripper_action.add_argument('--open', dest='target', action='store_const', const=GRIPPER_TARGETS['open'],
                                help='제조사 예제의 열림 위치 60°로 이동')
    gripper_action.add_argument('--close', dest='target', action='store_const', const=GRIPPER_TARGETS['close'],
                                help='제조사 예제의 잡는 위치 135°로 이동')
    gripper.add_argument('--duration-ms', type=int,
                         help='집게 이동 시간(ms), 열기·닫기 기본 1000, 개별 이동 기본 500')

    args = parser.parse_args()
    if args.command is None:
        parser.error('joint, pose, gripper 중 하나를 지정하세요.')
    if args.duration_ms is not None and not 1 <= args.duration_ms <= 65535:
        parser.error('--duration-ms는 1~65535로 지정하세요.')

    try:
        if args.command == 'gripper':
            check_gripper(args)
            return
        targets = {args.servo_id: args.angle} if args.command == 'joint' else pose_targets(args)
        for servo_id, target in sorted(targets.items()):
            maximum = 270 if servo_id == 5 else 180
            if not 0 <= target <= maximum:
                raise ValueError(f'{servo_id}번 서보 목표각은 0~{maximum}° 범위여야 합니다.')
            print(f'{servo_id}번 실물 목표각: {target:g}°', flush=True)

        if not args.preview:
            move_and_read(targets, args.duration_ms)
    except (ImportError, KeyError, OSError, OverflowError, RuntimeError, ValueError) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    main()
