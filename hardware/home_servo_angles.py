import argparse
from time import sleep


SERVO_IDS = range(1, 6)
HOME_ANGLE = 90
MOVE_TIME_MS = 4000


def main():
    parser = argparse.ArgumentParser(description='실물 DOFBOT 모터를 90°로 복귀시킵니다.')
    parser.add_argument(
        'servo_id', type=int, nargs='?', choices=SERVO_IDS,
        help='복귀할 모터 번호(1~5). 생략하면 1~5번 모두 복귀합니다.',
    )
    args = parser.parse_args()
    ids = SERVO_IDS if args.servo_id is None else (args.servo_id,)

    from Arm_Lib import Arm_Device

    arm = Arm_Device()
    sleep(3)

    for servo_id in ids:
        arm.Arm_serial_servo_write(servo_id, HOME_ANGLE, MOVE_TIME_MS)

    sleep(MOVE_TIME_MS / 1000 + 1)

    for servo_id in ids:
        angle = arm.Arm_serial_servo_read(servo_id)
        print(f'{servo_id}번 목표 {HOME_ANGLE}° → 도착 조회각: {angle}', flush=True)
        sleep(0.5)


if __name__ == '__main__':
    main()
