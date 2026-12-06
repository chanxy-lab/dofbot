import argparse
from time import sleep


SERVO_IDS = range(1, 6)


def main():
    parser = argparse.ArgumentParser(description='실물 DOFBOT 모터의 현재각을 읽습니다.')
    parser.add_argument(
        'servo_id', type=int, nargs='?', choices=SERVO_IDS,
        help='읽을 모터 번호(1~5). 생략하면 1~5번 모두 읽습니다.',
    )
    parser.add_argument('--watch', action='store_true', help='Ctrl+C를 누를 때까지 계속 읽습니다.')
    args = parser.parse_args()

    from Arm_Lib import Arm_Device

    arm = Arm_Device()
    ids = SERVO_IDS if args.servo_id is None else (args.servo_id,)
    try:
        sleep(3)
        while True:
            for servo_id in ids:
                angle = arm.Arm_serial_servo_read(servo_id)
                print(f'{servo_id}번 현재각: {angle}', flush=True)
                sleep(0.5)
            if not args.watch:
                return
            sleep(0.5)
    except KeyboardInterrupt:
        print('\n각도 조회를 종료했습니다.')


if __name__ == '__main__':
    main()
