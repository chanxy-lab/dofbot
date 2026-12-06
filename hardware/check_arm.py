import argparse
import time

from Arm_Lib import Arm_Device


def read_angle(arm, servo):
    for _ in range(3):
        angle = arm.Arm_serial_servo_read(servo)
        if angle is not None:
            return angle
        time.sleep(0.05)
    raise SystemExit("서보 {}의 응답이 없습니다. 전원, 배선, 서보 ID를 확인하세요.".format(servo))


def main():
    parser = argparse.ArgumentParser(description="Yahboom DOFBOT 서보 각도 확인")
    parser.add_argument("--move-base", action="store_true", help="1번 축을 5도 움직였다가 복귀")
    args = parser.parse_args()
    arm = Arm_Device()
    time.sleep(0.1)
    for servo in range(1, 7):
        print("서보 {} = {}°".format(servo, read_angle(arm, servo)))
        time.sleep(0.02)
    if args.move_base:
        start = read_angle(arm, 1)
        target = start + 5 if start <= 90 else start - 5
        for angle in (target, start):
            arm.Arm_serial_servo_write(1, angle, 1000)
            time.sleep(1.3)
            measured = read_angle(arm, 1)
            print("1번 축 목표 {}°, 측정 {}°".format(angle, measured))
            if abs(measured - angle) > 2:
                raise SystemExit("목표 각도에 도달하지 못해 테스트를 중단합니다.")


if __name__ == "__main__":
    main()
