import argparse
import io
from contextlib import redirect_stdout
from time import sleep


def main():
    parser = argparse.ArgumentParser(description='연결된 DOFBOT 모터 전체의 토크를 설정합니다.')
    parser.add_argument('state', choices=('off', 'on'), help='off는 토크 해제, on은 토크 활성화')
    args = parser.parse_args()

    from Arm_Lib import Arm_Device

    arm = Arm_Device()
    sleep(3)

    # Arm_Lib prints bus errors instead of raising them.
    output = io.StringIO()
    with redirect_stdout(output):
        arm.Arm_serial_set_torque(1 if args.state == 'on' else 0)
    if output.getvalue().strip():
        parser.exit(1, f'토크 요청 오류: {output.getvalue().strip()}\n')

    operation = '활성화' if args.state == 'on' else '해제'
    print(f'연결된 전체 모터에 토크 {operation} 요청을 보냈습니다.')


if __name__ == '__main__':
    main()
