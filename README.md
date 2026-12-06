# DOFBOT
로보틱스 비전공자가 해보는 DOFBOT 제어하기 실습

## 실행환경
- 가상 로봇 : MacOS 26.6.2 (Apple Silicon / arm64), Gazebo Jetty
- 실물 로봇 : NVIDIA Jetson + DOFBOT

## 실행순서
1. 맥에서 Gazebo 실행
2. Jetson에서 실물 모터 확인
3. 가상 로봇과 실물 로봇 실시간 연동 (웹캠 + 키보드, 조이스틱)

## 프로젝트 구조
- `hardware/` - Jetson 에서 실물 로봇 실행
- `sim/`  -  Gazebo 실행
- `bridge/` - Gazebo에서 Jetson으로 전달
