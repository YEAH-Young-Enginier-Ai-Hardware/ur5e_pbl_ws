# UR5e 다형상 물체 인식·분류·팔레트 적재

ROS 2 Humble과 MoveIt 2로 UR5e와 AG95 그리퍼를 제어한다. 손목·고정 RGB-D 카메라로 13종 물체의 형상과 자세를 추정하고, YOLO11n으로 취급 라벨을 읽어 한 장의 팔레트에 적재한다. 작업자가 한 번에 최대 4개씩 공급하며, 시스템은 임시 버퍼에 둔 물체도 다시 집어 옮긴다.

**[최종 인수인계서와 보고서 자료](docs/handover/HANDOVER_FINAL.md)** · [실물 실행 명령](docs/real_commands_ko.md) · [런치 파일 안내](docs/launch_guide_ko.md) · [시뮬레이션과 초기 실험 기록](docs/legacy_readme.md)

![UR5e의 센서, 인식, 작업 판단, 배치 계획, MoveIt 및 장치 제어 구조](docs/presentation/ur5e_architecture_ko.png)

## 작업 목표와 확인된 결과

| 구분 | 내용 |
|---|---|
| 대상 | 직육면체 B1~B6, 원기둥 C1~C4, 육각기둥 H1~H3 |
| 라벨 목표 | 중량물 H 5개, 일반 N 12개, 취급주의 F 5개. 품목 코드와 라벨은 독립적이다. |
| 공급 | 4개씩 5회와 마지막 2개. 미처리 물체가 남으면 추가 공급을 보류한다. |
| 완료 조건 | **팔레트 22개, 버퍼 0개**. 공급 수량에는 버퍼도 포함한다. |
| 실물 기록 한 사례 | [저장 기록 22건](docs/handover/placement_snapshot.csv) 중 팔레트 17개, 버퍼 5개, 최고 4층. 이 시점에 전체 적재는 미완료였다. |

## 한 회차의 동작

1. **다각도 스캔**을 한 번 실행한다. 수직 시작·종료 점군으로 장면 변화를 확인하고 좌우 및 정면 관측을 정합한다. 고정 카메라 융합은 위치 비교를 돕고 파지 판정은 손목 관측을 기준으로 한다.
2. **파지 직전** 손목 카메라로 윤곽을 다시 비교한다. 기존 누움 자세 재확인은 겹침률 60% 이상, 세움과 품목·자세 변경은 75% 이상이 필요하다.
3. **윗면 라벨**을 먼저 읽는다. 후보가 모호하면 같은 윗면을 더 가까이서 본다. 윗면 후보가 없으면 집은 뒤 고정 카메라로 밑면과 옆면을 검사한다. 확정할 수 없는 라벨은 `?`로 기록한다.
4. **파지와 이송** 중 AG95의 물체 감지 상태와 최초 실측 폭의 유지 여부를 확인한다. 배치 후 기록을 저장하고 수직 재촬영으로 남은 물체를 확인한다.
5. **버퍼 이송**은 매번 현재 팔레트 상태로 다시 계산한다. 22개 공급 이후에는 저장된 라벨 합계로 H·N을 우선 처리하고, 더 놓을 후보가 없으면 F도 검토한다.

### 배치 규칙

- **H와 `?`**는 1층에만 놓는다. **F와 `?`** 위에는 다른 물체를 쌓지 않는다.
- 공급 중 **N**은 상층 또는 버퍼를 사용한다. H 5개를 바닥에 놓으면 넓고 낮은 N 한 개를 1층 받침으로 우선 검토한다. **F**는 H 5개와 N 12개가 팔레트에 놓일 때까지 버퍼에 보관한다.
- 전체 적재에는 고정 층수·높이 상한이 없다. 지지 면적, 하강 공간, 그리퍼 간섭과 이동 경로가 실제 배치를 제한한다.
- 별도 버튼 **상층 중앙 정렬 · 지지율 60% 이상**은 해당 작업에서 단일 받침 중심에 맞춰 배치한다. 이 지지율은 카메라의 윤곽 겹침률과 별개다. [세부 규칙과 예외](docs/real_feed.md)

## 빌드와 실행

**[12월 19일 작업을 MoveIt·RViz에서 이어서 재생하기](docs/launch_guide_ko.md#실물-모델로-가상-적재)** · `ros2 launch pbl_task sim_feed.launch.py`로 팔레트 17개와 버퍼 5개를 복원한다. C1#18과 C2#22에 현장 확인 라벨 N을 적용하고 남은 운반 경로를 비교해 자동 재배치한다. `labels:=recorded`로 원래 판정을 재생할 수 있다. 실물 드라이버는 실행하지 않는다.

Ubuntu 22.04, ROS 2 Humble, MoveIt 2와 별도 RealSense 워크스페이스가 준비된 팀 PC 기준이다. [스티커 모델과 평가 자료](docs/sticker-vision/hfn-20261217/README.md)도 확인한다.

```bash
cd ~/ur5e_pbl_ws
source /opt/ros/humble/setup.bash
source ~/realsense_ws/install/local_setup.bash
colcon build
source install/local_setup.bash
```

새 터미널마다 위 환경을 다시 불러온다. 빌드는 처음 설치하거나 코드가 바뀌었을 때 실행한다.

### 시뮬레이션

실물 제어와 분리한 ROS 환경에서 아래 명령으로 MuJoCo와 MoveIt을 사용하는 **18개 연습 데모**를 실행한다. [배치, 물리 설정과 실험 이력](docs/legacy_readme.md)

```bash
ros2 launch pbl_task sim_pick.launch.py
```

### 실물 22개 작업

> **실물 드라이버와 AG95가 초기화된다.** [현장·장치 확인 절차](docs/real_commands_ko.md)와 [UR5e 작업 전 주의사항](https://www.universal-robots.com/manuals/EN/PDF/SW5_23/user-manual-UR5e-PDF_online/710-965-00_UR5e_User_Manual_en_Global.pdf#page=31)을 먼저 확인한다. 작업 반경을 비우고 접근을 통제한다. 기본 `closed_world` 설정은 미확인 잔여 점군 일부를 충돌 검사에서 제외한다. 화면에 표시되는 모든 물체가 경로 계획에 반영되지는 않는다.

**터미널 1**에서 실물 통합 런치를 한 번만 실행하고 유지한다.

```bash
ros2 launch ur5e_ag95_moveit_config real.launch.py \
  cell_layout:=vertical_x340 robot_ip:=192.168.0.2 \
  gripper:=dh gripper_port:=/dev/robot/dh_ag95_gripper \
  cameras:=true perception:=true cloud_mode:=multi \
  green_screen:=true cad_local_floor:=true
```

**터미널 2**에서 [컨트롤러와 로봇 프로그램 상태](docs/real_commands_ko.md)를 확인한 뒤 정지 점검을 실행한다.

```bash
ros2 launch pbl_task real_vertical.launch.py \
  mode:=check cell_layout:=vertical_x340 execute:=false
```

점검이 통과하고 종료된 후 실물 배치와 저장 기록이 일치하면 같은 터미널에서 패널을 실행한다.

```bash
ros2 run pbl_task real_feed --panel --speed standard --inspection yolo
```

- **수직 스캔 → 전체 적재 시작** 순서로 진행한다. 스캔과 적재 버튼은 실제로 로봇을 움직인다.
- **공급 22/22, 버퍼 잔여** 상태에서는 추가 공급 없이 **버퍼 → 팔레트 재시도**를 사용한다.
- **작업 중단** 시 [현장 복구 절차](docs/real_vertical.md#5-중단-및-재시작)를 따른다. `data/real/pallet_state_vertical_x340.json`과 실물을 대조한다. 패널 창 닫기나 연결 종료는 비상 정지 수단이 아니다.

## 소스와 참고 자료

| 담당 | 코드와 문서 |
|---|---|
| 셀 배치·좌표 | [pbl_cell](src/pbl_cell) · [실물 배치도](docs/vertical_x340_edges.pdf) · [물체 규격](src/pbl_perception/pbl_perception/catalog.py) |
| 인식·라벨 | [pbl_perception](src/pbl_perception) · [3D 재구성 원리](docs/3d_reconstruction.md) · [YOLO 판정](src/pbl_task/pbl_task/front_yolo.py) |
| 작업 제어·적재 | [real_feed](src/pbl_task/pbl_task/real_feed.py) · [배치 탐색](src/pbl_task/pbl_task/series_packing.py) · [버퍼 이송](src/pbl_task/pbl_task/buffer_transfer.py) |
| 경로·장치 | [MoveIt 설정](src/ur5e_ag95_moveit_config) · [드라이버](src/ur5e_ros2) · [B_A 팁과 파지 확인](docs/ba_tip.md) |
| 발표·인수인계 | [그림 원본](docs/presentation) · [보고서용 최종 정리](docs/handover/HANDOVER_FINAL.md) · [초기 개발 기록](docs/handover/HANDOVER.md) |
