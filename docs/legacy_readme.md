# 시뮬레이션과 초기 실물 실험 기록

> 이전 README를 보존한 문서다. 18개 연습 세트, 이전 배치와 실험값이 포함되어 있다. 현재 실물 22개 작업은 [메인 README](../README.md)와 [최종 인수인계서](handover/HANDOVER_FINAL.md)를 기준으로 한다.

# UR5e 협동로봇설계 실습 셀

[실물 수직 적재 진행 현황](handover/real_vertical_2026-12-17.md) · [3D 재구성 원리, 실물 결과와 개선 과제](3d_reconstruction.md)

[실물 UR5e 수직 적재 시운전](real_vertical.md)은 팔레트 윗면 중심 **(340, 400, 25) mm**용이다.
[프로파일 테이블 기준 배치도](vertical_x340_edges.pdf)에 팔레트 네 변의 거리와 C3 첫 자리를 표시했다.
실물 수직 작업에서 고정 카메라 검사를 선택하면 기본 자세는 `inspection_pose:=front`다.
`real.launch.py`에 `cell_layout:=vertical_x340 perception:=true gripper:=dh`를 지정한 뒤
`ros2 launch pbl_task real_vertical.launch.py`로 정지 상태에서 연결을 점검한다.
팔과 그리퍼를 움직이는 단계는 별도로 실행한다.
[한 개씩 보충하는 실물 정면검사·적재](real_feed.md)는 `ros2 run pbl_task real_feed`로 정지 점검한다.

[김태현 작업 인수인계 · 2026-12-11 ~ 2026-12-14](handover/handover_2026-12-11~2026-12-14_김태현.md)에서
수직 자세를 선택한 이유, 배치별 시험 결과와 다음 실물 확인 순서를 볼 수 있다.

[수직 자세와 짧은 이송 경로를 쓰는 배치도·검증 결과](vertical_compact/README.md)에
`vertical_compact` 작업대, 파렛트, N·F 버퍼의 좌표와 고정 카메라 검사 자세를 정리했다.
시뮬레이션에서 `cell_layout:=vertical_compact`로 선택한다. F 버퍼로 이동할 때도 한 개씩 보충한다면
[두 버퍼를 왼쪽에 둔 배치](vertical_compact/refill.png)인 `cell_layout:=vertical_refill`을 선택한다.
기본 배치는 `current`다.

MuJoCo Python 3.17.0에서 실행을 검증했다. ROS 없이 독립 실행한다.

    ./run.sh --batch 1
    ./run.sh --batch 2 --seed 7
    ./run.sh --batch 3 --check

뷰어 오른쪽 Control에서 UR5e 여섯 관절의 목표값과 gripper 개폐 명령(0 열림, 0.93 닫힘)을 바꿀 수 있다.
다른 Python 환경은 MUJOCO_PYTHON으로 지정한다.
세 배치는 전체 13종을 한 번씩 보여 주기 위한 예시이며 과제의 18개 기본 미션과 구성이 다르다.
물체는 자유 강체이며 상자의 세 변, 원통 지름, 정육각기둥 대변 거리와 높이를 팀 STL 치수(아래 표)로 구성했다.
무게추는 넣지 않으므로(팀 규칙 2026-12-11, [docs/PROJECT_RULES.md](PROJECT_RULES.md)) 라벨과 관계없이 모든 물체를 250 g으로 두고,
질량중심은 중앙으로 가정한다. 라벨은 무게가 아니라 스티커로만 구분한다(이전에는 H 600 g).
기본 전시 장면, `--batch`, `basic`, `table`, `random`, `feed` 모두 N 물체는 스티커 없이 표시하고
H·F 물체에만 실물 스티커 이미지를 붙인다. 스티커를 붙이는 면은 시드로 선택하고 면 안에서는 중앙에 붙인다.
overhead는 비교용 고정 카메라다. ROS 2 영상은 손목에 장착한 가상 D435에서 나온다.
UR5e 모델과 메시 출처는 MuJoCo Menagerie universal_robots_ur5e이며 동봉한 LICENSE가 적용된다.

기본 실행 ./run.sh 는 실제 작업대 옆의 실물 크기 전시대에서 13종을 한 번에 보여 준다.
각 물체 앞에 코드와 치수(mm)를 표시했다. 육각기둥은 대변 거리 × 높이이다.
전시대는 치수 비교용으로 추가한 것이며 실제 미션 배치는 --batch로 선택한다.

AG95 구동부의 링크, 충돌 형상, 연동 관절은 로컬 fr5_mujoco의 AG95 모델에서 가져와 UR5e attachment_site에 결합했다. assets/AG95_LICENSE 참조.

## 물체와 파렛트 (팀 STL, 2026-11-30)

미션에 쓸 물체와 파렛트는 [stl/](../stl/)의 팀 모델이다(mm, 원점은 바닥 중심). PDF 6쪽 치수 대신 이 값을
쓴다. 코드(B1~H3)와 18개 세트 구성(PDF 9쪽)은 그대로다. 치수는
[catalog.py](../src/pbl_perception/pbl_perception/catalog.py)(인식·집기·적재)와
[scene.py](../src/pbl_cell/scene.py)의 `BOX`, `ROUND`, `HEX`(시뮬레이션) 두 곳에 있다. 바꾸면 둘 다 고치고
`src/pbl_cell/tools/catalog_cards.py`로 전시대 치수 카드(`catalog.png`)를 다시 만든다.

| 코드 | 형상 | 치수 (mm) | 이전 PDF 치수 |
| --- | --- | --- | --- |
| B1 | 상자 | 70×45×40 | 같음 |
| B2 | 상자 | 80×42×45 | 110×65×45 |
| B3 | 상자 | 72×58×55 | 130×90×55 |
| B4 | 상자 | 66×66×70 | 160×95×70 |
| B5 | 상자 | 76×56×45 | 210×100×45 |
| B6 | 상자 | 60×60×110 | 85×85×110 |
| C1 | 원통 | Ø50×80 | 같음 |
| C2 | 원통 | Ø64×60 | Ø75×60 |
| C3 | 원통 | Ø72×110 | Ø90×110 |
| C4 | 원통 | Ø80×45 | Ø100×45 |
| H1 | 육각기둥 | 대변 52 (대각 60.0) × 70 | 대변 60 |
| H2 | 육각기둥 | 대변 62 (대각 71.6) × 50 | 대변 85 |
| H3 | 육각기둥 | 대변 69 (대각 79.7) × 90 | 대변 100 |

높이는 모두 그대로이고 윗면만 작아졌다. 가장 넓은 파지 폭이 80 mm(C4)라 **시뮬레이션 AG95(95 mm)로
13종을 모두 집을 수 있다.** H1 옆면(30 mm)에는 35 mm 스티커가 들어가지 않는다(H2 35.8 mm는 들어감).

**파렛트** (`stl/pallet/pallet_full_300x200.stl`, 출력용으로 `print_A_left`·`print_B_right` 둘로 나눔):
300×200×40 mm다. 두께 6 mm 상판(윗면에 1.5 mm 홈 6줄로 판재 7장 표시)이 폭 22 mm 받침목 3줄 위에 있고,
받침목에는 높이 18 mm 포크 구멍이 있다. 벽은 없다. 왼쪽 테이블에서 로봇 쪽 모서리에 90° 돌려 긴 변을 Y로
둔다(상판 X −180~20, Y 300~600 mm, 윗면 Z 25 mm, 2026-12-09. 이전에는 보조 테이블 위 X −150~150, Y 385~585 mm).
화면에는 STL을
그대로 그리고, 접촉과 MoveIt 충돌은 같은 외곽의 상자 하나로 한다(상판 아래 포크 구멍에는 아무것도 닿지 않고,
홈은 어떤 물체 모서리보다 좁다).

## 실물 로봇 (UR5e, 2026-12-09)

실물 UR5e 드라이버(`src/ur5e_ros2/`), 실물용 통합 모델, 카메라 2대를 붙였다. 시뮬레이션 로봇은 실물 설치 방향에 맞춰
180° 돌렸다(`base_link` = `world`). 변경 내용, 실행 방법, 남은 일은
[핸드오버 문서](handover/HANDOVER_real_robot_2026-12-09.md)에 있다.

### 실행 전 확인

- 로봇: 전원, 브레이크 해제, 펜던트 **Remote Control** 모드. 다른 PC가 로봇을 쓰고 있지 않은지 확인한다(한 번에 한 PC만 제어).
- 네트워크: 로봇 `192.168.0.2`, PC 유선 192.168.0.x(`ping 192.168.0.2`).
- 카메라: 두 대 모두 USB 3(`rs-enumerate-devices -s`에서 `3.2`).

### 환경 (터미널마다)

```bash
cd ~/ur5e_pbl_ws
source /opt/ros/humble/setup.bash
source ~/realsense_ws/install/local_setup.bash   # RealSense apt 버전 문제를 고치기 전까지
source install/local_setup.bash
colcon build                                     # 처음 받았거나 pull한 뒤 한 번
```

### 실행

```bash
ros2 launch ur5e_ag95_moveit_config real.launch.py                          # 드라이버 + MoveIt + RViz + 충돌 박스 + 카메라 2대(+ 영상 창)
ros2 launch ur5e_ag95_moveit_config real.launch.py perception:=true         # + 깊이 인식 노드와 카메라 창
ros2 launch ur5e_ag95_moveit_config real.launch.py gripper:=dh             # + 실물 AG95 그리퍼
ros2 launch ur5e_ag95_moveit_config real.launch.py cameras:=false           # 카메라 없이(팔만)
ros2 launch ur5e_ag95_moveit_config real.launch.py driver:=false            # 드라이버를 이 모델로 따로 띄운 경우
ros2 launch ur5e_ag95_moveit_config real.launch.py driver:=false rviz:=false  # 로봇 연결 없이 카메라·충돌 박스만
```

| 인수 | 기본값 | 설명 |
| --- | --- | --- |
| `robot_ip` | `192.168.0.2` | 로봇 IP |
| `driver` | `true` | UR 드라이버를 통합 모델(`urdf/ur5e_ag95_real.urdf.xacro`)로 함께 실행 |
| `cameras` | `true` | 손목 `263822070496`, 기둥 `243622071580` D435i(`config/real/cameras.yaml`) |
| `camera_view` | `true` | 카메라 창 1개: 손목·고정 카메라의 컬러와 깊이 2×2(`/pbl/camera_grid`). `perception:=true`이면 인식 결과 창 |
| `perception` | `false` | 깊이 인식 노드(`cameras:=true`일 때) |
| `rviz` | `true` | RViz |
| `gripper` | `none` | `dh`: 실물 AG95(DH 드라이버 + 브리지), `mock`: DH 드라이버 모의 하드웨어, `none`: 그리퍼 없음(열린 상태로 표시) |
| `gripper_port` | `/dev/robot/dh_ag95_gripper` | AG95 USB-RS485 장치(udev 고정 이름) |
| `gripper_force` | `0.25` | 파지력, 레지스터 20 + 80 × 값 (%). 0.25 = 40 % |
| `kinematics_params_file` | `config/real/ur5e_kinematics.yaml` | 이 로봇의 UR 공장 캘리브레이션 |

### 실행 후 확인

```bash
ros2 control list_controllers | grep scaled           # scaled_joint_trajectory_controller active
ros2 topic hz /camera/camera/color/image_raw          # 손목 카메라
ros2 topic hz /front_camera/camera/color/image_raw    # 기둥 카메라
ros2 service call /pbl/perception/detect std_srvs/srv/Trigger '{}'   # perception:=true, scan 자세에서 정지 상태
```

- RViz 카메라 패널은 Reliability Policy를 **Best Effort**로 둔다.
- 처음 움직일 때는 펜던트 속도 10~20%, RViz Velocity/Accel Scaling 0.1. Goal State `scan`으로 Plan, 경로를 눈으로 확인한 뒤 Execute.

### 목표 물체 집기 (`real_pick`)

`real.launch.py perception:=true`(집기는 `gripper:=dh`도)를 띄운 상태에서, 로봇이 `scan` 자세로 가서 인식한 뒤
목표 물체 하나로 간다. 시뮬레이션에서 검증한 `pick_demo`의 동작(파지 계획, 집기, 제자리 놓기, 실패 복구)을 그대로 쓴다.
기본 속도는 15 %(직선 이동 10 %)다. 펜던트 비상정지에 손을 두고 실행한다.

```bash
ros2 launch pbl_task real_pick.launch.py target:=B6                 # 접근: 물체 위 10 cm까지 가서 3초 뒤 복귀 (그리퍼 불필요)
ros2 launch pbl_task real_pick.launch.py scan_pose:=scan_high target:=B6  # 높은 스캔 자세로 인식·접근·복귀
ros2 launch pbl_task real_pick.launch.py target:=B6 mode:=hover     # 손가락 끝을 윗면 2 cm 위에 두고 정지 (위치 오차 측정)
ros2 launch pbl_task real_pick.launch.py target:=B6 mode:=pick      # 집기: 내려가 잡고 간격 확인, 들어 올려 3초 뒤 제자리에 놓음
ros2 launch pbl_task real_pick.launch.py target:=B6 mode:=inspect views:=2   # 잡고 고정 카메라 앞에서 라벨 검사 동작 후 제자리
ros2 launch pbl_task real_pick.launch.py mode:=pallet_check         # 파렛트 중심·네 모서리 위 5 cm에 차례로 멈춤 (파렛트 위치 확인)
ros2 launch pbl_task real_pick.launch.py mode:=load count:=1 target:=B6 labels:="B6=H" reset_pallet:=true   # 파렛트 적재
ros2 launch pbl_task real_pick.launch.py mode:=unwind               # 손목이 꼬인 자세에서 scan 자세로 단계별 복귀
```

| 인수 | 기본값 | 설명 |
| --- | --- | --- |
| `mode` | `approach` | `approach` / `hover` / `pick` / `inspect` / `load` / `pallet_check` / `unwind` |
| `target` | (빈 값) | 카탈로그 코드. 비우면 잡을 수 있는 가장 높은 물체 |
| `cell_layout` | `current` | 실물 배치와 `real.launch.py`, `real_pick.launch.py`의 선택값을 일치시킨다. `vertical`, `vertical_compact`, `vertical_refill`도 선택할 수 있다 |
| `scan_pose` | `auto` | 수직 배치에서는 같은 이름의 자세를 쓰고, 그 외에는 `scan`을 쓴다. `scan_high`도 별도로 선택할 수 있다 |
| `clearance` | `0.02` | `hover`: 손가락 끝과 윗면 사이 거리 (m). 다음 실행은 `scan` 자세로 돌아가 시작한다 |
| `views` | `-1` | 자동 설정에서는 수직 자세로 스티커를 판독할 때 최대 3장, 그 외에는 2장을 촬영한다. 1~4로 지정하거나 0으로 검사를 생략할 수 있다. 검출기가 없으면 `load`는 입력 라벨을 사용한다 |
| `view_hold` | `2.0` | `inspect`: 방향마다 멈추는 초. 스티커 학습 사진 촬영 때 늘린다 |
| `wrist_speed` | `0.8` | 직접 손목 회전의 코사인 속도 프로파일에서 목표 최대 속도(rad/s) |
| `cable_range_deg` | `150,115,140,125,105,150` | 베이스, 어깨, 팔꿈치, 손목 1~3 순서의 허용 편차(±°). 수직 자세는 원래의 `vertical`이 기준이고, 그 외에는 `scan`이 기준이다 |
| `cable_travel_deg` | `180.0` | 한 경로에서 관절 하나가 왕복을 포함해 움직일 수 있는 누적 각도(°) |
| `velocity_scaling` / `cartesian_scaling` | `0.15` / `0.1` | 이동 속도 비율 |
| `count` | `1` | `load`: 이번 실행에서 적재할 개수 (0이면 아무것도 안 함) |
| `labels` / `label` | (빈 값) / N | `load`: 코드별 라벨(`"B6=H,C3=F"`), 나머지는 `label`. 스티커 검출기가 있고 `views` ≥ 1이면 검사 결과를 쓴다 |
| `reset_pallet` | `false` | `load`에서 저장된 파렛트 상태를 비운다. 실물 파렛트를 비운 뒤 쓴다. `current`는 `data/real/pallet_state.json`, 수직 배치는 `data/real/pallet_state_<배치 이름>.json`을 쓴다 |

`load`는 H → N → ? → F, 같은 라벨은 높은 것부터 집어 패킹 규칙에 맞는 자리에 놓고, 놓은 물체를 MoveIt 장면에 등록하며
파렛트 상태를 배치별로 저장해 다음 실행에서 이어서 쌓는다. 시작할 때 지정된 스캔 자세로 간다.
수직 자세에서는 복귀 실패 시 팔을 세우는 자동 우회 동작을 하지 않는다.
범위 밖에서 시작하는 명시적 `mode:=unwind`는 이미 벗어난 관절이 범위 안으로 돌아오는 방향만 허용한다.

실물 노드는 MoveIt 경로를 계획한 후 관절 범위와 누적 회전량을 검사하고 통과한 경로를 실행한다.
직선 이동과 손목 회전도 전송 전에 검사한다. 거부된 운반 경로는 기존 경로 재계획이나 다른 적재 자리 탐색으로 이어진다.
기본 각도는 초기 소프트웨어 설정이다. 실제 케이블 길이와 고정 위치에 맞춰 빈 그리퍼로 접근·파렛트 모서리·검사·복귀
경로를 저속 확인한 뒤 범위를 조정한다.

`inspect`는 스티커 검출기가 `/front_camera/detections_2d`(`vision_msgs/Detection2DArray`, `class_id` `label_H`/`label_F`,
점수 0.9 이상이면 판정 신뢰)로 결과를 내보내면 라벨을 판정한다. 검사에서 라벨을 확정할 수 없으면
`?`로 처리하고, 검출기가 없으면 각 방향에서 멈추기만 한다.

`target`을 비우면 잡을 수 있는 물체 중 가장 높은 것을 고른다. 인식된 물체에 목표가 없으면 움직이지 않고 끝난다.
실물 상판에는 작업대 판이 없어서 `table_z:=-0.015`가 기본이다(`pick_demo`도 같은 파라미터를 받는다, 시뮬레이션 기본 0).

손목 D435i는 실물에서 CAD보다 광축 기준 180° 돌아가 장착되어 있다(`config/real/cameras.yaml`의 `optical_pose`, 2026-12-11).
위치는 hover로 잰 임시 보정값(x +40, y −10 mm)이다. 컬러 렌즈가 몸체 중앙이 아니라 긴 변 쪽에 있어 생긴 오차로,
hand-eye 캘리브레이션 결과가 나오면 그 값으로 바꾼다.
카메라 노드는 시작할 때마다 자동 노출·레이저 150을 다시 설정한다. 장치는 노드를 다시 띄워도 이전 설정을 유지하고,
남아 있던 수동 노출(20000 µs) 때문에 검은 물체 윗면이 16 mm 낮게 측정된 적이 있다.

### 문제 해결

| 증상 | 원인과 조치 |
| --- | --- |
| `speed_slider_mask ... controlled by another RTDE client` | 다른 PC의 드라이버가 로봇에 붙어 있다. 그쪽을 끈다 |
| Plan은 되는데 Execute가 20초 뒤 실패 | 펜던트가 Local 모드라 제어 프로그램이 안 돈다. 오른쪽 위 아이콘으로 Remote Control, 필요하면 `ros2 service call /io_and_status_controller/resend_robot_program std_srvs/srv/Trigger` |
| 그리퍼 로그 `IOException ... No such file or directory` | udev 규칙(`/dev/robot/dh_ag95_gripper`)이 없거나 `dialout` 그룹이 아니다(재로그인 필요) |
| `serial number 263822070496 is NOT found` | 손목 카메라 연결 끊김. dmesg에는 ASIC 시리얼이 찍힌다: 손목 261643061543, 고정 253243061791 |
| 깊이에서 물체가 납작하게 나옴 | 카메라 설정이 장치에 남았거나 적외선 스트림이 열림. `real.launch.py`를 다시 띄운다(실행 중에 프리셋을 바꾸면 깊이가 멈춘다) |
| 검사 중 `turn wrist: controller error -4` | 손목 회전이 너무 빠르다. `wrist_speed`를 낮춘다(기본 0.8) |
| `librealsense2.so.2.58: cannot open` | `~/realsense_ws`를 source하지 않았다 |
| `Frames didn't arrived within 5 seconds` | 카메라가 USB 2로 연결됐다. USB 3 케이블·포트로 바꾼다 |
| 그리퍼 `/dev/robot/dh_ag95_gripper` 없음 | USB 어댑터 연결, udev 규칙, `dialout` 그룹(`src/ur5e_ros2/docs/` 가이드 "그리퍼 장치 고정") |
| 남의 노드·토픽이 보임 | `export ROS_LOCALHOST_ONLY=1`(UR 드라이버는 TCP 통신이라 영향 없음) |

## 작업대에 물체 13종 배치

`./run.sh --table`로 PDF 작업대(350 mm × 500 mm)에 13종을 모두 올린 장면을 연다.
기존 전시 예시는 `./run.sh`, 기존 소량 배치는 `./run.sh --batch 1`로 실행한다.
작업대 치수는 동일하며 정해진 좌표에 한 층으로 배치했다.

## ROS 2 Humble과 MoveIt 2

워크스페이스 루트에서 실행한다.

```bash
source /opt/ros/humble/setup.bash
colcon build
source install/setup.bash
ros2 launch ur5e_ag95_moveit_config sim.launch.py
```

RViz MotionPlanning의 Planning Group에서 팔은 `ur_manipulator`, 그리퍼는 `gripper`를 선택하고 Plan & Execute를 실행한다.
팔의 TCP는 `ag95_grasp_link`이다. 그리퍼의 목표 위치는 `open`과 `closed` 또는 0~0.93 rad 구동 관절 목표로 지정한다.
MoveIt 2는 MuJoCo에서 받은 관절 상태를 표시하고, 팔 및 그리퍼 각각의 FollowJointTrajectory 액션으로 궤적을 전달한다.
작업대, 파렛트, 버퍼와 물체 포즈를 planning scene에 반영한다. MoveIt의 육각기둥 충돌 형상은 외접 원통으로 근사한다.
그리퍼 동작 명령은 빈 공간에서 관절 위치에 도달하는 기준으로 검증했다. 파지 시 허용 접촉 및 물체 부착은 별도로 구성해야 한다.
GUI 없이 실행하려면 launch에 `viewer:=false rviz:=false`를 붙인다.
MuJoCo와 rclpy를 함께 가져올 수 있는 Python 3.10 환경을 사용하며, 필요하면 `MUJOCO_PYTHON`으로 바꿀 수 있다.

## 기본 연습 세트 18개와 손목 장착 D435i

PDF 9쪽 기본 연습 세트의 종류별 수량과 라벨 배정을 반영했다. 일반(N) 10개,
중량물(H) 4개, 취급주의(F) 4개이며, 스티커 면은 시드로 선택한다. 18개를
한 번에 확인할 수 있도록 다섯 물체를 다른 물체 위에 올렸다. 물체마다 고유한
이름이 있고 MoveIt 충돌 장면에 각각 등록된다.

```bash
./run.sh --basic
./run.sh --basic --camera-view
```

`sim.launch.py`의 기본 장면은 이 18개 배치다. 기존 13종 작업대 배치는
`layout:=table`로 선택할 수 있다. `seed:=7` 같은 인수로 스티커 면을 바꿀 수 있다.

손목에는 일체형 AG95 베이스·브래킷(`ag95_camera_bracket.stl`)과 D435i
(`d435i_wrist.stl`) CAD를 사용한다. 플랜지 장착면을 정렬하고 45 mm 체결 홀에
카메라를 맞췄다. 렌즈는 AG95 베이스 기준 `(0, -103.5, 30.05)` mm의 전면
중심으로 근사한다. MuJoCo와 MoveIt은 같은 충돌 근사 형상을 사용한다.
실물 장착 후에는 eye-in-hand 캘리브레이션으로 손목과 카메라 사이의 변환을 구한다.

MoveIt 실행과 `--basic --camera-view`는 작업대를 수직으로 내려다보는
`scan` 자세에서 시작한다. 카메라의 작업대 기준 초기 높이는 약 0.69 m다.
RViz의 `ur_manipulator`에서 `scan`을 목표 자세로 지정할 수 있다.

640 × 360 컬러와 정렬 깊이 프레임은 광학 좌표계와 타임스탬프를 공유한다.
같은 시각의 관절 상태로 TF를 계산하므로 로봇이 움직인 뒤에도 카메라 좌표를
`world`로 변환할 수 있다. 영상은 구독 중에 약 10 Hz로 렌더링하며,
깊이 값은 `16UC1`의 mm 단위다.

| ROS 2 토픽 | 데이터 |
| --- | --- |
| `/camera/camera/color/image_raw` | RGB 영상 |
| `/camera/camera/color/camera_info` | 컬러 내부 파라미터 |
| `/camera/camera/aligned_depth_to_color/image_raw` | 컬러에 정렬된 깊이 |
| `/camera/camera/aligned_depth_to_color/camera_info` | 깊이 내부 파라미터 |
| `/tf_static` | `d435_mount` → `camera_color_optical_frame` 고정 변환 |
| `/tf` | `world`에서 UR5e 관절을 거치는 동적 변환 |

ROS 2 launch에서 `rgbd:=false`로 영상 발행을 끌 수 있다. 가상 카메라는
D435 색상 시야를 근사하는 핀홀 모델로, 실제 스테레오 측정 잡음과 미검출을
재현하지 않는다. 실물 D435 연결과 AnyGrasp 추론은 이 구성에 포함되지 않는다.

RViz에서 MoveIt과 RGB 패널을 동시에 초기화할 때 발생한 시작 충돌을 피하기 위해
`D435 RGB` 패널은 꺼진 상태로 시작한다. 영상은 다른 터미널에서 별도로 확인할 수 있다.

```bash
ros2 run rqt_image_view rqt_image_view /camera/camera/color/image_raw
```

RViz의 RGB 패널을 수동으로 켤 때는 **Topic → Reliability Policy → Best Effort**를 사용한다.
카메라는 Best Effort로 발행한다. Reliable 구독에서는 토픽 이름이 보여도 영상은 전달되지 않는다.

## AnyGrasp 파지 후보

MoveIt과 MuJoCo를 실행하면서 손목 D435의 입력을 확인한다.

```bash
ros2 launch ur5e_ag95_moveit_config sim.launch.py anygrasp:=cloud
```

UR5e를 `scan` 자세에 두고 정지한 상태에서 다른 터미널에서 검출을 요청한다.

```bash
ros2 service call /anygrasp/detect std_srvs/srv/Trigger '{}'
```

RViz에서 **AnyGrasp input cloud**를 켜면 작업대의 점군을 볼 수 있다. `cloud`는
SDK 없이 센서와 좌표 변환을 점검하는 모드다. 깊이 영상과 CameraInfo의 타임스탬프를
맞추고, 같은 시각의 카메라 TF를 사용한다.

추론은 [공식 AnyGrasp SDK](https://github.com/graspnet/anygrasp_sdk)를 준비한 뒤 실행한다.
SDK의 `grasp_detection`에 Python 버전에 맞는 `gsnet.so`와
[등록한 라이선스](https://github.com/graspnet/anygrasp_sdk/tree/main/license_registration)를
`license/`로 넣고, 모델 체크포인트 경로를 지정한다. `ANYGRASP_PYTHON`은
SDK의 CUDA 의존성과 ROS 2 Humble의 rclpy를 같은 환경에서 불러올 수 있는 Python 3.10을 가리킨다.

```bash
ANYGRASP_PYTHON=/path/to/python3.10 ros2 launch ur5e_ag95_moveit_config sim.launch.py \
  anygrasp:=sdk anygrasp_sdk_dir:=/path/to/anygrasp_sdk/grasp_detection \
  anygrasp_checkpoint:=/path/to/checkpoint.tar
```

동일한 `/anygrasp/detect` 호출로 후보를 생성한다. RViz에는 최대 10개 후보가
`/anygrasp/markers`에 표시되고, `/anygrasp/grasp_poses`의 `PoseArray`에는
촬영 시점의 월드 좌표로 변환한 AnyGrasp 손가락 끝 중심이 점수 순으로 들어간다.
윗방향에서 내려오는 접근을 기준으로 하고, AG95의 95 mm 개방에 3 mm 여유를 둔다.
후보 좌표축은 AnyGrasp 규약(+X 접근, Y 개폐)을 따르며, MoveIt 실행 전에는
AG95 TCP 보정과 로봇의 IK·충돌·접근 경로 검사가 필요하다.

## Table_Plus 플레이트 장착

테이블 모델은 `Table_Plus_Front_D435i.stl`(원본 CAD 메시, 550만 삼각형)이다. 테이블 끝에
D435i를 단 기둥이 추가된 버전이며, 이전 `Table_Plus.stl`과 `stl/table/Table_Plus.step`도 보존한다.
`Table_Plus_Front_D435i.stl`은 바닥이 Z = 0이고, 이전 `Table_Plus.stl`보다 770 mm 높은 좌표계다.
두 STL(각 250 MB 이상)은 GitHub 용량 제한 때문에 레포에 없다. 시뮬레이션은 줄인 메시(`src/pbl_cell/assets`)만 쓰므로
실행에는 필요 없고, 메시를 다시 만들 때만 원본 STL을 팀 드라이브 등에서 받아 워크스페이스 루트에 둔다.
이 좌표계(mm)의 `(0, -415, 800.00016)`은 플레이트 윗면에 있는 안쪽 장착 구멍 네 개의 중심이다.
이 점을 월드 원점으로 삼고 테이블 긴 변이 월드 X축을 향하도록 배치했다. UR5e 베이스는 이 점 위에
고정된다. 변환은 월드 = ((Y + 415), −X, Z − 800.00016) / 1000이다.

MuJoCo와 RViz는 원본에서 만든 다음 메시를 쓴다(`src/pbl_cell/assets`).

| 파일 | 내용 |
| --- | --- |
| `Table_Plus_Front_D435i_frame.stl` | 테이블·다리·카메라 기둥, 9만 삼각형으로 경량화 |
| `Table_Plus_Front_D435i_camera.stl` | D435i 본체와 브래킷(원본 해상도, 어두운 색으로 표시) |
| `Table_Plus_ur5e_plate.stl` | 구멍을 보존한 UR5e 플레이트(새 CAD에서도 같은 부품임을 확인) |

CAD를 바꾸면 다시 만든다(약 2분 30초, 메모리 약 15 GB).

```bash
/home/taehyun/venvs/fr5_mujoco/bin/python src/pbl_cell/tools/table_meshes.py \
    Table_Plus_Front_D435i.stl src/pbl_cell/assets
```

앞쪽 D435i는 월드 약 (1.093, 0.005, 0.510) m(본체 중심)에 있고, 로봇 쪽(−X)을 향해 45° 아래로
기울어져 있다. 광축은 작업대의 x ≈ 0.58 m에 닿는다.

시뮬레이션에도 같은 자리에 고정 카메라 `front_d435i_color`를 두었다(렌즈는 하우징 앞면,
1280×720, 세로 화각 42°, D435i 컬러 기준). 컬러 센서가 하우징 안에서 옆으로 치우친 정도는
모델에 넣지 않았으므로 실물은 캘리브레이션 값으로 바꾼다. 손목 카메라와 같은 형식으로 발행한다.

| 토픽·프레임 | 내용 |
| --- | --- |
| `/front_camera/camera/color/image_raw`, `.../color/camera_info` | 컬러 1280×720, 약 5 Hz (구독할 때만 렌더링) |
| `/front_camera/camera/aligned_depth_to_color/image_raw` | 컬러에 정렬된 깊이 (구독할 때만) |
| `front_camera_color_optical_frame` | `world` 기준 정적 TF |

RViz에 **Front D435i RGB (fixed)** 영상이 표시된다. 작업대 위 물체의 윗면 라벨이 보인다
(랜덤 배치 100장면에서 라벨 98.6%가 95% 이상 보임, 라벨 크기 27~43 px).
기둥은 MoveIt 충돌 검사용 상자 하나(`front_d435i_mast`, X 1.015~1.170 m, Y ±0.045 m,
Z −0.075~0.555 m)로 근사한다.

테이블 상판과 플레이트의 접촉 및 MoveIt 충돌 검사는 상자 형상으로 근사한다.
CAD 상판과 플레이트 높이 차이인 15 mm를 작업대 높이로 보정했으며, 작업대 윗면,
물체 배치, 카메라 스캔 자세는 기존 좌표를 사용한다.

흰 표시 쪽 짧은 변에서 보았을 때 왼쪽(+Y)에는 Table_Plus와 똑같은 프로파일 테이블(기둥·플레이트 없음)이 있다
(2026-12-09, 이전의 530×720 mm 보조 테이블 대신). 긴 변끼리 맞닿고 양 끝이 맞춰져 있어 상판은
X −184~1014, Y 300~900 mm, 윗면 Z −15 mm다. 화면에는 기둥 없는 `Table_Plus_frame.stl`을 Y로 600 mm 옮겨
그리고, 접촉과 MoveIt 충돌은 상판 상자(`left_table_deck`)로 한다. 파렛트와 N·F 버퍼가 이 테이블 위에 있다.

## 시뮬레이션 물체와 물리 설정

- 물체는 실물처럼 **흰색 또는 검은색 PLA**다(무광에 가까운 재질). 색은 시드와 물체 이름으로 정해지며, 배치·라벨에는 영향을 주지 않는다.
- 로봇 몸체에 중력 보상(`gravcomp`)을 넣었다. 실제 UR5e 제어기는 중력을 상쇄해 0.1 mm 안으로 따라가지만, 시뮬레이션 팔은 보상 없이 자기 무게로 8~12 mm 처졌다.
- 접촉은 elliptic 마찰 원뿔, `impratio` 10, `noslip_iterations` 5를 쓴다. 기본 설정에서는 잡은 물체가 계속 미끄러졌다(5초에 13~30 mm). 지금은 0.6 kg 물체를 10초 들어도 1.3 mm 이하다.
- 그리퍼 힘은 4 N·m(패드 사이 약 40 N)이다. 이전 1.2 N·m은 약 12 N이라 600 g 물체를 들 수 없었다. 실물 AG95는 45~160 N이다.
- 브리지는 실제 패드 사이 간격을 `/gripper/opening`(`std_msgs/Float64`, m)으로 발행한다. 부하가 걸리면 AG95 링크 관절들이 서로 어긋나서, 구동 관절 각도만으로는 간격이 최대 8 mm 크게 계산되기 때문이다. 실물 그리퍼 드라이버도 같은 토픽으로 측정 간격을 내면 된다.
- 양쪽 손가락이 모두 닿은 물체는 MoveIt에 **그리퍼에 붙은 물체**로 알린다. 그래서 들고 옮기는 경로를 그 물체까지 포함해 계획한다. 장면은 바뀐 것만 보낸다. 매번 다시 보내면 MoveIt이 실행 중인 경로를 무효로 판단해 팔을 세웠다.
- 같은 컨트롤러에 새 궤적 목표가 오면 이전 목표를 대체한다. 거절하면 취소 뒤 MoveIt이 멈춰 버렸다.
- 시뮬레이션 시간은 벽시계를 따라간다. 카메라 렌더링이 소프트웨어 EGL에서 컬러 약 50 ms, 깊이 약 15 ms라 10 ms 제어 주기 하나에 들어가지 않는다. 한 번에 한 주기씩만 진행하면 시뮬레이션이 실제보다 느려져 MoveIt이 궤적 시간 초과(-6)로 동작을 멈췄다(카메라 창을 켜면 컬러 렌더링이 추가돼 재현됨). 지금은 늦어진 만큼 물리 계산을 몰아서 한다(10 ms 물리는 약 0.3 ms). 0.5초 넘게 늦으면 그 시간은 버린다. PC가 바빠 시뮬레이션이 느려져도 동작이 멈추지 않도록 MoveIt 실행 시간 허용을 계획 시간의 3배로 했다(`sim.launch.py`, 시뮬레이션 전용).

## 깊이 기반 물체 인식 (`pbl_perception`)

물체의 카탈로그 코드, 윗면 중심, 그리퍼 닫힘 방향을 구한다. 방법은 두 가지다.

| `detector` | 입력 | 라벨(N·H·F) | 설명 |
| --- | --- | --- | --- |
| `depth` (기본) | 깊이만 | 없음 | YOLO 없이 CV 처리만으로 물체를 찾는다. [segmentation.py](../src/pbl_perception/pbl_perception/segmentation.py) |
| `boxes` | 깊이 + 2D 박스 | 있음 | YOLO 박스(시뮬레이션에서는 세그멘테이션으로 만든 정답 박스)로 물체를 고른다. [geometry.py](../src/pbl_perception/pbl_perception/geometry.py) |

### 랜덤 작업대 배치

`layout:=random`은 기본 18개 세트에서 4~6개를 뽑아 작업대에 한 층으로 놓는다.
위치, 수직축 회전, 라벨(N·H·F), 색(흰·검)은 시드로 바뀐다. 모든 배치에서 N은 스티커 없이 표시하고,
H·F는 실물 디자인 10종(`src/pbl_cell/labels/`, 사진 `docs/labels/`에서 오려 냄) 중 하나를
윗면·바닥면·35 mm 이상 옆면·원통 곡면 중 한 곳에 90° 단위로 돌려 붙인다.
물체 사이 간격은 15 mm 이상이다.

```bash
./run.sh --random --seed 7 --camera-view
```

### 실행

```bash
ros2 launch ur5e_ag95_moveit_config sim.launch.py layout:=random seed:=7 perception:=true
# 로봇을 scan 자세에 멈춘 상태에서
ros2 service call /pbl/perception/detect std_srvs/srv/Trigger '{}'
```

`detector:=boxes`로 박스 방식을 쓸 수 있다. 서비스는 같은 카메라 자세에서 받은
최근 5프레임의 깊이를 픽셀별 중앙값으로 합친 뒤 계산한다. 시뮬레이션 깊이에는 기본으로
D435와 비슷한 잡음을 더한다(`depth_noise:=false`로 끔). RViz의 **Detected objects**에
물체(라벨이 없으면 형상 색: 박스 하늘색, 원통 노랑, 육각 초록), 흰색 닫힘 방향 선,
코드가 표시된다.

| 토픽·서비스 | 형식 | 내용 |
| --- | --- | --- |
| `/pbl/detections_2d` (`boxes`일 때 입력) | `vision_msgs/Detection2DArray` | 컬러 영상의 2D 박스. `class_id`는 `box`, `cylinder`, `hex`, `label_N`, `label_H`, `label_F` |
| `/pbl/objects` | `pbl_interfaces/DetectedObjectArray` | `world` 기준 물체 목록 |
| `/pbl/objects/markers` | `visualization_msgs/MarkerArray` | RViz 표시 |
| `/pbl/perception/detect` | `std_srvs/Trigger` | 한 번 인식하고 결과를 발행 |
| `/pbl/perception/debug_image` | `sensor_msgs/Image` (bgr8) | 카메라 창 영상(아래) |

`DetectedObject.pose`의 위치는 **윗면 중심**이고, 자세는 수직축 회전만 있으며
+X축이 그리퍼 **닫힘 방향**이다. 박스는 짧은 변, 육각기둥은 대변 방향이다.
`yaw_symmetry`(박스 π, 정사각 박스 π/2, 육각 π/3, 원통 0 = 임의)만큼 돌려도 같은
파지이다. 파지 폭은 측정값이 아니라 카탈로그 값(`grasp_width`)을 쓴다.
`accepted`가 false면 크기가 카탈로그와 맞지 않는 것이니 잡지 않는다.

### 카메라 창

`perception:=true`이면 `rqt_image_view` 창이 함께 뜬다(`camera_view:=false`로 끔).
인식 노드가 `/pbl/perception/debug_image`로 네 화면(위: 손목 카메라, 아래: 고정 카메라)을 붙여 보낸다.

- **왼쪽 (실시간)**: 손목 카메라 컬러 영상 위에 **마지막 인식 결과**를 현재 카메라 위치로
  투영해 그린다. 윗면 윤곽(박스 하늘색, 원통 노랑, 육각 초록, 거부 빨강), 코드와 파지 폭,
  노란 선은 그리퍼 닫힘 방향, 회색 사각형은 인식 영역이다. 로봇이 움직여도 물체 위치에 맞게
  따라간다. 집어 간 물체의 윤곽은 다음 인식 때까지 남는다.
- **오른쪽 (마지막 인식 때)**: depth 처리 과정이다. 작업대 기준 높이를 색으로(어두움 = 작업대,
  밝을수록 높음), 경계로 판단해 뺀 픽셀을 흰색으로, 찾은 윗면을 초록(수락)·빨강(거부)으로
  칠한다. 글자는 코드, 윗면 높이 `h`(mm), 카탈로그 정합 오차 `e`(작을수록 잘 맞음)다.

- **아래 줄 (고정 카메라, 실시간)**: 기둥에 단 D435i 영상이다. 왼쪽은 전체 화면, 오른쪽은
  라벨 검사 위치(`inspection_centre`, 0.84, 0, 0.30) 둘레를 원래 해상도로 확대한 것이다(왼쪽의 흰
  사각형). 스티커 검출을 상자로 그린다: 빨강 H, 주황 F, 회색은 일부만 보여 읽을 수 없는 스티커(`?`).
  숫자는 검출 점수(0.9 이상이면 읽음)다. 오른쪽 위 글은 집기 데모가 `/pbl/labels/status`로 보내는
  진행 상황이다(예: `C1 view 1/4: ?`, `B6: label H (inspection)`). 끄려면 인식 노드의
  `front_view` 파라미터를 false로 한다.

창은 인식이 처음 불릴 때까지 오른쪽 위가 비어 있다. 그림 함수는
[debug_view.py](../src/pbl_perception/pbl_perception/debug_view.py)에 있고 ROS 없이 쓸 수 있다.

### `depth` 방식 처리 순서

1. 모든 깊이 픽셀을 `world` 3D 점으로 바꾸고, 작업 영역(작업대 + 20 mm) 안에서 작업대보다 10 mm 이상 높은 점만 남긴다.
2. 높이가 급하게 변하는 픽셀(옆면, 물체 경계)을 뺀다. 그러면 높이가 다른 물체가 이미지에서 맞닿아 있어도 서로 떨어진다. 기준값은 작업대 잡음의 4배(최소 8 mm, 최대 25 mm)다. 잡음은 주변 9×9 픽셀이 모두 작업대 높이인 곳에서만 잰다. 물체 가장자리나 작업대 판 끝의 단차가 섞이면 잡음이 크게 잡히고, 물체가 촘촘한 작업대에서는 기준이 0.27 m까지 올라 이웃 물체가 하나로 합쳐졌다(2026-11-28 수정).
3. 남은 평평한 영역마다 가장 많이 나오는 높이를 윗면 높이로 잡는다. 그 높이 ±8 mm의 점을 다시 모아 윗면을 복원한다(2단계에서 깎인 가장자리 포함).
4. 너무 작거나 주변보다 낮은 후보(높은 윗면 옆에 붙은 옆면 조각)는 버린다. 둘레의 35% 넘게 더 높으면 옆면 조각으로 본다. 키 큰 물체와 5~10 mm 떨어진 낮은 물체는 둘레의 약 25%에서 이웃의 옆면이 보이므로 그보다 크게 잡았다.
5. 윗면의 **방향별 폭**(0~179°, 1° 간격)을 재서 13종의 이론 폭 곡선과 비교한다. 이론 곡선은 대칭 주기만큼 돌려 가며 맞춘다. 박스는 방향에 따라 폭이 크게 변하고, 육각은 60°마다 15% 변하며, 원통은 일정하다. 그래서 형상과 코드가 한 번에 정해진다.
6. 중심과 닫힘 방향(폭이 가장 좁은 방향)은 `boxes` 방식과 같은 방법으로 구한다.

`boxes` 방식은 2D 박스 가운데의 최빈 높이로 윗면을 잡고, 같은 형상 안에서 길이·폭·높이로 코드를 고르며, 스티커 박스를 윗면에 있는 물체에 붙인다.

### 오프라인 정확도 평가

ROS 없이 MuJoCo에서 랜덤 배치를 반복해 참값과 비교한다. 검은 PLA는 적외선 반사가
약하다고 보고 잡음 1.6배, 구멍 4%를 더한다.

```bash
MUJOCO_GL=egl /home/taehyun/venvs/fr5_mujoco/bin/python src/pbl_perception/tools/eval_sim.py --trials 100
# 옵션: --detector depth|boxes, --no-noise, --noise-scale 3, --frames 1, --gap 3, --debug-dir <폴더>
```

**STL 치수 결과 (2026-11-30, 각 100장면, 493개)**. 물체가 작아져 B5(76×56×45)와 B2(80×42×45), B2와 B1,
B6(60×60×110)과 C3(Ø72×110)가 가까워졌다. 측정한 윗면은 모서리가 둥글게 깎여(B5 대각 94 mm가 88~91 mm로 잼)
처음에는 `depth` 코드 정답이 97.2%였다(B5→B2 7건, B2→B1 4건, B6→C3 3건). 그래서 카탈로그 폭 곡선을 모서리 반경
둥글린 모양에서 만든다(`catalog.CORNER_RADIUS`). 처음엔 5 mm(3·5·7 mm 모두 100%)였고, 2026-12-11 실물 D435i가 모서리를 더 둥글게 재서(실물 B6이 C3로 판정) 10 mm로 바꿨다(시뮬레이션 기본 잡음 100% 유지, 잡음 3배·1프레임 코드 89.5% → 90.5%).

| 방식 | 조건 | 찾음 | 코드 정답 | XY 오차 mm (평균/최대) | 닫힘 방향 오차 ° (평균/최대) | 없는 물체 수락 |
| --- | --- | --- | --- | --- | --- | --- |
| depth | 기본 잡음, 5프레임, 간격 15 mm 이상 | 100% | 100% (반경 없이 97.2%) | 0.8 / 2.3 | 0.8 / 4.6 | 0 |
| depth | 간격 3 mm 이상 | 100% | 100% | 0.8 / 2.3 | 0.8 / 6.8 | 0 |
| depth | 잡음 3배, 1프레임 | 90.7% | 88.2% (흰 99.6%, 검 78.9%; 반경 없이 82.4%) | 1.1 / 11.3 | 2.3 / 42.8 | 0 |
| boxes | 기본 잡음, 5프레임 | 100% | 100% | 0.8 / 2.1 | 0.7 / 5.4 | 0 |

촘촘한 `table` 배치(13종, seed 42): 기본 잡음 3회 모두 13/13. 잡음 3배·1프레임에서는 3회 중 1~2개를 틀렸다
(B6→C3, C4→H2, B5→C4)·1회 B6 놓침. 잡음이 아주 큰 경우 이전 치수(찾음 96.7%, 코드 94.3%)보다 나빠졌다. 작은 검은
물체가 특히 그렇다. 여러 프레임을 합치고, 집은 뒤 손가락 간격으로 확인한다.

이전 PDF 치수 결과 (2026-11-28, 각 100장면, 잡음 측정 수정 후). `depth` 방식은 YOLO 없이 실제로 돌린 결과다.
`boxes` 방식은 시뮬레이션 정답 박스(±4 px)를 넣은 결과라 YOLO 오차가 빠져 있다.

| 방식 | 조건 | 물체 수 | 찾음 | 코드 정답 | XY 오차 mm (평균/최대) | 닫힘 방향 오차 ° (평균/최대) | 없는 물체 수락 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| depth | 기본 잡음, 5프레임, 간격 15 mm 이상 | 490 | 100% | 100% | 0.7 / 1.9 | 0.5 / 4.1 | 0 |
| depth | 간격 3 mm 이상 | 490 | 100% | 100% | 0.7 / 1.9 | 0.6 / 4.1 | 0 |
| depth | 잡음 3배, 1프레임 | 490 | 96.7% | 94.3% (흰 100%, 검 89.6%) | 1.1 / 19.2 | 2.4 / 73.3 | 0 |
| boxes | 기본 잡음, 5프레임 | 490 | 100% | 100% (라벨 100%) | 0.7 / 1.9 | 0.6 / 3.1 | 0 |

촘촘한 배치(`layout:=table`, 13종, 물체 간격 7.5~15 mm, 1장면): 기본 잡음에서 13개 모두 찾음
(수정 전 9개). 잡음 3배·1프레임에서는 11개를 찾고 검은 B4·C4를 놓쳤으며, 물체가 없는 자리에서 B1 하나를
잘못 수락했다. 랜덤 배치의 간격 조건은 최소값이라 실제로 그만큼 붙는 경우는 드물다.
촘촘한 경우는 `table` 배치로 확인한다.

측정 크기는 카탈로그보다 평균 1 mm 작다. 장면당 계산 시간은 평균 약 0.5초, 최대 약 1.5초다(이 노트북).

### 한계

- **라벨(N·H·F)은 `depth` 방식으로 읽지 못한다.** 컬러 영상에서 스티커를 읽어야 한다(YOLO 또는 색 분류).
- 잡음이 아주 큰 1프레임 조건에서는 **검은 물체**를 더 작은 물체로 잘못 판별하는 경우가 있다. 여러 프레임을 합쳐 쓰고, 집은 뒤 손가락 간격으로 확인한다([집기 데모](#집기-데모-pbl_task) 참고).
- **높이가 같은 물체가 몇 mm 안으로 붙어 있으면** 윗면이 하나로 합쳐져 거부된다. 다른 물체를 먼저 집은 뒤 다시 인식한다.
- 잡음이 아주 크고 물체가 촘촘하면 없는 물체를 수락할 수 있다(`table` 배치, 잡음 3배·1프레임에서 B1 1건). 잘못 집으면 손가락 간격 확인에서 걸러진다.
- 높이는 작업대 윗면 기준이라, 다른 물체 위에 놓인 물체(`layout:=basic`의 쌓인 5개)는 높이가 틀린다. 미션 공급은 한 층이다.
- 시뮬레이션 잡음은 근사이다. 실물 데이터로 `top_band`, `max_match_error`, 급경사 기준을 다시 맞춘다. 실물 카메라 장착 후에는 `table_z`와 손목-카메라 변환을 측정값으로 바꾼다.

## 집기 데모 (`pbl_task`)

`depth` 인식으로 물체를 찾아 하나씩 집고, 라벨을 읽어 H는 파렛트 바닥에, 버퍼에 분류한 물체는 `?` → N → F 순서로 적재한다.
MoveIt을 통해 움직이므로 같은 노드로 실물 로봇도 움직일 수 있다.

### 분류 후 적재 (`flow:=sort`, 기본)

이 데모의 `feed`는 18개 리허설 세트를 공급한다. 먼저 분류한 뒤 버퍼의 물체를 적재한다.

1. **분류**: 들어오는 물체를 하나씩 집어 라벨을 읽는다. scan 자세에서 **손목 카메라나 고정 카메라에
   H 스티커가 보이는 물체를 먼저 집는다**(집기 전 검사 없이 바로 파렛트로).
   - H → 바로 파렛트 바닥(H는 파렛트에 닿아야 하므로 먼저 넣는다)
   - N → 이미 놓인 물체 **위에** 놓을 자리가 있으면 바로 파렛트(상판은 H를 위해 비워 둠), 없으면 **N 버퍼**
   - F → **F 버퍼**. 파렛트에서는 층에 관계없이 놓을 수 있으며, F 위의 적재는 금지
   - `?`(H 또는 F인데 못 읽음) → **F 버퍼**
   (`direct_n:=false`면 N도 먼저 버퍼로 보낸다.)
   작업대가 `feed_wait`(8초) 동안 비어 있거나 `total_objects`개를 분류하면 끝난다.
2. **적재**: `?`(F 버퍼에 있음, 바닥에 닿아야 하고 위에 아무것도 없어야 함) → N 버퍼 → F 버퍼 순서로
   파렛트에 넣는다. F를 마지막에 넣어 F 위에 아무것도 올라가지 않게 한다. **N은 바닥 면적이 큰 것부터**
   넣는다(팀 결정, `packing.N_ORDERS`). F의 순서(큰 것/높은 것 먼저)와 "바닥부터 채울지, 쌓을 수 있으면
   먼저 쌓을지"는 적재 전에 파렛트 복사본으로 계산해 가장 많이 들어가는 것을 고른다(`packing.plan`, 1초 안팎).

버퍼는 왼쪽 테이블(+Y)의 파렛트 옆에 둘이다(2026-12-09). 표면은 Z 0으로, 작업대 판처럼 상판 위 15 mm 판이다
(실물에도 15 mm 판을 깔거나 `TABLE_Z`를 바꾼다). 위치는 `n_buffer`, `f_buffer` 파라미터(월드 X min, X max, Y min,
Y max)와 [scene.py](../src/pbl_cell/scene.py)의 `BUFFERS`를 함께 바꾼다.

| 버퍼 | X (mm) | Y (mm) | 크기 | 비고 |
| --- | --- | --- | --- | --- |
| N | 50 ~ 330 | 300 ~ 550 | 280×250 | 파렛트(X −180~20)와 30 mm 간격 |
| F (`?` 포함) | 330 ~ 490 | 300 ~ 440 | 160×140 | 버퍼 적재 단계에서 F를 마지막에 처리 |

위에서 내려 잡는 자세는 베이스에서 수평 0.63 m까지 나온다(어느 방향이든, TCP 높이 0~0.27 m, IK 계산).
물체 중심이 모서리에서 25 mm 이상 안쪽이면 버퍼 어디든 닿도록 크기를 정했다. 왼쪽 테이블은 로봇 뒤로 18 cm밖에
없어서(X −184 mm) 파렛트를 90° 돌려 그 모서리에 두고 버퍼를 +X 쪽에 붙였다. 이전 버퍼(로봇 오른쪽 −Y,
N 500×250 + F 250×250)는 실물 셀에 테이블이 없는 자리였다. `n_buffer_x_min_used`는 이제 쓰지 않는다(기본 −1).
운반 경로 계획이 실패하면 다음 자리를 최대 두 번 더 시도한다(파렛트·버퍼 모두).
버퍼가 차면 그 물체는 경고를 남기고 바로 파렛트에 넣는다(N·F·`?` 모두, 적재 규칙은 그대로 지킴). 파렛트에도 자리가 없을 때만 작업대에 되돌려 둔다.
파렛트에 자리가 없으면 버퍼에 남고 요약에 나온다.

### 파렛트 적재 (`packing.py`)

적재 대상은 팀 파렛트(300×200×40 mm, 벽 없음, **높이 제한 없음**, 위 "물체와 파렛트")다. 상판은
X −180~20, Y 300~600 mm(90° 돌림), 윗면 Z 25 mm다. 위치를 바꿀 때는
[scene.py](../src/pbl_cell/scene.py)의 `PALLET`, `PALLET_TOP`과 `pick_demo`의 `pallet`, `pallet_top` 파라미터를 함께 바꾼다.

파렛트를 5 mm 격자 높이맵으로 들고, 물체마다 규칙을 지키는 가장 낮은 자리를 찾는다. 같은 높이면
**상판 가장자리에 가까운 자리부터**(`fill='edges'`, 2026-12-03) 채운다. 줄 단위로 채울 때보다 남는 물체가
1.92개 → 1.15개로 줄었다(버퍼 경유만 할 때, 60회). 버퍼는 로봇에 가까운 줄부터, 작업대 쪽(X가 큰 쪽)부터 채운다.

| 규칙 | 내용 |
| --- | --- |
| H, `?` | 파렛트 바닥에만 |
| F, `?` | 위에 아무것도 올리지 않음 |
| 층 | 제한 없음(`max_layers:=0`, 기본값). 양수로 시험용 층수 제한 설정 가능 |
| 지지 | 아래 윗면이 평평하고(4 mm 안) 물체 바닥의 80% 이상을 받치며 중심이 받쳐짐. 원통은 원, 육각은 육각 모양으로 계산 |
| 간격 | 옆 물체와 5 mm 이상, 물체가 서는 면보다 높은 이웃이 붙어 있지 않음 |
| 손가락 | 놓을 때 벌린 그리퍼가 옆 물체에 닿지 않음(높이별 그리퍼 폭 `gripper.reach`) |

벽이 없으므로 손가락은 파렛트 밖으로 나가도 된다. 파렛트로 옮길 때는 물체 바닥이 파렛트의 가장 높은
곳보다 3 cm 위가 되도록 든다(버퍼·검사로 갈 때는 작업대 물체 높이 기준).

새 규칙용 오프라인 평가는 작업대 5개를 유지하며 13종과 N·H·F 라벨을 각각 균등하게 복원 추출한다.
세운 카탈로그 자세와 알려진 라벨을 사용해 H → N → F 우선순위로 직접 적재한다. 남은 작업대 물체를
하나도 놓을 수 없을 때의 적재 개수를 집계한다. 평가용 건수 상한에 도달한 시행은 별도로 표시한다.

```bash
python3 src/pbl_task/tools/packing_stream_eval.py --trials 30 --compare-3-layers
```

아래 `packing_eval.py` 명령과 표는 기존 18개 리허설과 당시의 F 최상층 직행 정책을 재현한다.

```bash
python3 src/pbl_task/tools/packing_eval.py --trials 30 --max-gap .095              # 300x200, 3층(기본)
python3 src/pbl_task/tools/packing_eval.py --trials 30 --max-gap .095 --layers 2   # 2층만
python3 src/pbl_task/tools/packing_eval.py --trials 30 --max-gap .095 --n-order search   # N 순서도 시험(예전 방식)
```

| 파렛트 | 층 | 18개 중 남는 물체 (평균, 최대) | 2층 / 3층에 놓인 수 (평균) | 가장 높은 곳 (상판 위, 평균 / 최대) |
| --- | --- | --- | --- | --- |
| 300×200 | 1 | 9.1, 10 | - | 109 / 110 mm |
| 300×200 | 2, N 큰 것 먼저 (60회) | 4.5, 6 | 5.9 / - | 173 / 220 mm |
| 300×200 | 3, 줄 단위, 버퍼 경유만 (12/03 전) | 1.9, 5 | 5.3 / 3.2 | 215 / 275 mm |
| 300×200 | 3, 가장자리부터, 버퍼 경유만 (`--no-direct`) | 1.15, 3 (18개 모두 26%) | - | - |
| 300×200 | **3, 가장자리부터 + N·F 바로 (기본, 60회)** | **1.28, 4** (18개 모두 20%, F 1.17, N 0.12) | 5.9 / 3.5 | 221 / 310 mm |

N·F를 바로 올리면 평균 0.13개가 더 남지만 버퍼 왕복이 3.5 + 0.7번 줄어 시간이 크게 준다.

**밀기 검사** (`tools/push_test.py`, MuJoCo, 위 계획대로 놓은 파렛트를 X·Y 네 방향으로 10 cm 밈, 60개 배치 × 4):

```bash
MUJOCO_GL=egl /home/taehyun/venvs/fr5_mujoco/bin/python src/pbl_task/tools/push_test.py --trials 60 --push-time 1.0
```

| 조건 | 넘어지거나 2 cm 넘게 밀린 물체가 있던 밀기 |
| --- | --- |
| 지지 80%(기본), 1초에 10 cm | **0/240** |
| 지지 80%(기본), 0.5초에 10 cm (세게) | 12/240. 모두 3층 더미 맨 위의 키 큰 물체(H3·H1·B4·C1) |
| + `slender_top`(키가 폭보다 큰 물체는 3층 금지) | 0/240, 대신 남는 물체 2.07개 |
| 지지 70% / 60% | 1초에도 14/240 / 놓기만 해도 60개 중 37개 배치에서 쓰러짐 |

그래서 지지 80%를 유지하고, 추가 안정 규칙(`slender_top`, `carry_support`)은 기본으로 끈다(물체 하나를 더 싣는 쪽이 이득).
실제 밀기 속도를 알면 다시 정한다.

물체 윗면 넓이 합(약 62 800 mm²)이 상판(60 000 mm²)보다 크다. 그래서 2층으로는 18개가 다 들어가지 않는다.
H는 바닥에만, F 위에는 아무것도 올리지 않는다는 규칙이 있고, 놓을 때 AG95 손가락이 옆 물체에 닿지 않을
틈도 필요하기 때문이다. 당시에는 팀 결정(2026-12-01)으로 3층까지 쌓았다. 평균 1.9개(대부분 F,
F 위에는 못 쌓으므로 F는 상판이나 N 더미 위 빈자리가 필요하다)가 남는다. 2층만 쓰려면 `max_layers:=2`.

**시뮬레이션 전체 시험 (2026-12-02, seed 13, 18개 공급, 3층, 화면 없이)**: 18개 모두 분류했고 작업대에 남은 물체는 없다.
라벨은 17개가 정답이고, 나머지 C3(H)는 스티커가 패드 옆에만 보여 `?`로 판정했다. 오답은 0개다. 파렛트에 **16개**(바닥 8, 2층 5, 3층 3)를
올렸고, F 2개(C2, B2)는 자리가 없어 F 버퍼에 남았다. 경로 재계획 1회, 실패 0회. 시간은 분류 1289초 + 적재 917초 = 2206초(약 37분)로
15분 제한을 크게 넘는다.

**2026-12-03 (시간 단축 + 적재 개선 후)**: 같은 seed 13이 **943초, 18개 모두 파렛트에**(바닥 8, 2층 6, 3층 4), 끝난 뒤 위치 모두 계획과
15 mm 안. seed 7·21·42는 901~941초, 16~17개. 남은 문제(가끔 놓침, 더미 건드림, N을 F로 읽음)는 [HANDOVER 3.5](handover/HANDOVER.md#35-시간-예산) 참고.
(이전 PDF 치수와 400×300 임시 파렛트에서는 2층으로 평균 1.4개가 남았다.)

**버퍼 자리 찾기 (2026-12-01)**: 두 버퍼는 파렛트와 같은 높이맵(`packing.Pallet`, 1층)을 하나로 쓰고, 각 버퍼는 그
안의 영역(`region`)이다. 손가락 여유를 **높이별로** 본다. AG95 링크는 위쪽에서만 넓게 벌어지는데, 예전 방식(`Area`)은
가장 넓은 폭(중심에서 8 cm)을 물체 높이와 상관없이 비워 둬서 F 버퍼(250×250)에 4개밖에 못 넣었다. seed 13 시험에서
못 읽은 `?` 5개와 F가 몰려 6개가 작업대에 남았다. 높이맵 하나를 같이 쓰므로 옆 버퍼 물체에도 손가락이 닿지 않는다.
버퍼 물체는 나중에 다시 집으므로, 새 물체는 **이미 있는 물체를 다시 집을 손가락 자리에도 들어가지 않는다**
(`keep_grip`, 파렛트는 다시 집지 않으므로 끔). 이것이 없을 때 seed 13에서 C2 옆에 C1·B6가 놓여 C2를 다시 집지 못했다.

| 버퍼 (오프라인, 30회) | 넣는 물체 | 넘침 평균 / 최대 |
| --- | --- | --- |
| N 500×250 | N 10개 | 0 / 0 |
| F 250×250 | H·F 8개 모두 못 읽음(`?`, 최악) | 1.1 / 3 (예전 방식 3.9 / 5) |

다시 집을 때 손가락이 이웃에 닿는 물체는 506개 중 0개다. 넘친 물체는 바로 파렛트로 간다.

시뮬레이터의 `layout:=feed`는 기본 18개 세트(H 4, F 4, N 10, 라벨과 순서는 seed마다 무작위)로
처음 4~6개를 작업대에 놓는다. 물체가 작업대를 떠나 파렛트·버퍼에 멈추면 1초 뒤 다음 물체를
빈 자리에 놓는다(작업자 역할, `/pbl/sim/feed`에 기록). 기다리는 물체는 바닥 멀리 있고 MoveIt 장면에는 없다.
데모가 **보충 신호** `/pbl/refill`(`std_msgs/Bool`, latched)을 보내면 공급기는 그 신호를 따른다. 작업대에서 집은 물체를
파렛트·버퍼 위로 옮기면 True(보충 OK, 카메라 창 오른쪽 위 초록), 로봇이 작업대로 돌아가기 전에 False(대기, 빨강)다.
True 뒤 최소 `refill_window`초(기본 3초)는 작업대로 가지 않는다. 실물에서는 작업자가 이 신호를 보고 한 개를 놓는다
([docs/PROJECT_RULES.md](PROJECT_RULES.md) 3-2절).

한 번에 띄우기 (시뮬레이터 + MoveIt + 인식 + 데모):

```bash
ros2 launch pbl_task sim_pick.launch.py                 # 18개 공급, 분류 후 적재, seed 7
ros2 launch pbl_task sim_pick.launch.py layout:=random flow:=direct   # 한 배치를 바로 파렛트에
ros2 launch pbl_task sim_pick.launch.py seed:=42 layout:=random place:=back
# 화면 없이 반복 시험 (데모가 끝나면 전부 종료)
ros2 launch pbl_task sim_pick.launch.py seed:=3 viewer:=false rviz:=false camera_view:=false shutdown_when_done:=true
```

| 인수 | 기본값 | 내용 |
| --- | --- | --- |
| `layout`, `seed` | `feed`, `7` | 작업대 배치. `feed`: 18개를 하나씩 공급, `random`: 한 배치 4~6개, `table`: 13종 한 층 |
| `cell_layout` | `current` | 작업 구역의 위치. `vertical_compact`, `vertical_refill`을 고르면 같은 이름의 자세로 시작한다 |
| `arm_trace` | (빈 값) | 시뮬레이션의 시간과 관절각 6개를 10 ms 간격으로 기록할 새 `.npy` 파일 경로. [거리와 각도 확인 방법](vertical_compact/README.md#선택과-재현-방법) |
| `scan_pose` | `auto` | 수직 배치에서는 같은 이름의 자세를 쓰고, 그 외에는 `scan`을 쓴다 |
| `views` | `-1` | 수직 자세에서 최대 3장, 그 외 최대 4장. 필요하면 1~4로 지정한다 |
| `flow` | `sort` | `sort`: 분류(H는 파렛트, N·F는 버퍼) 후 ? → N → F 적재, `direct`: 집는 대로 파렛트에 |
| `feed_set` | `all` | `feed`에서 공급할 물체: `all` 18개, `ag95` AG95로 집을 수 있는 것만(STL 치수에서는 18개 모두라 `all`과 같음) |
| `total_objects` | `-1` | 전체 물체 수(−1: `feed`면 18, 아니면 모름). 이만큼 분류하면 분류 단계를 끝낸다 |
| `place` | `pallet` | `pallet`: 파렛트에 적재, `back`: 집었다가 제자리에 놓기 |
| `max_layers` | `0` | 파렛트 층수 제한. 0은 무제한 |
| `pallet` | (빈 값) | 적재할 영역 `x_min,x_max,y_min,y_max`(m). 비우면 시뮬레이션 파렛트 전체(`scene.py` `PALLET`) |
| `viewer`, `rviz` | `true` | MuJoCo 화면, RViz |
| `camera_view` | `true` | 카메라 + CV 처리 창(아래 "카메라 창") |
| `detector`, `depth_noise` | `depth`, `true` | 인식 방식, D435 비슷한 잡음 |
| `max_picks` | `30` | 분류 단계의 최대 집기 횟수 |
| `velocity_scaling`, `carry_scaling`, `cartesian_scaling` | `0.6`, `0.4`, `0.35` | 빈 이동, 물체를 들고 이동, 짧은 직선(하강·들기·내려놓기) 속도 (2026-12-03 올림. 0.9/0.7은 제어기가 멈춤) |
| `direct_n` | `true` | 분류 중 N을 다른 물체 위에 놓을 수 있으면 바로 파렛트로 |
| `startup_timeout` | `180.0` | 다른 노드가 뜰 때까지 기다리는 최대 시간(초) |
| `read_labels` | `true` | 기둥 카메라로 라벨(N·H·F) 읽기(아래 "라벨 읽기") |
| `shutdown_when_done` | `false` | 데모가 끝나면 시뮬레이터까지 끈다 |

데모는 move_group·그리퍼·인식 노드가 준비될 때까지 기다리고, 첫 인식이 실패하면
다시 시도하므로 따로 기다릴 필요가 없다. 끝날 때 `move_group`이 출력하는
`Segmentation fault`는 MoveIt 2.5의 종료 문제라 결과와 무관하다.

따로 띄우기 (인식이나 모션을 하나씩 볼 때):

```bash
# 터미널 1
ros2 launch ur5e_ag95_moveit_config sim.launch.py layout:=random seed:=7 perception:=true
# 터미널 2
ros2 run pbl_task pick_demo
# 옵션: --ros-args -p place:=back (집었다가 제자리에 놓기) -p max_picks:=1
```

한 번의 순서:

1. **인식**: scan 자세로 가서 카메라가 멈추면 인식한다.
2. **선택**: 그리퍼가 벌릴 수 있고 이웃 물체에 손가락이 닿지 않는 물체를 키 큰 것부터 고른다. 이웃 검사는 그리퍼 각 부분의 높이까지 고려한다. AG95 링크는 패드보다 바깥으로 넓게 벌어지지만 높은 곳에서만 그렇다.
3. **집기**: 물체 폭 + 16 mm로 벌림 → 물체 위로 직선 이동(실패하면 경로 계획) → 수직 하강 → 닫기(손가락이 멈추면 성공) → **손가락 간격이 물체 폭과 맞는지 확인**한다(±8 mm, 틀리면 놓고 다시 인식).
4. **옮기기**: 물체 바닥이 놓인 물체 중 가장 높은 곳(버퍼 포함)보다 3 cm 높아질 때까지 들어 올린다 → 놓을 곳 위로 이동 → **놓기 전에 아직 들고 있는지 확인**한다.
5. **놓기**: 파렛트는 위 "파렛트 적재" 규칙으로, 버퍼는 같은 높이맵에서 손가락 여유만 보고(1층) 로봇에 가까운 줄부터 찾는다 → 서는 면 3 mm 위까지 내려 놓는다 → 손가락에서 떨어졌는지 확인한다.

### 라벨 읽기 (`read_labels:=true`, 기본)

실물 규칙(라벨은 바닥 포함 어느 면에나, 한 물체에 하나, N은 스티커 없음)에 맞춘 순서다.
아래의 90° 기울이기와 원위치 복귀는 기본 `scan` 시뮬레이션에 해당한다.
수직 자세에서는 [고정 카메라 검사](vertical_compact/README.md)를 거쳐 목적지로 바로 이동한다.

1. **집기 전**: scan 자세에서 기둥 카메라(테이블 끝 D435i)와 **손목 카메라**(`wrist_labels`, 기본 켬, `/pbl/detections_2d`)로 한 장씩 작업대 물체들의 스티커를 읽는다. 기둥 카메라는 윗면과 카메라 쪽 옆면, 손목 카메라는 윗면을 본다. 여기서 H·F를 읽은 물체는 검사를 건너뛰고, **H는 다른 물체보다 먼저 집는다**. 로그에 어느 카메라가 읽었는지 나온다(`H [fixed+wrist]`).
2. **집은 뒤 검사**: 물체 중심을 (0.84, 0, 0.30) m(`inspection_centre`)에 두고 90° 기울여 **바닥면이 카메라를 향하게** 한다. 이때 위를 향한 옆면도 함께 보인다. 손목 마지막 관절을 90°씩 돌리며 최대 4장 보고, 찾으면 바로 멈춘다. 손목 회전은 MoveIt 계획 없이 팔 컨트롤러에 바로 보낸다(`arm_action`). 끝나면 기울이기 전 관절값으로 돌아간다(그 위치에서 그리퍼를 세운 자세는 팔이 닿지 않고, 기울인 자세에서 적재함으로 바로 가는 계획은 자주 실패했다).
3. **스티커 조각만 보일 때**(패드 옆 등): 원통·육각은 제자리에 내려놓고 90°(육각 60°) 돌려 다시 집고 재검사한다. 박스는 짧은 쪽으로만 잡혀서 다시 집어도 같으므로 `?`로 둔다.
4. **결과**: `H`, `F`, `?`(스티커는 있지만 못 읽음 = H 또는 F, 적재 때 바닥에 두고 위에 쌓지 않으면 두 규칙을 모두 지킨다), `N`(어느 면에도 스티커 없음). 지금은 로그와 요약에만 나오고, 놓을 자리는 아직 라벨과 무관하다(적재 계획기 전).

스티커가 어느 물체 것인지는 기둥 카메라 깊이로 정한다. 스티커 박스 중앙의 3D 점이 어느 물체 상자(들고 있는 물체는 TCP 자세로 계산) 안에 있는지 본다. 그래서 배경의 다른 물체 스티커는 섞이지 않는다.

2026-11-28 시뮬레이션(7개 시드, 물체 26개): 정답 25개(바닥 8, 옆면 5, 윗면 2, N 10), 원통 곡면 스티커 1개는 `?`, 틀림 0개. 물체당 평균 65초(라벨 없이 약 50초). 스티커를 검사에서 찾으면 약 9초, N 판정은 약 18초가 더 든다.

입력은 `/front_camera/detections_2d`(`vision_msgs/Detection2DArray`, `class_id` `label_H`/`label_F` 또는 디자인 이름 `H3` 등)와 `/front_camera/camera/aligned_depth_to_color/*`다. 시뮬레이션은 세그멘테이션으로 만든 정답 박스를 보낸다. 점수는 보이는 스티커 픽셀/300(최대 1)이라, 일부만 보이면 점수가 낮다. 점수 0.9 이상이면 종류를 믿고, 0.05 이상이면 "스티커 있음"으로 센다. 실물에서는 YOLO 같은 검출기가 같은 토픽으로 보내면 된다.

**다른 물체의 스티커를 잘못 붙이는 문제 (2026-12-01 수정)**: 스티커는 박스 가운데 깊이로 3D 위치를 구해 물체에 붙인다.
작업대·F 버퍼·파렛트 위 다른 물체의 스티커가 들고 있는 물체나 손가락에 일부 가려지면, 박스 가운데가 가린 쪽에 걸려
들고 있는 물체의 스티커로 잡혔다. seed 13 전체 시험에서 N 10개 중 대부분이 `?`가 됐고, 오프라인에서는 F를 H로 읽은
경우도 있었다. 그래서 그 깊이에서 박스 크기가 스티커 한 장(35 mm)이 될 수 없는 검출은 버린다. 긴 변 52 mm 초과
또는 짧은 변 3 mm 미만이면 버린다(`labels.MAX_SIDE`, `MIN_SIDE`).

시뮬레이션 쪽 원인도 하나 있었다. MuJoCo 세그멘테이션이 AG95 패드 가장자리에서 멀리 있는 스티커를 비쳐 보였다(컬러와
깊이는 패드). 정답 검출기(`sim_detections.py`)가 이제 깊이가 그 물체 위치와 9 cm 넘게 다른 스티커 픽셀은 버린다. 실물
YOLO에는 없는 문제다.

오프라인 시험(실제 팔과 AG95로 들고 검사 자세 4장, F 버퍼와 파렛트에 스티커 물체를 둔 feed 40장면 + random 45장면,
물체 426개):

| | 다른 물체 스티커를 받은 N 물체 | 자기 스티커를 찾은 물체 (스티커 있는 178개 중) |
| --- | --- | --- |
| 수정 전 | 8 | 110 |
| 크기 검사만 | 1 | 109 |
| 크기 검사 + 시뮬레이션 깊이 확인 | 1 | 132 |

남은 1건은 일부만 보이는 F(점수 0.1)를 `?`로 받은 경우다(안전한 쪽).

실패하면 들고 있는 물체는 **절대 떨어뜨리지 않고 제자리에 돌려놓는다.** 그 물체는 다른 물체를 먼저 한 뒤 한 번 더 시도하고, 두 번 실패하면 남겨 둔다.

2026-11-28 결과 (랜덤 배치 5개, 시드 3·7·11·25·42, **이전 PDF 치수**):

| 시드 | 놓음 | 남김 (AG95 95 mm로 불가) | 재시도 |
| --- | --- | --- | --- |
| 3 | C3 H1 B3 | H3 | - |
| 7 | H1 B3 B1 | C4 C4 | - |
| 11 | C1 H1 H2 | H3 C4 | - |
| 25 | B6 C1 C2 B1 | B5 | B1 1회 |
| 42 | C1 H1 B2 B2 B1 | H3 | B2·B1 각 1회 |

AG95로 집을 수 있는 18개를 모두 적재함 바닥에 세워 놓았고, 떨어뜨린 물체는 없다.

`layout:=table`(13종을 7.5~15 mm 간격으로 촘촘히, seed 42)에서는 13개를 모두 인식하고
B6 C3 C1 H1 H2 B1 6개를 놓았다. B4·B5·C4·H3는 AG95보다 크고, B2·B3는 그 옆에 붙어 있어
손가락이 들어갈 자리가 없으며, C2는 적재함 바닥 한 층이 차서 남겼다. 놓을 자리가 없는 물체는
집기 전에 걸러서 헛집기를 하지 않는다.
최종 위치는 계획한 자리와 1 mm 안으로 일치했다.
한 개당 약 40~45초(재계획하면 최대 약 90초)가 걸리며, 속도는 아직 줄이지 않은 설정이다.
인식까지 넣으면 개당 약 50초다(인식 약 8초, 집기 약 12초, 옮겨 놓기 약 30초).

한계와 다음 일:

- (해결, 2026-11-30) STL 치수에서는 13종 모두 AG95로 잡을 수 있다. 팀 그리퍼로 바꿀 때는 손가락 형상 표 [gripper.py](../src/pbl_task/pbl_task/gripper.py)만 바꾸면 된다.
- (해결) 적재 규칙(H는 바닥, F 위에 금지, 층수 제한 없음)은 [packing.py](../src/pbl_task/pbl_task/packing.py)로 구현했다(위 "파렛트 적재").
- 적재함 먼 쪽 자리는 경로 계획이 가끔 실패한다(재시도로 해결). 고정된 중간 자세를 거치게 하면 더 안정적일 것이다.

## 고정 D435i 스티커 검출 (YOLO11n, 2026-12-17)

[모델 패키지 다운로드](sticker-vision/hfn-20261217/sticker_hfn_release.zip?raw=true) · [실행 방법과 평가 결과](sticker-vision/hfn-20261217/README.md)

고정 카메라의 RGB 영상에서 스티커 위치와 중량물(H), 취급주의(F), 일반(N)을 검출한다.
이 모델의 N은 일반 스티커를 뜻한다. 시뮬레이션에서 스티커가 없는 물체를 N으로 두는 규칙과 구분하며, 미검출 시 판정을 보류한다.

| 중량물 H1 | 취급주의 F3 | 일반 N2 |
| --- | --- | --- |
| ![원기둥의 중량물 스티커](sticker-vision/hfn-20261217/examples/H1.jpg) | ![직육면체의 취급주의 스티커](sticker-vision/hfn-20261217/examples/F3.jpg) | ![육각기둥의 일반 스티커](sticker-vision/hfn-20261217/examples/N2.jpg) |

사람이 물체를 회전시킨 시험 사진 291장 중 288장에서 위치와 클래스가 일치했다(검출 점수 ≥ 0.50, IoU ≥ 0.50).
실제 UR5e 파지 상태에서 작업대의 다른 스티커를 배제하는 성능은 아직 검증하지 않았다.
