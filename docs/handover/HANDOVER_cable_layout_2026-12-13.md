# 핸드오버: 케이블 제한·셀 배치·vertical 자세·검사 동작 (2026-12-11 ~ 12-13)

기준 커밋 `f920af0` 위의 **커밋되지 않은 변경**을 정리한다. 실물 UR5e에서 케이블(그리퍼·RealSense)이
꼬이지 않게 움직이도록 하고, 그에 맞춰 작업대·파렛트·버퍼 배치와 기준 자세를 다시 찾았다.
모든 확인은 MuJoCo 시뮬레이션에서 했다. **실물에서는 아직 아무것도 확인하지 않았다.**

## 한눈에 보기

| 항목 | 상태 |
| --- | --- |
| 파렛트 층수 무제한, F 최상층 직행 분기 제거 | 완료 (`packing.py`, `pick_demo.py`) |
| 스트림 평가기 (작업대 5개 유지·보충) | 완료 (`tools/packing_stream_eval.py`), 무제한 15.17개 vs 3층 14.63개 (30회) |
| 실물 케이블 경로 검사 (`real_pick`) | 완료, 시뮬레이션 확인. 범위 값은 초기 설정 |
| IK 해 2π 보정 + 범위 밖 해 재시도 | 완료, 시뮬레이션 확인 |
| `scan_high` 스캔 자세 | 완료, 3개 적재 확인 |
| 배치 탐색 도구 | 완료 (`tools/layout_reach.py`) |
| 셀 배치 선택 (`cell_layout`) | 완료 (`current` / `reach` / `vertical_b` / `vertical`) |
| `vertical` 기준 자세 (팔꿈치 위·손목 위·그리퍼 수직) | 완료, 시뮬레이션 적재·검사 확인 |
| `load`에서 검출기 없이도 고정 카메라 검사 동작 | 완료, 시뮬레이션 확인 |
| 검사 자세를 케이블 범위 안으로 (`scan` 65°, `vertical` 55°) | 완료, 시뮬레이션 확인 |
| 실물 확인 | **안 함** |
| 커밋 | **안 함** |

## 1. 바뀐 파일

이 작업의 변경:

- `src/pbl_task/pbl_task/real_pick.py`
  - 케이블 경로 검사 `validate_arm_trajectory`: 관절별 허용 범위(`cable_range_deg`, 기본 `150,115,140,125,105,150`)와 한 경로의 누적 회전량(`cable_travel_deg`, 기본 180°)을 넘으면 전송하지 않는다.
  - `cable_centre` 파라미터(`auto`/`scan`/`home`): 범위의 중심. `auto`는 `scan_pose:=vertical`이면 그 자세, 아니면 `scan`.
  - `solve_ik`: 결과를 케이블 중심에 가장 가까운 2π 등가각으로 옮긴 뒤 검사(`in_cable_range`). 범위 밖이면 시드를 바꿔 최대 6번(`IK_RETRIES`) 더 묻는다.
  - `load`: `views` ≥ 1이면 검출기 유무와 관계없이 고정 카메라 앞 검사 동작을 한다. 검출기가 있으면 읽은 라벨(실패 시 `?`), 없으면 `labels`/`label` 값.
  - 검사 자세: `INSPECTION_POSE = ([.72, 0, .38], 65°)`, `INSPECTION_POSES = {'vertical': ([.60, 0, .46], 55°)}`.
  - 실물 기본 속도 15 %/10 %, 검사 2방향, 손목 회전 0.8 rad/s.
- `src/pbl_task/pbl_task/pick_demo.py`
  - `SCAN_HIGH_JOINTS`, `SCAN_VERTICAL_JOINTS`, `SCAN_POSES`, `scan_pose` 파라미터.
  - `CELL_LAYOUTS`와 `cell_layout` 파라미터(파렛트·N·F 버퍼 기본값을 바꾼다).
  - `seed_towards`가 선택한 스캔 자세에서 시드를 만든다(전에는 항상 `scan`).
  - `tilt(deg)`, `inspection_tilt` 파라미터, `INSPECTION_POSES` 지원.
  - `max_layers` 기본 0(무제한), F를 최상층으로 바로 보내던 분기 제거.
- `src/pbl_task/pbl_task/packing.py`: 층수 0 = 무제한.
- `src/pbl_task/tools/packing_stream_eval.py` (새 파일): 작업대 5개 유지·보충 평가기.
- `src/pbl_task/tools/layout_reach.py` (새 파일): URDF FK와 연속 수치 IK로 배치를 탐색한다.
- `src/pbl_cell/cell_layouts.py` (새 파일, MuJoCo 없이 import 가능): 배치별 작업대·파렛트·버퍼 좌표. `PBL_CELL_LAYOUT` 환경 변수로 고른다.
- `src/pbl_cell/scene.py`, `CMakeLists.txt`: `cell_layouts` 사용, 작업대 판재 위치도 배치를 따른다.
- `src/ur5e_ag95_moveit_config/launch/sim.launch.py`: `cell_layout`, `start_pose`(`scan`/`vertical`) 인자. 인식 노드 `workspace`를 배치의 작업대에 맞춘다.
- `src/ur5e_ag95_moveit_config/scripts/sim_bridge.py`: `--start-joints=...`로 시작 자세 지정.
- `src/ur5e_ag95_moveit_config/config/robot.srdf`, `config/real/robot.srdf`: `scan_high`, `vertical` group_state.
- `src/pbl_task/launch/real_pick.launch.py`, `sim_pick.launch.py`: `scan_pose`, `cell_layout`, `max_layers`, 케이블 인자.
- `README.md`: 실물 인자 표(`views`, 케이블 범위 등) 일부 갱신.

같은 시기 **다른 세션의 변경(이 작업 아님, 확인 필요)**: `pbl_perception/geometry.py`·`segmentation.py`(`min_top_area` 파라미터화),
`pbl_task/jog.py`와 `setup.py`의 `jog` 진입점, `config/real/cameras.yaml`, `launch/real.launch.py`.
커밋 `a428e6c`, `f920af0`(그리퍼 완전 열기, 집기 전 가까이서 다시 보기)도 다른 세션의 작업이다.

## 2. 기준 자세

| 이름 | 관절 (rad: pan, lift, elbow, wrist1, wrist2, wrist3) | 비고 |
| --- | --- | --- |
| `scan` | −2.7726, −1.9414, −0.4719, 0.8425, −1.5708, 3.5106 | 기존. 그리퍼와 팔뚝 사이 18 mm |
| `scan_high` | −2.5232, −1.6474, −0.6313, 0.8457, −1.4734, 3.7533 | 카메라 70 mm 위·120 mm 뒤. 그리퍼–팔뚝 34 mm |
| `vertical` | −0.246155, −1.173898, 0.359791, −0.756798, −1.570867, −0.246196 | 툴 (0.55, 0, 0.55) 수직 아래. 손목 카메라가 X 0.65를 내려다봄 |

- `vertical`은 사용자가 RViz에서 만든 자세(팔꿈치 위·손목 1 위·그리퍼 수직)를 카메라가 작업대 전체를 보도록
  옮긴 것이다(RViz 자세와의 차이는 케이블 범위의 5 %). 수직 하강 때 lift·elbow·wrist1만 움직이고 wrist2는 −90°로 고정된다.
- `vertical`은 `scan`과 **어깨 방향이 다른 팔 형태**다. 두 자세 사이 이동은 베이스 약 145°, 손목 3 약 215°이고,
  `vertical` 기준 케이블 범위를 넘는다. 시뮬레이션은 `start_pose:=vertical`로 시작해야 하고,
  실물은 펜던트·프리드라이브로 `vertical`에 둔 뒤 시작해야 한다(`unwind`로는 못 간다).
- RViz interactive marker는 같은 자세를 한 바퀴 더 돈 값(pan 346.8°, wrist1 316.3°)으로 주었다. 실물에서 그대로 실행하면 베이스가 1.4바퀴 돈다.

## 3. 셀 배치 (`pbl_cell/cell_layouts.py` = `pick_demo.CELL_LAYOUTS`, 두 곳을 같이 고칠 것)

| 배치 | 작업대 | 파렛트 (yaw) | N 버퍼 | F 버퍼 | 작업대→파렛트 최대 회전 |
| --- | --- | --- | --- | --- | --- |
| `current` (실물 현재) | X .30–.65, Y ±.25 | X −.18–.02, Y .30–.60 (90°) | X .05–.33, Y .30–.55 | X .33–.49, Y .30–.44 | 144° (`scan_high` 기준) |
| `reach` (`scan_high`용) | 같음 | X .165–.465, Y .325–.525 (0°) | X −.16–.09, Y .425–.705 | X .065–.225, Y −.275–−.135 | 92° |
| `vertical_b` (손목 3 180° 돌린 1차 vertical용, 폐기) | 같음 | X .39–.69, Y .30–.50 | X .19–.47, Y .55–.80 | X .09–.23, Y .125–.285 | 82° |
| **`vertical`** | **X .48–.83**, Y ±.25 | X .415–.715, Y .30–.50 (0°) | X .19–.61, Y .55–.72 (0.42×0.17) | X .24–.365, Y .225–.41 (0.125×0.185) | 66° (모든 이동 91° 이내) |

- 조건: 두 프로파일 테이블 상판(X −0.184–1.014, Y −0.30–0.90) 위, 베이스에서 0.15 m 이상, 영역 사이 5 cm.
  `vertical`은 버퍼 면적만 유지하고 비율 자유, 팔 모양 변화 ≤ 0.8(`--max-shape 0.8`).
- 실물 MoveIt 장면 `config/real/scene.yaml`은 **아직 `current`**이다. 실물 `real_pick.launch.py`에는 `cell_layout` 인자가 없다(`ros2 run ... -p cell_layout:=...`로만).

재현:

```bash
python3 src/pbl_task/tools/layout_reach.py --cell --priority pallet --cache /tmp/reach_scan_high.npz             # reach
python3 src/pbl_task/tools/layout_reach.py --scan vertical --staging 0.48 0.83 -0.25 0.25 --cell \
    --free-buffers --priority pallet --max-shape 0.8 --cache /tmp/reach_vertical2.npz                          # vertical
```

첫 실행은 도달 지도 계산에 약 5분(20코어) 걸린다. `--cache` 파일은 기준 자세별로 따로 써야 한다(파일에 자세가 기록되지 않는다).

## 4. 시뮬레이션 확인 결과

모두 `real_pick` 노드, 케이블 제한, 속도 15 %/10 %, 라벨 지정, seed 13 random 배치.

| 시험 | 결과 |
| --- | --- |
| `scan`, `current`, 3개 (12-11) | 3/3, 계획 대비 중심 오차 ≤ 1.9 mm |
| `scan_high`, `current`, 3개 | 3/3. C1은 2π 보정 전 IK 실패 → 보정 후 성공 |
| `scan_high`, `reach`, 5개 | 5/5, 오차 ≤ 1.2 mm, 베이스 −24°~+59° (기존 113.8°) |
| `vertical`(1차, 손목 3 166.5°), `vertical_b`, 1개 | 성공 |
| `vertical`, `vertical`, 1개, 검사 없음 | 성공, 약 50초 |
| `scan`, `current`, 1개, 검사 2방향(65°) | 성공 |
| `vertical`, `vertical`, 1개, 검사 2방향(55°) | 성공 (IK 재시도 추가 후) |
| `vertical`, 검사 위치를 일부러 불가능하게 | 물체를 원래 자리에 되돌리고 복귀 (재시도 추가 전에는 쥔 채 정지) |
| 인식 (오프라인 `eval_sim`, 30장면) | `scan_high`·`vertical` 모두 100 %, 오검출 0 |

## 5. 남은 문제

1. **실물 미확인.** 케이블 범위·누적 회전 한계는 초기값이다. 빈 그리퍼로 접근·파렛트 모서리(`mode:=pallet_check`)·검사(`mode:=inspect`)·복귀를 저속으로 보고 케이블 장력에 맞춰 조정해야 한다.
2. **검사 자세와 실물 고정 카메라.** 원래 검사 자세(90°, (0.84, 0, 0.30))는 손목 1이 `scan` 기준 +156°라 케이블 범위(125°) 밖이어서, 실물에서 `inspect`가 실패했을 것이다. 지금 값(65° / `vertical` 55°)은 시뮬레이션 CAD 카메라 위치(1.084, 0, 0.501) 기준이다. 실물에서 물체가 화면 중심에 오는지 확인하고 `inspection_centre`, `inspection_tilt`로 맞춘다. 덜 기울여서 바닥이 비스듬히 보이므로(광축에서 40~43°) 스티커 인식률은 따로 확인해야 한다.
3. **`vertical` 방향은 사용자 결정 대기.** 채택하면 다음이 필요하다.
   - 실물 작업대를 X 0.48–0.83으로 옮기고, 파렛트·버퍼도 `vertical` 배치로 옮긴다.
   - `config/real/scene.yaml`을 같은 배치로 맞춘다.
   - 실물 인식 노드 `workspace` 파라미터를 작업대에 맞춘다(`real.launch.py`는 아직 넘기지 않는다).
   - `real_pick.launch.py`에 `cell_layout` 인자를 추가한다.
   - 케이블을 `vertical` 자세 기준으로 다시 정리한다.
   - 앞쪽 카메라 시야에 작업대 끝(X 0.83)과 검사 동작이 겹치는지 본다.
4. **현재 배치의 파렛트 도달 문제.** `current`에서는 파렛트가 베이스 옆이라 첫 후보 자리의 IK가 자주 실패하고(다음 자리로 넘어감), 운반 경로가 크게 돈다. `reach` 또는 `vertical` 배치가 그 대안이다.
5. **덜 시험한 부분.** 2층 이상 적재, N/F 버퍼를 거치는 `sort` 흐름, `feed`(18개 연속) 흐름은 새 배치·자세에서 시험하지 않았다.
6. **배치 탐색 도구의 한계.** 셀 구조물(테이블 다리, 마스트, 고정 카메라)과의 충돌, 쌓인 파렛트 위로 지나가는 팔, 카메라 가림은 계산에 없다. 회전량은 두 영역의 가장 먼 모서리 기준 최악값이다.
7. **IK 재시도 비용.** 정말 닿지 않는 자리는 방향마다 최대 7번(각 0.2 s) 묻는다. 후보 자리가 많을 때 느려질 수 있다.
8. **규칙 기반 적재 알고리즘 2·3단계 미착수.** 작업대 5개와 버퍼를 함께 보는 다음 물체 선택 정책, 물체 자세(눕히기) 확장, MuJoCo 기반 적재 개수 평가.
9. **시뮬레이터 속도.** 같은 PC에서 AvSim(Unity) 등이 GPU를 쓰면 `sim_bridge` 관절 상태가 0.4 Hz까지 떨어지고, MoveIt이 "couldn't receive full current joint state within 1s"로 실행을 거부한다. NVIDIA 드라이버가 잡혀 있지 않아 내장 GPU를 나눠 쓴다.
10. **실물 드라이버 RTDE 충돌.** 한 번 `speed_slider_mask is currently controlled by another RTDE client`로 드라이버가 죽었다. 펜던트 Fieldbus(EtherNet/IP·PROFINET·MODBUS)나 다른 PC의 RTDE 클라이언트를 끈다.
11. **README.** `vertical`, `cell_layout`, `start_pose`, `layout_reach.py`, 검사 자세 변경은 아직 README에 없다.

## 6. 실행 방법

터미널마다 (`install/setup.bash`는 ws_moveit2의 다른 `moveit_msgs`를 끌어와 MoveIt 호출이 멈추므로 쓰지 않는다):

```bash
source /opt/ros/humble/setup.bash
source ~/realsense_ws/install/local_setup.bash
source ~/ur5e_pbl_ws/install/local_setup.bash
ros2 pkg prefix moveit_msgs   # /opt/ros/humble 이어야 한다
```

빌드: `colcon build --packages-select pbl_cell pbl_task ur5e_ag95_moveit_config` (2026-12-13 현재 메인 `install`에 반영됨).

시뮬레이션 (`vertical`, 검사 동작 포함). 실물 launch와 섞이지 않게 별도 도메인을 쓴다:

```bash
export ROS_DOMAIN_ID=42
ros2 launch ur5e_ag95_moveit_config sim.launch.py layout:=random seed:=13 \
  cell_layout:=vertical start_pose:=vertical perception:=true          # viewer:=false 로 가볍게
ros2 run pbl_task real_pick --ros-args -p cell_layout:=vertical -p scan_pose:=vertical \
  -p mode:=load -p target:=B6 -p count:=1 -p label:=H -p inspect_views:=2 -p table_z:=0.0 \
  -p pallet_state:=/tmp/ur5e-vertical-pallet.json -p reset_pallet:=true -p read_labels:=false
```

실물 (현재 배치, `scan` 자세):

```bash
ros2 launch ur5e_ag95_moveit_config real.launch.py perception:=true gripper:=dh
ros2 launch pbl_task real_pick.launch.py mode:=pallet_check
ros2 launch pbl_task real_pick.launch.py mode:=inspect target:=B6          # 잡기 → 검사 2방향 → 제자리
ros2 launch pbl_task real_pick.launch.py mode:=load target:=B6 count:=1 label:=H reset_pallet:=true
ros2 launch pbl_task real_pick.launch.py mode:=unwind                       # 꼬였을 때
```
