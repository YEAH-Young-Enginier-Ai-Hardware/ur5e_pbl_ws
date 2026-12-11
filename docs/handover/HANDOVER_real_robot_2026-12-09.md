# 핸드오버: 실물 UR5e 셋업 (2026-12-09)

기준 커밋 `27d7ebe`(IC-PBL UR5e parcel sorting and pallet loading workspace) 이후 변경 사항.
시뮬레이션 전용이던 워크스페이스에 **실물 UR5e 드라이버·MoveIt·카메라 2대**를 붙였고,
**시뮬레이션 로봇 방향을 실물에 맞춰 180° 돌렸다.**

## 한눈에 보기

| 항목 | 상태 |
| --- | --- |
| UR5e 드라이버 연결 (192.168.0.2, Headless) | 동작 확인 |
| 공장 캘리브레이션 추출 | `config/real/ur5e_kinematics.yaml` |
| 실물용 통합 모델 (UR + AG95 + D435i + 테이블) | 동작 확인, 시뮬레이션 모델과 TCP 차이 평균 2.4 mm / 최대 4.3 mm |
| 실물 MoveIt (`real.launch.py`) + 셀 충돌 박스(7-1절 이후 9개) | 동작 확인 (`scan`·`home`·현재 자세 충돌 없음) |
| 시뮬레이션 로봇 180° 회전 | 완료, 집기 데모 4개 파렛트 적재까지 확인 |
| 손목·고정 D435i | 둘 다 USB 3.2에서 스트리밍, 토픽·프레임을 시뮬레이션과 동일하게 |
| 카메라 캘리브레이션 | **임시 보정** (손목: 180° 회전 + 손으로 잰 위치 보정 x +40, y −10 mm로 B6 중심 일치. hand-eye 결과 대기. 고정 카메라는 공칭값) |
| AG95 그리퍼 | **동작 확인** (udev 고정 이름 + `dialout`, 7-3절) |
| 깊이 인식 (`perception:=true`) | **실물 동작 확인** (B6·C3·H3 6회 연속 정답, 위치 1~2 mm 안정) |
| 실물 목표 물체 집기 (`real_pick`) | **접근·hover·집기·검사 동작(2방향) 확인** (7-3절). 스티커 판정은 검출기 담당자 작업 대기 |
| `pick_demo` 전체 흐름 실물 실행 | **미실행** |

## 1. 이번 세션 전부터 있던 미커밋 변경 (손목 CAD)

- `src/pbl_cell/assets/ag95_camera_bracket.stl`, `d435i_wrist.stl` 추가: 일체형 AG95 베이스·카메라 브래킷과 D435i CAD.
- `src/pbl_cell/ur5e_ag95.xml`: AG95 베이스 메시를 브래킷 CAD로 교체(관성은 STEP 부피 × 알루미늄 2700 kg/m³),
  충돌 근사 박스 4개(플랜지·귀·목·카메라 플레이트), D435i를 브래킷 45 mm 체결 홀 위치 `(0, -103.5, 30.05)` mm로 이동.
- `config/robot.urdf`, `config/robot.srdf`: 위와 같은 형상, `d435_mount` 충돌 예외 추가.
- `scan` 자세를 새 카메라 위치에 맞게 갱신(아래 3절에서 다시 바뀜).
- `README.md`: 손목 D435i 설명 갱신.

## 2. 실물 로봇 패키지 (`src/ur5e_ros2/`)

AIRO-lab 수업용 통합 레포(`github.com/AIRO-lab/ur5e_ros2`)를 `.git` 없이 그대로 복사했다. 출처·커밋은 `src/ur5e_ros2/UPSTREAMS.json`.

- `Universal_Robots_ROS2_Driver/`: UR 드라이버·MoveIt 설정. **`headless_mode` 기본값이 `true`** (펜던트 Remote Control 모드에서 PC가 프로그램을 보냄).
- `dh_ag95_gripper_ros2/`: DH AG95 그리퍼 드라이버(`/gripper` 네임스페이스).
- `serial-ros2/`: 그리퍼 USB 통신 라이브러리.

이 워크스페이스를 source해야 이 드라이버가 쓰인다(`ros2 pkg prefix ur_robot_driver` →
`~/ur5e_pbl_ws/install/...`). apt 드라이버는 `headless_mode` 기본값이 `false`라 동작이 다르다.

## 3. 좌표계 결정과 시뮬레이션 180° 회전

- 실물 셀에서는 **UR `base_link` = 테이블 `world`** 방향으로 설치되어 있다(실물 RViz로 확인).
  이전 시뮬레이션은 로봇이 180° 돌아가 있었다.
- 테이블·파렛트·버퍼·인식 좌표(`world`)는 그대로 두고 **로봇만** 돌렸다.
  - `src/pbl_cell/ur5e_ag95.xml`: `base` body `quat="1 0 0 0"`.
  - `config/robot.urdf`: `base_mount` yaw 0.
- 그래서 `scan` 자세의 `shoulder_pan`만 π만큼 바뀌었다: **`[-2.772574489, -1.941409139, -0.471920462, 0.842533276, -1.570796330, 3.510610822]`**
  (`ur5e_ag95.xml` 키프레임, `robot.srdf`, `config/real/robot.srdf`, `pick_demo.py`의 `SCAN_JOINTS`). TCP 위치·자세는 예전과 같다(`(0.3715, 0, 0.53)` m).
- 이제 **시뮬레이션 관절값을 실물에 그대로** 쓸 수 있다.
- AG95 베이스 프레임은 UR `tool0`와 일치한다(Menagerie와 ur_description FK 비교, 공칭 모델에서 2 mm 이하 차이).
- 펜던트의 `base` 좌표계는 UR `base_link`를 z축으로 180° 돌린 것이다. 펜던트 TCP 좌표와 `world` 좌표는 X·Y 부호가 반대다.

## 4. 실물 MoveIt 구성 (`src/ur5e_ag95_moveit_config/`)

| 파일 | 내용 |
| --- | --- |
| `urdf/ur5e_ag95_real.urdf.xacro` | `ur_description/urdf/ur.urdf.xacro` 사본(같은 인수) + 셀. 드라이버가 `description_package`/`description_file`로 이 모델을 쓰므로 **robot_state_publisher가 하나**만 TF 전체를 발행한다 |
| `urdf/ag95_cell.xacro` | `config/robot.urdf`에서 `ag95_ag95_base_link` 이후(AG95·`d435_mount`·테이블 메시)를 떼어 `tool0`에 붙인 사본. **`robot.urdf`의 그리퍼·카메라 형상을 바꾸면 다시 만들어야 한다** |
| `config/ur5e/*.yaml` | 드라이버 launch가 `description_package/config/ur5e/`에서 찾는 파라미터(ur_description 사본) |
| `config/real/ur5e_kinematics.yaml` | 이 로봇의 공장 캘리브레이션(`ur_calibration`으로 추출, hash `calib_15560698811270819846`) |
| `config/real/robot.srdf` | 시뮬레이션 SRDF에서 링크 이름만 `base_link`/`base_link_inertia`로 바꾼 것 |
| `config/real/controllers.yaml` | `scaled_joint_trajectory_controller` |
| `config/real/scene.yaml` | 셀 충돌 박스(시뮬레이션 `scene.py`에서 추출, 7-1절 이후 9개). 플레이트는 UR 베이스와 맞닿아 상태가 무효가 되지 않도록 2 mm 낮췄다 |
| `config/real/cameras.yaml` | 카메라 시리얼·해상도·광학 프레임 공칭 위치 |
| `scripts/real_scene.py` | 충돌 박스 적용(move_group 재시작 시에만 재적용), 그리퍼 드라이버가 없을 때 AG95 관절 0 발행 |
| `scripts/camera_tf.py` | RealSense TF 트리(`<name>_link`)를 `d435_mount`(손목)·`world`(고정)에 붙임 |
| `launch/real.launch.py` | 드라이버 + MoveIt + 충돌 박스 + 카메라 (+ 인식) |

MoveIt 실행 파라미터는 실물용으로 조였다: 시작 허용 오차 0.01 rad, 실행 시간 1.2배(시뮬레이션은 0.035 rad, 3배).

## 5. 카메라

| 시리얼 | 위치 | 토픽 | 광학 프레임 | 해상도 |
| --- | --- | --- | --- | --- |
| `263822070496` | 손목 | `/camera/camera/...` | `camera_color_optical_frame` | 640×360 @15 |
| `243622071580` | 기둥(고정) | `/front_camera/camera/...` | `front_camera_color_optical_frame` | 1280×720 @15 |

- 토픽·프레임이 시뮬레이션과 같아서 `pbl_perception`과 `pick_demo`를 그대로 쓴다.
- 손목 카메라가 영상이 안 나왔던 원인은 **USB 2 케이블**이었다(2.1로 인식, 프레임 타임아웃). USB 3 케이블로 바꾼 뒤 정상이다. `rs-enumerate-devices -s`에서 둘 다 3.2인지 확인한다.
- **apt `ros-humble-realsense2-camera` 4.58은 설치된 `librealsense2` 2.56과 맞지 않아 실행되지 않는다**
  (`librealsense2.so.2.58` 없음). 당분간 `~/realsense_ws`(4.56 빌드)를 먼저 source한다.
  근본 해결: `sudo apt install --only-upgrade ros-humble-librealsense2 ros-humble-realsense2-camera ros-humble-realsense2-camera-msgs ros-humble-realsense2-description`.
- RealSense udev 규칙이 없어 IMU(HID) 접근 권한 오류가 난다. 영상과 깊이에는 영향이 없다.
- 고정 카메라 깊이를 공칭 위치로 `world`에 투영하면 상판이 Z −21~−33 mm(실제 −15 mm), 기울기 약 1.2°로 나온다.
  → **외부 파라미터 캘리브레이션 필요**. 손목도 hand-eye 캘리브레이션 필요. 결과는 `config/real/cameras.yaml`의 `optical_pose`에 넣는다.

## 6. 실행

```bash
cd ~/ur5e_pbl_ws
source /opt/ros/humble/setup.bash
source ~/realsense_ws/install/local_setup.bash   # realsense apt 버전 문제 해결 전까지
source install/local_setup.bash

ros2 launch ur5e_ag95_moveit_config real.launch.py                    # 드라이버 + MoveIt + 카메라
ros2 launch ur5e_ag95_moveit_config real.launch.py perception:=true   # + 깊이 인식, 카메라 창
ros2 launch ur5e_ag95_moveit_config real.launch.py cameras:=false     # 카메라 없이
```

- 네트워크: 로봇 `192.168.0.2`, 이 PC 유선 `192.168.0.7/24`. 펜던트는 **Remote Control** 모드.
- 처음 움직일 때: 펜던트 속도 10~20%, RViz Velocity/Accel Scaling 0.1. Plan 경로를 눈으로 확인한 뒤 Execute.
- RViz 카메라 패널은 Reliability **Best Effort**.
- 처음 빌드: `colcon build` (UR 드라이버 포함 약 1분 30초).

## 7. 로봇 공유 시 주의 (팀원과 동시 사용)

- **UR 외부 제어는 한 PC만 가능하다.** 다른 PC의 드라이버가 붙어 있으면
  `speed_slider_mask is currently controlled by another RTDE client`로 드라이버가 죽는다.
  Headless 드라이버를 띄우면 다른 사람이 실행 중인 프로그램이 교체되어 **동작이 끊길 수 있다.** 번갈아 쓴다.
- 같은 유선망(192.168.0.x)에서 둘 다 `ROS_DOMAIN_ID=0`이면 토픽이 섞인다.
  `export ROS_LOCALHOST_ONLY=1`(UR 드라이버는 TCP로 통신해서 영향 없음) 또는 사람마다 다른 `ROS_DOMAIN_ID`를 쓴다.

## 7-1. 왼쪽 테이블 추가, 파렛트·버퍼 이동 (2026-12-09 추가)

- **왼쪽(+Y) 테이블**: Table_Plus와 똑같은 프로파일 테이블(기둥·플레이트 없음)을 긴 변끼리 맞대고 양 끝을 맞춰 둔다.
  상판 X −0.184~1.014, Y 0.30~0.90 m, 윗면 Z −0.015 m. 예전 530×720 보조 테이블은 없앴다.
  화면은 기둥 없는 `Table_Plus_frame.stl`을 Y로 0.6 m 옮겨 그리고(MuJoCo, `robot.urdf`, `ag95_cell.xacro`),
  충돌은 상판 상자 `left_table_deck` 하나로 한다.
- **도달 범위**: 위에서 수직으로 잡는 자세는 베이스에서 수평 0.63 m까지(방향 무관, TCP 높이 0~0.27 m).
  왼쪽 테이블은 로봇 뒤로 18 cm밖에 없어서 쓸 수 있는 곳이 Y 0.30~0.60, X −0.18~0.55 정도다.
- **파렛트**: 90° 돌려 로봇 쪽 모서리로 옮겼다. X −0.18~0.02, Y 0.30~0.60 m, 윗면 Z 0.025(이전 X −0.15~0.15, Y 0.385~0.585).
  오프라인 적재 평가(30회)는 이전과 같다(2층 5.8, 3층 3.5개, 규칙 위반 0).
- **버퍼**(오른쪽 −Y → 왼쪽 테이블): N X 0.05~0.33, Y 0.30~0.55(280×250), F X 0.33~0.49, Y 0.30~0.44(160×140).
  물체 중심이 가장자리에서 25 mm 이상 안쪽이면 모두 도달 범위 안이다. 예전보다 작다(N 500×250, F 250×250).
  N은 `direct_n`으로 대부분 바로 파렛트에 올라가고, 버퍼가 차면 경고 후 파렛트로 바로 간다.
- 버퍼 표면은 코드상 Z 0(`TABLE_Z`)이다. 시뮬레이션은 15 mm 판으로 그렸다. **실물에도 15 mm 판을 깔거나, 상판에 바로 둘 거면 버퍼 높이를 파라미터로 분리해야 한다.**
- `pick_demo`의 버퍼↔파렛트 이동은 아직 `scan` 자세를 거친다(예전엔 200° 넘게 돌아야 해서 필요했음). 이제 둘이 붙어 있으니 빼면 빨라질 수 있다(미시험).
- 바뀐 파일: `scene.py`(`BUFFERS`, `PALLET`, `PALLET_YAW`, 왼쪽 테이블), `pick_demo.py`(기본값), `packing_eval.py`(기본 파렛트),
  `robot.urdf`, `ag95_cell.xacro`, `config/real/scene.yaml`(충돌 박스 9개로 재생성), README.

## 7-2. AG95 그리퍼 연결 (2026-12-09 추가)

- `real.launch.py gripper:=dh`로 DH 드라이버(`/gripper` 네임스페이스, 자체 controller manager)와 브리지(`scripts/ag95_bridge.py`)를 함께 띄운다.
  `gripper:=mock`은 같은 구성에 DH 모의 하드웨어를 쓴다(장치 없이 시험).
- 브리지는 `pick_demo`·MoveIt이 쓰는 시뮬레이션 인터페이스를 그대로 제공한다:
  `/gripper_controller/follow_joint_trajectory`(`ag95_left_outer_knuckle_joint`, 0~0.93 rad), `/joint_states`, `/gripper/opening`(m).
- **각도 의미가 다르다**: 시뮬레이션 각도는 링크 기구학(간격과 비선형, `pbl_task.gripper` 표), DH 각도는 위치 레지스터 0~1000을 0~0.93 rad로 바꾼 것(간격과 선형, 1000 = 95 mm 열림).
  브리지가 간격을 거쳐 양방향으로 변환한다. 목표에 닿거나 손가락이 멈추면(물체에 막힘) 목표 완료로 본다.
- **DH 드라이버 버그 수정**: `gripper_force_multiplier`·`gripper_speed_multiplier`를 `count()`로 읽어 항상 1.0(최대 힘 100 %)이었다. 값을 읽게 고치고
  `force_multiplier` 인수를 추가했다(`UPSTREAMS.json` 기록). `real.launch.py` 기본 `gripper_force:=0.25`(레지스터 40 %). 실물로 600 g H 물체와 F 물체에 맞춰 조정한다.
- 모의 하드웨어 시험: 모델 0 / 0.465 / 0.93 / 0.2 rad → 간격 95.0 / 52.2 / 1.7 / 78.2 mm, 상태가 같은 모델 각도로 돌아옴, MoveIt에 `gripper_controller` 등록.
- **실물 연결 전에 할 일(sudo)**: USB-RS485 어댑터 연결 → `udevadm info --name=/dev/ttyUSB0 --attribute-walk | grep serial` →
  `/etc/udev/rules.d/99-dh-ag95-gripper.rules`에 serial로 `/dev/robot/dh_ag95_gripper` 규칙 → `sudo udevadm control --reload-rules`, USB 재연결 →
  `sudo usermod -aG dialout $USER` 후 다시 로그인. 드라이버는 시작할 때 손가락을 움직일 수 있으니 주변을 비운다.
- 실물에서 확인할 것: 명령 간격과 실제 간격(캘리퍼스) 비교 → 필요하면 `STROKE`·`gripper.py` 표 수정, 파지력.

## 7-3. 실물 인식·집기·라벨 검사 동작 (2026-12-10 ~ 12-11 추가)

기준: 커밋 `80112ea`(그리퍼 연결) 이후. 커밋 `e729891`, `785f0db`, `dd80bd7`, `e84ae5a`와 이 문서를 넣은 커밋.

### 추가된 기능

| 항목 | 내용 | 파일 |
| --- | --- | --- |
| 카메라 창 1개 | 손목·고정 카메라의 컬러와 깊이 2×2(`/pbl/camera_grid`), `camera_view:=false`로 끔 | `scripts/camera_grid.py`, `real.launch.py` |
| 인식 창 실시간 깊이 | 첫 `detect` 전에도 손목 깊이를 높이별 색으로 표시 | `object_node.py`, `debug_view.py` |
| 실물 캡처·분석 도구 | `scan` 자세에서 손목 깊이 10장+컬러+자세를 `data/real/`(git 제외)에 저장하고 상판 평면·잡음·검출 결과·디버그 이미지 생성 | `pbl_perception/tools/real_snapshot.py` |
| 실물 상판 높이 | `real.launch.py table_z:=-0.015`(작업대 판 없음), `pick_demo`도 `table_z` 파라미터 | `real.launch.py`, `pick_demo.py` |
| 목표 물체 하나 다루기 | `ros2 launch pbl_task real_pick.launch.py target:=B6 mode:=...` — `approach`(위 10 cm, 그리퍼 불필요), `hover`(손가락 끝을 윗면 2 cm 위에 두고 정지, 오차 측정용), `pick`(잡고 간격 확인, 들고, 제자리), `inspect`(잡고 고정 카메라 앞에서 기울여 `views`방향 보여 준 뒤 제자리) | `pbl_task/real_pick.py`, `launch/real_pick.launch.py` |
| 검사 동작 옵션 | `views`(1~4, 손목 90°씩), `view_hold`(방향당 정지 초), `wrist_speed`(실물 0.8 rad/s). 스티커 검출기가 `/front_camera/detections_2d`로 내보내면 H/F/?/N 판정, 없으면 정지만(학습 사진 촬영용) | `pick_demo.py`, `real_pick.py` |
| 컬러 실루엣 검출기 | 예비용, 노드에 미연결(깊이가 정상이 된 뒤 깊이보다 못함) | `pbl_perception/silhouette.py` |
| 카탈로그 모서리 | `CORNER_RADIUS` 5 → 10 mm(실물 B6가 C3로 판정되던 문제) | `catalog.py` |

### 있었던 오류와 수정 내역

| 증상 | 원인 | 수정 |
| --- | --- | --- |
| 깊이에서 검은 물체가 상판 높이로 나옴(0~20 mm), 보드 경계도 안 보임 | RealSense 노드가 적외선 스트림을 기본으로 함께 열어(848×480/30 fps, 깊이는 15 fps) 프레임이 안 오고 깊이 출력이 망가짐. 처음엔 검은 PLA 재질 문제로 잘못 판단했음 | `real.launch.py`에서 `enable_infra1/2: False`. 이후 검은 물체 87~117 mm로 정상 |
| 실행 중 프리셋·적외선 스트림을 바꾸면 깊이 스트림이 멈춤 | 이 드라이버 버전(realsense-ros 4.56) 동작 | 실행 중에 `visual_preset`, `enable_infra*`를 바꾸지 않는다. 바꿔야 하면 launch를 다시 띄운다 |
| 검은 물체 윗면이 16 mm 낮게 측정, 코드가 바뀌고 B6 누락 | 시험하며 넣은 수동 노출 20000 µs가 카메라 장치에 남음(노드 재시작으로 안 풀림) | 카메라 시작마다 자동 노출·이미터·레이저 150 강제 설정 |
| 실물 B6가 C3(원통)로 판정 | 실물 깊이가 상자 모서리를 시뮬레이션보다 둥글게 잼 | 모서리 반경 10 mm. 시뮬레이션 100장면 100% 유지, 잡음 3배 89.5 → 90.5% |
| RViz에서 가장 먼 원통이 가장 가깝게 보임 | 손목 D435i가 CAD보다 광축 기준 180° 돌아가 장착됨 | `cameras.yaml` 손목 `quat_xyzw [0, 0, 1, 0]` |
| 접근 위치가 좌우 3 cm, 앞뒤 1 cm 어긋남 | 모델이 컬러 렌즈를 몸체 정면 중앙으로 가정(실제는 긴 변 쪽으로 치우침). hand-eye 전 공칭값 오차 | hover로 측정해 `optical_pose xyz [0.040, -0.010, 0]`(1차 30 mm, 추가 10 mm). B6 중심 일치 확인 |
| 손목 카메라가 안 잡힘 | 손목 카메라 케이블 연결 끊김(dmesg: ASIC 시리얼 261643061543이 끊긴 뒤 재연결 없음) | 재연결. 시리얼 대응: 손목 263822070496 = ASIC 261643061543, 고정 243622071580 = ASIC 253243061791 |
| 고정 카메라가 허브에서 USB 2.1 → 1280×720 거부·미발행 | 허브 포트(4번)가 USB 2 경로 | 허브의 다른 포트로 옮겨 3.2 |
| 그리퍼 명령에 반응 없음 | `/dev/robot/dh_ag95_gripper` 없음(udev 규칙 미설치), `dialout` 그룹 아님 | udev 규칙(serial `BG02Q5ZU`) + `usermod -aG dialout` + 재로그인. `DH Gripper successfully activated!` 확인 |
| Plan은 되는데 Execute 실패 | 펜던트가 Local 모드라 Headless 프로그램이 실행되지 않음(속도 스케일 0, MoveIt이 20초 뒤 취소) | 펜던트 오른쪽 위 아이콘으로 **Remote Control**, 필요하면 `resend_robot_program` |
| 검사 4방향 뒤 손목 270° 복귀에서 `controller error -4`, 이어서 복구 실패로 물체를 쥔 채 정지 | 시뮬레이션용 손목 회전 속도(3 rad/s)를 실물 손목이 못 따라가 경로 오차 0.2 rad 초과. 중단 직후 감속 중에 복구를 계획해 MoveIt 시작 자세 검사(0.01 rad)에 계속 걸림 | 실물 `wrist_speed` 0.8 rad/s, 복구 전 1.5초 대기, `views`로 회전 수 제한. `views:=2`로 정상 복귀 확인 |
| `real_pick` 종료 시 move_group·rviz Segmentation fault | MoveIt 종료 과정의 알려진 현상 | 동작에는 영향 없음 |

### 실물 적재 (`real_pick mode:=load`, 2026-12-11 추가)

- `load`(파렛트 적재, 상태 저장·이어서 쌓기·놓은 물체 MoveIt 등록), `pallet_check`(파렛트 위치 확인), `unwind`(꼬인 팔 단계별 복귀) 추가.
  시뮬레이션: 적재 3개 + 재실행 1개 이어서, 라벨 입력 반영, 장면 등록, 파렛트 5/5 지점, 실물과 같은 꼬인 자세에서 unwind 성공.
- 실물: `pallet_check` 5/5, **B6(H) 1층 적재 성공**. 그러나
  - 놓은 뒤 손목이 뒤집힌 자세(wrist_1 ≈ 280°, wrist_2 ≈ −270°)라 `scan`으로 한 번에 못 돌아옴(MoveIt −2, 팔뚝-그리퍼 충돌 경로) → `unwind`로 복구.
  - C3 운반: 한 번은 크게 휘도는 계획 경로 중 놓침(간격 67 → 2 mm), 한 번은 운반 계획 실패(MoveIt 99999, 시간 안에 경로 없음).
  - 원인: 파렛트가 베이스 바로 옆(X −0.18~0.02)이라 파렛트 위 IK 해가 `scan`과 다른 팔 배치(관절 ~3 rad 차이)로 나옴. 들고 있는 물체가 MoveIt에 attach되지 않아 매달린 부분(C3 약 7 cm)을 계획이 모름.
  - 수정 예정: 파렛트 쪽 IK를 `scan`과 같은 팔 배치로 제한, 잡은 물체 attach/detach, 도달 불가 자리 사전 제외, 필요하면 파지력 상향.
- 실행 중 발견: 같은 PC의 다른 시뮬레이션(Gazebo SLAM, av_sim)이 도메인 0에서 `/controller_manager`·`/joint_states`·`/tf`를 써서
  UR 컨트롤러가 안 뜨고 로봇이 안 잡힘 → 실물 쪽 모든 터미널에서 `export ROS_DOMAIN_ID=42`.
- launch 인수 `label:=N`이 YAML에서 false로 바뀌어 노드가 시작하자마자 종료 → 기본값 빈 값, 노드가 false를 N으로 받음.
- 그리퍼 측정 간격이 일정하게 5 mm 작음(B6 55/60, C3 67/72 mm) → `gripper.py` 간격 표 실측 갱신 필요.

### 남은 문제

- **파렛트 적재 팔 배치**(위 항목) — 최우선.
- **H3 방향(닫힘 yaw)이 판정마다 0°와 ±30°를 오감** → 30° 틀리면 대각(80 mm)을 잡아 간격 검사에서 실패할 수 있다. H3를 집기 전에 고친다.
- 실물 MoveIt 장면에 인식된 물체와 **들고 있는 물체가 등록되지 않는다**(attach 없음, `MoveIt does not show the object attached` 경고). 경로 계획이 물체 부피를 모른다.
- 4방향 검사(손목 270°)는 속도 수정 후 아직 실물에서 안 돌렸다. 손목 카메라·그리퍼 케이블 여유를 확인하고 진행한다.
- 고정 카메라는 공칭값이다(상판 −21~−33 mm, 1.2° 기울기 추정). 라벨 검사 위치 판정에 쓰이므로 외부 파라미터 캘리브레이션이 필요하다.

## 8. 검증 기록

- 실물 캘리브레이션 모델과 시뮬레이션 모델의 `ag95_grasp_link` FK 비교(무작위 200자세): 평균 2.4 mm, 최대 4.3 mm. `scan`: 1 mm 이하.
- MoveIt `check_state_validity`(실물 모델): `scan`·`home`·당시 실물 자세 모두 유효. 무작위 300자세에서 인접 링크 오검출 없음.
- MuJoCo `scan` 자세: 로봇 접촉 없음, 손목 카메라에 작업대 전체가 보임.
- 시뮬레이션 집기 데모(`layout:=random seed:=7 max_picks:=4`, 180° 회전 후): 4개 분류 → N 버퍼 → 파렛트 적재, 모두 계획 위치 15 mm 안쪽, 317 s.
  **18개 전체 흐름은 회전 후 아직 돌리지 않았다**(버퍼 먼 쪽 경로가 예전과 다를 수 있음).
- 왼쪽 테이블·새 버퍼·90° 돌린 파렛트(7-1절) 시뮬레이션 집기(`layout:=random seed:=7 max_picks:=5`, 도메인 77),
  **적재 도중 중단**(전체 적재는 지금 우선순위가 아님, 2026-12-09):
  - 분류: 5개 모두 N 버퍼에 놓음(H1 100 s, B3 112 s, C4 47 s, C4 31 s, B1 33 s).
  - 적재: C4, C4, B3를 파렛트 1층에 올림(각 29~36 s). B1은 첫 자리 내려놓기 직선 경로가 95%만 가능해서 다음 자리 시도 중에 중단했다.
  - **문제 1, 버퍼로 운반 실패**: H1·B3는 첫 버퍼 자리로 가는 운반 계획이 9번씩 실패했다(MoveIt 99999, scan 경유·다른 팔 자세 포함).
    두 번째 자리((0.285, 0.331), (0.196, 0.334))에서 성공했다. 직선 경로는 "다른 팔 자세로 끝남(2.5~3.1 rad)"이라 매번 일반 계획으로 바뀌었다.
    이전 배치(버퍼가 −Y)의 같은 시드에서는 이런 실패가 없었다. move_group 로그에 충돌 설명이 없어 원인은 아직 모른다.
    의심 원인: IK가 고른 버퍼 자세가 손목을 뒤집는 해(wrist flip)라 OMPL이 시간 안에 못 찾는 것, 또는 X 1.0 m까지 뻗은 왼쪽 상판.
  - **문제 2, 라벨 검사 기울이기 실패**: B1(작업대 (0.411, 0.044))은 검사 자세로 기울이는 계획이 3번 실패해서 되돌려 놓았다.
    다시 집었을 때는 기울이지 않고 라벨이 정해졌다. 버퍼 이동과의 관계는 확인하지 못했다.
  - 다음 확인: 실패한 목표 자세로 `check_state_validity` 실행(충돌 쌍 확인), `seed_towards` 시드와 IK 해 비교, 왼쪽 상판을 빼고 같은 시드 재실행.

- 실물 깊이 인식(2026-12-11, `scan` 자세, B6·C3·H3, 적외선 끔·자동 노출): 6회 연속 3/3 정답, 위치 흔들림 1~2 mm,
  높이 H3 89~91 / C3 110~111 / B6 110~111 mm(실제 90 / 110 / 110). 상판 평면 −14.8 mm(실제 −15), 잡음 1.7 mm.
- 모서리 10 mm 회귀(시뮬레이션 100장면): 기본 잡음 코드 100%(5 mm와 같음), 잡음 3배·1프레임 89.5 → 90.5%, 오검출 0.
- `real_pick` 시뮬레이션(도메인 77): approach TCP 오차 1 mm 이내, pick C4(간격 76/80 mm) 후 제자리, hover 정지 높이 계산값 일치,
  inspect B6 — 검출기 있을 때 라벨 H 판정, 없을 때 4방향 정지 후 제자리.
- `real_pick` 실물: approach C3 3회(명령 대비 TCP 0 mm), hover로 카메라 보정 후 B6 중심 일치, pick B6(간격 55 mm, 기대 60),
  inspect B6 `views:=2` 정상 복귀. 4방향은 손목 속도 수정 전 270° 복귀에서 중단(7-3절 표).

## 9. 다음 할 일

1. **카메라 캘리브레이션**: 손목 hand-eye 결과를 `cameras.yaml` 손목 `optical_pose`에 넣는다(지금의 손 측정 보정 x +40, y −10 mm를 대체). 고정 카메라 외부 파라미터.
2. **스티커 검출기**(다른 담당자): `/front_camera/detections_2d`에 `vision_msgs/Detection2DArray`, `class_id` `label_H`/`label_F`, 점수 0~1(0.9 이상 판정 신뢰)로 내보내면 `real_pick mode:=inspect`가 수정 없이 H/F/?/N을 판정한다. 학습 사진은 `view_hold:=5.0`으로 검사 동작 중 촬영.
3. **H3 닫힘 방향 안정화**(위 남은 문제).
4. **4방향 검사 실물 확인**(케이블 여유 확인 후 `views:=4`).
5. **실물 scene 노드 확장**: 인식 물체 등록, 집은 물체 attach/detach, 파렛트에 놓은 물체 등록.
6. 실물 그리퍼 간격 표(`gripper.py`) 실측 갱신 — 집을 때 B6 간격 55 mm(기대 60)로 5 mm 작게 측정됨.
7. 인식 튜닝(흰 물체, 다른 코드), 시뮬레이션 18개 전체 흐름 재확인.
