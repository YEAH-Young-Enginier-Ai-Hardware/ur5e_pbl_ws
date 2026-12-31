# UR5e · AG95 실물 적재 명령어

ROS 2 Humble, `vertical_x340`, 초록 천, 손목·고정 RGB-D 카메라, 내장 YOLO 기준이다. 실물 런치가 같은 설정으로 이미 실행 중이면 중복 실행하지 않는다.

## 1. 새 터미널마다 환경 불러오기

```bash
cd ~/ur5e_pbl_ws
source /opt/ros/humble/setup.bash
source ~/realsense_ws/install/local_setup.bash
source install/local_setup.bash
```

상승 검증 기능을 처음 설치할 때는 기존 작업을 정상 종료하고 아래 패키지를 함께 빌드한다. 빌드 후 각 터미널에서 환경을 다시 불러오고 실물 런치와 패널을 모두 다시 시작한다. MoveIt이 시작할 때 상승 검증 플러그인을 불러온다.

```bash
colcon build --packages-select pbl_interfaces pbl_perception ur5e_ag95_moveit_config pbl_task
source install/local_setup.bash
```

## 2. 터미널 1에서 장치와 기록 확인

```bash
ls -l /dev/robot/dh_ag95_gripper
rs-enumerate-devices -s
cat data/real/pallet_state_vertical_x340.json
```

손목은 `263822070496`, 고정은 `243622071580`이다. 그리퍼가 비어 있고 완전히 열렸는지, 팁·케이블 및 실제 팔레트·버퍼 배치가 기록과 일치하는지 확인한다. 불일치하면 [중단 및 재시작 절차](real_vertical.md#5-중단-및-재시작)를 확인한다.

## 3. 터미널 1에서 실물 런치

**이 명령은 실물 드라이버와 그리퍼를 초기화한다.** 설치된 UR 드라이버의 기본값은 `headless_mode=true`다. 시작 전에 작업 반경을 비우고 접근 차단과 현장 정지 수단을 확인한다. [UR5e 사용자 설명서의 작업 전 주의사항](https://www.universal-robots.com/manuals/EN/PDF/SW5_20/user-manual-UR5e-PDF_online/710-965-00_UR5e_User_Manual_en_Global.pdf#page=28)을 따른다.

```bash
ros2 launch ur5e_ag95_moveit_config real.launch.py \
  cell_layout:=vertical_x340 robot_ip:=192.168.0.2 \
  gripper:=dh gripper_port:=/dev/robot/dh_ag95_gripper \
  cameras:=true perception:=true cloud_mode:=multi \
  green_screen:=true cad_local_floor:=true
```

이 터미널을 유지한다. `multi`에서도 로그에는 `cad_wrist`가 표시될 수 있다. 고정 카메라 정합 여부는 다각도 결과의 **고정 융합** 또는 **고정 제외**로 확인한다.

## 4. 터미널 2에서 연결과 정지 상태 확인

1절의 환경을 불러온 뒤 실행한다.

```bash
ros2 control list_hardware_components -c /controller_manager
ros2 control list_controllers -c /controller_manager
ros2 control list_controllers -c /gripper/controller_manager
ros2 service type /pbl/preview_lift
ros2 topic echo /io_and_status_controller/robot_program_running --once
```

팔의 `scaled_joint_trajectory_controller`와 그리퍼의 `forward_position_controller`가 각각 `active`이고 프로그램이 `data: true`인지 확인한다. 상승 검증 서비스 유형은 `pbl_interfaces/srv/PreviewLift`다. 응답이 없거나 비활성이면 터미널 1의 드라이버와 MoveIt 로그를 확인하고 진행을 보류한다.

```bash
ros2 launch pbl_task real_vertical.launch.py \
  mode:=check cell_layout:=vertical_x340 execute:=false
```

`stationary check passed`와 저장 수량을 확인한다. 이 점검으로 실제 이동 경로나 파지 유지력을 검증할 수는 없다.

## 5. 터미널 2에서 작업 패널 실행

아래 두 명령 중 하나만 실행한다. 두 버전은 같은 실물 런치와 팔레트·버퍼 기록을 사용한다. 변경할 때는 작업 종료 후 기존 패널의 연결을 종료하고 실물과 저장 기록을 대조한다. 버전 전환을 위해 팔레트를 초기화할 필요는 없다.

**실물 개선판**에서는 전체 적재 시작, 다음 회차와 버퍼 재시도에 중앙 정렬 60%와 개선한 버퍼 경로 검증을 적용한다. 단일 적재와 4개 1회 적재는 기존 방식이다.

```bash
ros2 run pbl_task real_feed_competition --panel --speed standard --inspection yolo
```

**기존판**에서는 기존 전체 적재와 회차별 중앙 정렬을 선택할 수 있다.

```bash
ros2 run pbl_task real_feed --panel --speed standard --inspection yolo
```

패널이 자동 연결을 시도한다. 내장 YOLO를 사용하므로 별도 YOLO 노드는 필요 없다. 스캔과 적재 버튼은 실제 로봇을 움직인다.

- 수직 자세가 아니면 **수직 스캔**을 선택한다. **정지 인식**은 현재 자세에서 인식한다.
- 촬영만 하려면 **다각도 3D 스캔만**을 선택한다. 검사 결과는 자동 저장되며 **다각도 저장**으로 별도 사본을 만들 수 있다.
- 22개 작업은 **전체 적재 시작**으로 진행한다. 기본 공급량은 4개씩 5회, 마지막 2개다. 회차마다 다각도 촬영을 자체 실행한다. 잔여 물체가 있으면 추가 공급을 보류한다.
- 최종 라벨이 **미확인(?)**이면 작업대 원위치에 돌려놓고 나머지 물체를 처리한다. 반환한 물체는 적재 수량에서 제외하며 다음 촬영 때 다시 검사할 수 있다.
- 기존판의 **상층 중앙 정렬 · 지지율 60% 이상** 버튼은 해당 회차 또는 버퍼 이송에만 적용된다. 개선판은 같은 조건을 전체 적재에 기본 적용하며 별도 버튼을 표시하지 않는다.
- 완료 기준은 팔레트 22개, 버퍼 0개다. 판정과 임시 보관 규칙은 [전체 적재 안내](real_feed.md)를 참고한다.
- 보충 전 현장 정지와 재시작 방지를 확보한다. 대기 중 **전체 적재 종료**를 누르면 기록을 유지한다. 정상 종료는 현장 정지 절차를 마치고 패널 연결을 종료한 뒤 런치 터미널에서 Ctrl+C를 누른다. 창 닫기와 Ctrl+C는 비상 정지 수단이 아니다.

## 6. 촬영 저장과 오프라인 재생

단일·다각도 검사는 [3D 검사 자동 저장](real_cad.md#3d-검사-자동-저장) 폴더에 쌓인다. 아래 명령은 최근 다각도 검사 한 건의 당시 판정과 현재 코드 재검사 결과를 비교하고, 당시 화면을 연다. 실물 런치는 필요 없다.

```bash
snapshot=$(ls -t "$HOME"/.ros/pbl_cad/scans/*_multi_*.npz | head -n 1)
ros2 run pbl_perception cad_replay "$snapshot"
ros2 run pbl_perception cad_viewer --snapshot "$snapshot" --recorded --view-only
```

직전 판정의 사본이 필요하면 실물 인식 노드가 실행 중이고 작업이 대기 중일 때 아래 명령으로 추가 저장한다.

```bash
ros2 service call /pbl/perception/save_cad std_srvs/srv/Trigger '{}'
ls -lt ~/.ros/pbl_cad/*.npz | head
```

그림 (e)의 다각도 장면을 실물 런치 없이 확인할 수 있다. 다른 기록을 볼 때는 파일 경로를 변경한다.

```bash
snapshot="$HOME/.ros/pbl_cad/cad_1797580291389066758.npz"
ros2 run pbl_perception cad_replay "$snapshot"
ros2 run pbl_perception cad_viewer --snapshot "$snapshot" --view-only
```

현재 작업 패널의 옵션은 다음 명령으로 조회한다.

```bash
ros2 run pbl_task real_feed --help
```
