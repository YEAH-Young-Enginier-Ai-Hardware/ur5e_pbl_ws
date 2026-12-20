# UR5e 프로젝트 런치 파일 안내

프로젝트가 직접 제공하는 런치 파일은 6개다. 외부 UR·DH 드라이버 런치는 실물 통합 런치에서 불러온다. 전체 명령은 [실물 실행 순서](real_commands_ko.md)를 참고한다.

## 어떤 파일을 실행할까?

| 패키지와 소스 | 담당 기능 | 실행 전 확인 |
|---|---|---|
| ur5e_ag95_moveit_config · [real.launch.py](../src/ur5e_ag95_moveit_config/launch/real.launch.py) | UR 드라이버, AG95, 카메라와 TF, 물체 인식, MoveIt, RViz | 실물 연결용. 기본값은 그리퍼와 인식이 꺼져 있어 아래 인자가 필요하다. |
| pbl_task · [real_vertical.launch.py](../src/pbl_task/launch/real_vertical.launch.py) | 수직 자세 점검, 단일 스캔·파지·검사·적재 시험 | 실물 통합 런치가 먼저 필요하다. 기본값은 check, execute=false다. |
| pbl_task · [real_front90.launch.py](../src/pbl_task/launch/real_front90.launch.py) | C3 1개를 고정 카메라에 90°로 제시하는 시험 | real_vertical을 내부에서 호출한다. 기본값은 inspection_preview다. |
| pbl_task · [real_pick.launch.py](../src/pbl_task/launch/real_pick.launch.py) | 별도 실물 접근·파지 시험 | 기본 모드가 approach이며 실제 이동할 수 있다. 정지 점검이나 전체 적재용으로 실행하지 않는다. |
| ur5e_ag95_moveit_config · [sim.launch.py](../src/ur5e_ag95_moveit_config/launch/sim.launch.py) | MuJoCo, MoveIt, RViz, 가상 RGB-D | 기본값은 인식 꺼짐. 작업 데모는 별도다. |
| pbl_task · [sim_pick.launch.py](../src/pbl_task/launch/sim_pick.launch.py) | sim.launch.py와 인식, pick_demo를 함께 실행 | 기본 18개 연습 세트다. 실물 22개 패널과 동작이 다르다. |

## 실물 22개 작업

각 터미널에서 먼저 실행한다.

```bash
cd ~/ur5e_pbl_ws
source /opt/ros/humble/setup.bash
source ~/realsense_ws/install/local_setup.bash
source install/local_setup.bash
```

### 터미널 1 · 실물 통합 런치

[장치와 현장 점검](real_commands_ko.md)을 먼저 마친다. 이 런치는 실물 드라이버를 시작하고 AG95를 초기화한다. 이미 동일한 런치가 실행 중이면 중복으로 띄우지 않는다.

```bash
ros2 launch ur5e_ag95_moveit_config real.launch.py \
  cell_layout:=vertical_x340 robot_ip:=192.168.0.2 \
  gripper:=dh gripper_port:=/dev/robot/dh_ag95_gripper \
  cameras:=true perception:=true cloud_mode:=multi \
  green_screen:=true cad_local_floor:=true
```

이 터미널은 유지한다. UR 드라이버의 ur_control.launch.py와 DH 드라이버의 dh_ag95_control.launch.py가 이 구성에서 함께 시작된다. multi는 손목 인식기에 고정 카메라 정합을 추가하므로 로그에 cad_wrist가 표시될 수 있다.

### 터미널 2 · 상태 확인 후 패널

```bash
ros2 service list --no-daemon --spin-time 3 | grep '/list_hardware_components'
ros2 control list_controllers -c /controller_manager
ros2 control list_controllers -c /gripper/controller_manager
ros2 topic echo /io_and_status_controller/robot_program_running --once
```

두 서비스가 모두 보여야 한다.

- /controller_manager/list_hardware_components
- /gripper/controller_manager/list_hardware_components

scaled_joint_trajectory_controller와 forward_position_controller가 각각 active이고 로봇 프로그램이 true이면 정지 점검을 실행한다.

```bash
ros2 launch pbl_task real_vertical.launch.py \
  mode:=check cell_layout:=vertical_x340 execute:=false
```

점검이 통과하고 종료된 뒤 팔레트·버퍼 기록과 실물을 대조하고 패널을 연다.

```bash
ros2 run pbl_task real_feed --panel --speed standard --inspection yolo
```

전체 적재와 상층 중앙 정렬 60%는 패널에서 선택한다. 패널을 쓰는 동안 별도 실물 작업 노드를 동시에 실행하지 않는다.

### 서비스가 보이지 않을 때

- UR 서비스가 없으면 먼저 터미널 1의 ur_ros2_control_node 시작·종료 로그와 UR 연결을 확인한다. 점검 명령은 드라이버를 시작하지 않는다.
- 그리퍼 서비스만 없으면 /dev/robot/dh_ag95_gripper 경로와 DH 드라이버의 SerialException 발생 여부를 확인한다.
- 프로세스가 살아 있는데도 서비스가 없으면 두 터미널의 ROS_DOMAIN_ID, ROS_LOCALHOST_ONLY, RMW_IMPLEMENTATION과 환경을 비교한다.
- 통신 오류가 반복되면 디스크 사용량을 확인한다. 작업 중단 후에는 [현장 복구 절차](real_vertical.md#5-중단-및-재시작)를 따른다.

```bash
ls -l /dev/robot/dh_ag95_gripper
df -h "$HOME"
du -sh ~/.ros/log
printenv | grep -E '^(ROS_DOMAIN_ID|ROS_LOCALHOST_ONLY|RMW_IMPLEMENTATION)='
```

## 시뮬레이션

실물과 분리한 ROS 환경에서 아래 두 가지 중 하나만 실행한다.

가상 환경과 인식만 확인할 때

```bash
ros2 launch ur5e_ag95_moveit_config sim.launch.py layout:=random seed:=7 perception:=true
```

가상 파지·적재 데모까지 실행할 때

```bash
ros2 launch pbl_task sim_pick.launch.py
```

## 인자만 조회하기

다음 명령은 런치 인자를 출력한 뒤 종료한다.

```bash
ros2 launch ur5e_ag95_moveit_config real.launch.py --show-args
ros2 launch pbl_task real_vertical.launch.py --show-args
ros2 launch pbl_task real_front90.launch.py --show-args
ros2 launch pbl_task real_pick.launch.py --show-args
ros2 launch ur5e_ag95_moveit_config sim.launch.py --show-args
ros2 launch pbl_task sim_pick.launch.py --show-args
```
