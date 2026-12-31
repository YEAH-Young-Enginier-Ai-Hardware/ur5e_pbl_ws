# UR5e 프로젝트 런치 파일 안내

프로젝트가 직접 제공하는 런치 파일은 8개다. 외부 UR·DH 드라이버 런치는 실물 통합 런치에서 불러온다. 전체 명령은 [실물 실행 순서](real_commands_ko.md)를 참고한다.

## 어떤 파일을 실행할까?

| 패키지와 소스 | 담당 기능 | 실행 전 확인 |
|---|---|---|
| ur5e_ag95_moveit_config · [real.launch.py](../src/ur5e_ag95_moveit_config/launch/real.launch.py) | UR 드라이버, AG95, 카메라와 TF, 물체 인식, MoveIt, RViz | 실물 연결용. 기본값은 그리퍼와 인식이 꺼져 있어 아래 인자가 필요하다. |
| pbl_task · [real_vertical.launch.py](../src/pbl_task/launch/real_vertical.launch.py) | 수직 자세 점검, 단일 스캔·파지·검사·적재 시험 | 실물 통합 런치가 먼저 필요하다. 기본값은 check, execute=false다. |
| pbl_task · [real_front90.launch.py](../src/pbl_task/launch/real_front90.launch.py) | C3 1개를 고정 카메라에 90°로 제시하는 시험 | real_vertical을 내부에서 호출한다. 기본값은 inspection_preview다. |
| pbl_task · [real_pick.launch.py](../src/pbl_task/launch/real_pick.launch.py) | 별도 실물 접근·파지 시험 | 기본 모드가 approach이며 실제 이동할 수 있다. 정지 점검이나 전체 적재용으로 실행하지 않는다. |
| ur5e_ag95_moveit_config · [sim.launch.py](../src/ur5e_ag95_moveit_config/launch/sim.launch.py) | MuJoCo, MoveIt, RViz, 가상 RGB-D | 기본값은 인식 꺼짐. 작업 데모는 별도다. |
| pbl_task · [sim_pick.launch.py](../src/pbl_task/launch/sim_pick.launch.py) | sim.launch.py와 인식, pick_demo를 함께 실행 | 기본 18개 연습 세트다. 실물 22개 패널과 동작이 다르다. |
| pbl_task · [sim_feed.launch.py](../src/pbl_task/launch/sim_feed.launch.py) | 실물 URDF, MoveIt, RViz로 22개 작업 재현 | 단독 실행한다. 실물 런치가 필요 없다. |
| pbl_task · [virtual_cell.launch.py](../src/pbl_task/launch/virtual_cell.launch.py) | 실물 런치와 실물 패널을 MuJoCo 셀에서 실행. 3D 복원, 근접 확인, YOLO, 파지, 적재 | 단독 실행한다. 별도 ROS 도메인을 쓰며 로봇에 연결하지 않는다. |

## 실물 모델로 가상 적재

팀 PC에서 다음과 같이 실행한다. 처음 빌드할 때는 `colcon build --packages-up-to pbl_task`로 의존 패키지도 준비한다.

```bash
cd ~/ur5e_pbl_ws
source /opt/ros/humble/setup.bash
source ~/realsense_ws/install/local_setup.bash
source install/local_setup.bash
ros2 launch pbl_task sim_feed.launch.py mode:=resume
```

| 모드 | 시작 상태와 동작 |
|---|---|
| `resume` 기본값 | [12월 19일 저장본](../src/pbl_task/scenarios/dec19.json)의 팔레트 17개와 버퍼 5개를 복원한다. 마지막 관절각은 저장되지 않아 수직 스캔 자세에서 시작한다. B2#10 근접 재촬영 성공을 가정하고 필요하면 자동 재배치한 뒤 버퍼 이송을 계속한다. |
| `baseline` | 같은 저장본과 파지 전 운반 경로 검증을 사용한다. 기존 팔레트 물체를 옮기지 않고 버퍼 이송만 시도한다. |
| `reach` | 16시 55분의 C2 운반 실패를 재구성한다. 팔레트 7개와 F 버퍼의 H3#1을 두고, C2를 (753, 68) mm에서 (382, 337) mm로 운반한다. H3 초기 버퍼 위치와 C2 높이는 당시 로그에 맞춘 근삿값이다. 이 한 건을 처리한 뒤 종료한다. |
| `full` | 빈 팔레트에서 기록된 22개를 번호순으로 4·4·4·4·4·2개씩 공급한다. 각 묶음의 공급 좌표와 초기 각도는 가상으로 정한다. 실제 적재 순서는 현재 선택 로직이 결정하므로 저장본과 다를 수 있다. |
| `scenario:=competition mode:=full` | 팔레트와 버퍼가 모두 빈 상태에서 H 5개, N 12개, F 5개를 공급한다. `seed`로 공급 순서를 바꾼다. [버퍼 이송 경로 개선 후 100개 시드 비교와 재현 방법](analysis/competition/camera_return/README.md)을 참고한다. |

가상 적재와 실물 개선판은 300 × 200 mm 팔레트에서 중앙 정렬 60% 전체 적재를 실행할 때 C4와 누운 H3를 서로 다른 열에 올릴 수 있도록 받침을 배치한다. H 다섯 개가 1층에 놓이면 폭이 좁고 높은 N을 1층에 둘 자리를 먼저 찾는다. 그전에도 N은 상층에 놓을 수 있다. 다음 묶음 촬영을 위해 공급 중에는 5층 이상 또는 상단 Z 320 mm 이상의 후보를 보류한다. 22개 처리 후 버퍼 이송에서는 이 제한을 해제한다. 이후 노출된 물체를 다른 열로 옮기거나 버퍼에서 90° 돌려 다시 잡는 추가 탐색은 `competition` 가상 작업에서만 실행한다.

빈 팔레트부터 시드 1의 공급 순서를 RViz에서 보려면 다음 명령을 사용한다.

```bash
ros2 launch pbl_task sim_feed.launch.py scenario:=competition mode:=full seed:=1 rviz:=true rate:=3
```

RViz에서 주황색은 중량물(H), 청록색은 일반(N), 분홍색은 취급주의(F)를 뜻한다. 물체는 MoveIt 충돌 형상으로 표시하므로 세운 육각기둥은 외접 원기둥으로 보인다. 표시 속도는 기본 8배다. `rate:=1`은 계획 시간에 맞춰 재생한다. 결과는 화면에 유지되며 RViz 창을 닫거나 Ctrl+C로 종료한다. 화면 없이 경로를 모두 계산하고 각 궤적의 끝 자세만 반영하려면 다음과 같이 실행한다.

```bash
ros2 launch pbl_task sim_feed.launch.py mode:=baseline rviz:=false rate:=0
ros2 launch pbl_task sim_feed.launch.py mode:=resume rviz:=false rate:=0
```

실물용 보정 URDF, B_A 팁, `vertical_x340` 작업대와 실물 패널의 배치·파지·운반 코드를 사용한다. 상층은 단일 받침 중앙 정렬 60% 모드다. 스캔과 정면 검사 이동은 MoveIt으로 계획한다. 영상, 깊이, YOLO 투표와 AG95 접촉 신호는 가상 입력으로 대체한다. 실제 미끄러짐, 카메라 장애, 제어기 지연은 재현하지 않는다.

런치는 별도 로컬 ROS 도메인을 사용한다. 관절 궤적은 가상 관절 상태로 발행한다. UR·AG95 드라이버와 인식 노드를 띄우지 않아 컨트롤러, Octomap 센서, `/recognize_objects` 미설정 메시지가 나올 수 있다. 실행마다 새 임시 폴더에 `pallet.json`을 만들고 경로를 로그에 표시한다. 실물 기록은 갱신하지 않는다. 마지막 `[SIM] 결과`에서 공급 수, 팔레트 수와 남은 버퍼 번호를 확인한다.

**12월 28일 저장본 비교**

[위치 오차별 반복 검증 결과](analysis/dec28/revised/README.md)에서 저장 좌표와 위치가 달라졌을 때의 성공 횟수와 실패 원인을 확인할 수 있다.

[12월 28일 저장본](../src/pbl_task/scenarios/dec28.json)은 공급이 끝난 시점의 팔레트 19개와 버퍼 3개를 복원한다. H 6개, N 9개, F 6개, 미확인 1개로 기록돼 있다. B3#7은 기록된 위치와 미확인 상태를 유지하며 다른 물체의 받침으로 쓰지 않는다. 이 저장본은 `baseline`과 `resume`만 지원하며 라벨 정정을 적용하지 않는다.

```bash
ros2 launch pbl_task sim_feed.launch.py scenario:=dec28 mode:=baseline rviz:=false rate:=0
ros2 launch pbl_task sim_feed.launch.py scenario:=dec28 mode:=resume rviz:=false rate:=0
```

| MoveIt 재생 | 팔레트 | 1층 H | 남은 버퍼 | 최저 중앙 지지율 |
|---|---|---|---|---|
| 기존 배치 유지 | 19/22 | 5/6 | H3#3, B1#8, B4#13 | 81.0% |
| 재배치 | 22/22 | 6/6 | 없음 | 60.0% |

저장 좌표에서는 H1#21을 두 줄 사이의 바닥에 놓고 B2#22를 그 위에 놓는다. B4#13은 1층에 놓고 B4#9와 H3#3을 올린다. H1#14를 B2#20 위로 옮긴 뒤 B1#8을 C2#6 위에 놓는다. 총 14회 중 공급대로의 임시 이동은 4회다. 기존 4층 한 열은 유지한다. 위치가 달라지면 앞줄의 받침과 순서, 뒤쪽 N 받침 위치를 바꿔 보며 새 4층이 필요한 기존 순서도 후보로 남겨 둔다. 뒤쪽 N 받침을 옮겨야 하는 경우에는 이동 직전의 배치를 MoveIt에 먼저 반영해 경로를 검사한다. 이 검사에서 막히면 재배치를 시작하지 않는다.

H1#14의 중앙 지지율은 60.0%로 기준에 걸친다. 정렬 오차 ±3 mm를 각 축에 적용한 접촉 면적 검사를 통과했지만 실물의 마찰, 미끄러짐과 전도 안정성은 검증하지 않았다. 이 재배치는 물체의 위치와 높이를 알고 있는 가상 환경에서만 실행한다. 실물과 공유하는 배치 로직에서는 중앙 정렬 모드에서 대형 F의 외곽, 지지율과 그리퍼 여유가 맞는 받침을 다른 물체가 먼저 사용하지 않도록 우선순위를 조정한다.

**12월 19일 저장본 비교**

`labels:=auto`가 기본값이다. `resume`과 `baseline`에서는 [현장에서 확인한 두 라벨](../src/pbl_task/scenarios/dec19_labels.json)을 적용해 C1#18과 C2#22를 H에서 N으로 바꾼다. 위치와 자세는 그대로 유지한다. 이때 총수는 H 6개, N 12개, F 4개다. `full`과 `reach`에서는 원래 기록을 사용한다. 모드에 관계없이 `labels:=recorded`는 원본을, `labels:=corrected`는 정정본을 선택한다.

두 모드 모두 새 상층 물체를 단일 받침 중앙에 놓고, 중심과 X·Y 각 방향으로 3 mm씩 이동한 네 위치에서 지지율 60% 이상을 요구한다. 기존 열이 추가 하중을 받을 때는 기존 지지 조건도 적용한다.

| 라벨 | MoveIt 재생 | 팔레트 | 1층 H | 남은 버퍼 |
|---|---|---|---|---|
| 정정 | `baseline` | 20/22 | 6/6 | B2#10(F), B2#15(F) |
| 정정 | `resume` | 22/22 | 6/6 | 없음 |
| 원본 | `baseline` | 19/22 | 6/8 | B2#10(F), C1#18(H), C2#22(H) |
| 원본 | `resume` | 22/22 | 8/8 | 없음 |

정정 후 `baseline`은 C2#22를 5층, C1#18을 4층에 올렸다. 이후 두 B2의 운반 경로가 손목 3번 관절의 케이블 허용 범위를 벗어나 이송이 보류됐다.

`resume`은 이 두 줄 배치에서 버퍼의 H·N이 합계 두 개이고 N과 F가 함께 남으면, 기존 순서와 재배치 후보의 남은 버퍼 운반 경로를 MoveIt으로 비교한다. 기존 순서로 모두 옮길 수 있거나 재배치 후에도 남은 경로를 확보하지 못하면 기존 배치에서 버퍼 이송을 시도한다. 원본의 H 두 개가 모두 1층에 들어가지 않는 경우에도 기존 재배치 기능을 유지한다.

정정본 재생에서는 빈 공급대 네 자리를 임시로 사용해 C4#11과 B2#20을 B4#6 위로 옮겼다. 비운 1층에 C2#22와 C1#18을 놓고 주변 열을 복구했다. 재배치 12회에는 두 N 이송도 포함된다. 각 이동 직전에 파지와 운반 경로를 검증하고 마지막으로 F 세 개를 옮겼다. 상층 14개의 최소 중앙 지지율은 83.6%였다.

이 재배치는 가상 물체의 위치와 높이를 알고 있는 `resume`에서만 실행한다. 실물 패널과 임의의 가상 공급을 사용하는 `full`은 이 동작을 실행하지 않는다.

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

위 명령은 기존판이다. [실물 개선판](real_feed.md#실물-패널-선택)을 사용하려면 위 명령 대신 아래 명령을 실행한다. 같은 실물 런치와 기록을 사용하므로 패널은 하나만 실행한다.

```bash
ros2 run pbl_task real_feed_competition --panel --speed standard --inspection yolo
```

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

## 가상 셀에서 실물 로직 확인

`virtual_cell.launch.py`는 real.launch.py와 실물 작업 패널을 그대로 실행하고, UR 드라이버·DH 드라이버·RealSense 노드 두 개만 MuJoCo로 바꾼다. 인식, 다각도 정합, 근접 재확인, YOLO, 파지·적재 코드는 실물과 같은 파일이다.

```bash
cd ~/ur5e_pbl_ws
source /opt/ros/humble/setup.bash
source ~/realsense_ws/install/local_setup.bash
source install/local_setup.bash
ros2 launch pbl_task virtual_cell.launch.py
```

창은 세 개가 열린다. MuJoCo 화면, 실물과 같은 패널(제목에 가상 셀 표시), 그리고 물체 공급과 정답 비교 창이다. 3D 복원만 볼 때는 패널에서 `다각도 3D 스캔만`을 누른다. 정답 비교 창에 부품별 위치·윗면·회전 오차가 표시된다. `전체 적재 시작`은 실물과 같이 4개마다 멈추며, 다음 물체가 놓이면 패널의 `4개 공급 완료`를 눌러 이어 간다.

| 인자 | 기본값 | 내용 |
|---|---|---|
| seed | 1 | 부품 배치, 라벨 위치, 색 |
| lying | 0.15 | 박스와 육각기둥을 눕혀 놓는 비율 |
| auto_supply | true | 공급 영역이 비고 팔이 수직 스캔에서 기다리면 다음 물체를 놓음 |
| noise | true | 실물 스캔에 맞춘 깊이 잡음, 윤곽 결손, 스테레오 그림자 |
| mount_error | 0,0,0,0,0,0 | 손목 카메라 장착 오차 x,y,z mm, rx,ry,rz 도 |
| cores | efficient | 저전력 코어(E코어)만 사용. 모든 코어를 쓰면 1분 안에 노트북 전력 한도가 12 W까지 떨어져 멈춘 적이 있다. `all`로 하면 제한 없음 |
| viewer, panel | true | false로 하면 창 없이 실행 |

- ROS 도메인 77과 이 PC 내부 통신만 사용한다. 다른 터미널에서 토픽을 보려면 `export ROS_DOMAIN_ID=77 ROS_LOCALHOST_ONLY=1`을 먼저 실행한다.
- 적재 기록과 3D 저장 파일은 `~/.ros/pbl_virtual_cell/<실행 시각>/`에 새로 만든다. 실물의 `data/real`과 `~/.ros/pbl_cad`는 사용하지 않는다.
- 학습 등 다른 작업이 CPU를 많이 쓰면 프레임 부족으로 멈추거나 `가상 셀이 느려졌습니다` 경고가 나올 수 있다. 3D 결과를 볼 때는 다른 작업을 줄인다.
- PC가 느려져 손목 영상이 초당 1~3장으로 떨어지면 팔을 멈춘 채 최대 15초 동안 정지 영상을 모은다. 실물은 5장이 0.6초 안에 들어와야 하는 기준과 5회 재촬영을 그대로 쓴다. 그래서 가상 셀이 통과해도 실물에서 영상 속도가 충분하다는 뜻은 아니다.
- 인식, 계획, 동작 응답을 기다리는 제한 시간은 가상 셀에서만 6배다(인식 응답 10초 → 60초). 노트북 전력 제한으로 CPU가 400 MHz까지 떨어지는 구간을 넘기기 위해서다. 정지 확인, 관절 피드백, 영상 신선도 기준은 실물과 같다.
- 천은 평평하게 두었고 검은 광택 면의 결손은 재현하지 않는다. 라벨은 H·F·N 모두 실물 스티커 사진이다.
- 인식이 실물 허용(2.5초, 다각도 종료 3초)을 넘으면 로그에 `실물 허용 초과`를 남기고 60초까지 계속한다. 실물에서는 그 시점에 멈춘다.
- YOLO 판독은 별도 스레드에서 돌린다. 시뮬레이션과 PC를 나눠 쓰면 판독이 0.5초를 넘어 관절 피드백 끊김으로 멈추기 때문이다. 실물 패널의 처리 순서는 바꾸지 않았다.

ROS 없이 복원 정확도만 여러 배치로 재려면 다음을 쓴다.

```bash
~/venvs/fr5_mujoco/bin/python src/pbl_cell/tools/virtual_scan.py --seeds 1-10 --lying 0.25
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
ros2 launch pbl_task virtual_cell.launch.py --show-args
```
