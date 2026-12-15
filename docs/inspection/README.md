# 고정 카메라에서 옆면과 밑면을 함께 검사하기

2026-12-14 · UR5e와 AG95 · MuJoCo 시뮬레이션

이 문서는 기본 `sim_pick.launch.py`의 검사 자세를 다룬다. 이후 수직 파지에서 팔을 바로 앞으로 뻗는 자세는 [정면 검사 미리보기](forward-preview/README.md)와 [적재 시뮬레이션](../../sim/ur5e_forward_ws/README.md)에서 확인할 수 있다.

고정 카메라의 위치와 각도는 유지하고, 그리퍼가 물체를 화면에서 가로로 들도록 바꿨다.
화면 왼쪽의 밝은 부분은 옆면이고 그 오른쪽에서 스티커가 보이는 면은 밑면이다.

![시드 13에서 C2의 밑면 스티커를 H로 판독하는 순간](seed13-C2.png)

[B4 검사 화면](seed13-B4.png) · [B6 검사 화면](seed13-B6.png) · [B2 검사 화면](seed13-B2.png) · [마지막 물체 적재](seed13-pallet.png)

[이전 B6 자세](B6-before.png) · [변경한 B6 자세](B6-after.png) · [B4 밑면에 스티커를 붙인 예](B4-bottom.png)

시드 13 이미지는 로봇이 집은 물체를 검사할 때 고정 카메라의 색상 토픽에서 저장했다.
두 B6 자세 비교 이미지는 밑면에 같은 시험용 스티커를 붙인 정적 모델로 만들었다.
시드 13의 B6에는 스티커가 없다. 최종 실행 사진은 파일 이름이 `seed13-`으로 시작한다.

## 기본 시뮬레이션 실행하기

```bash
cd ~/ur5e_pbl_ws
export PYTHONNOUSERSITE=1 MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1
export ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=92 MUJOCO_PYTHON="$HOME/venvs/ur5e_sim/bin/python"
source /opt/ros/humble/setup.bash
source install/local_setup.bash
ros2 launch pbl_task sim_pick.launch.py cell_layout:=vertical_compact layout:=random seed:=13 flow:=sort viewer:=true rviz:=false camera_view:=true shutdown_when_done:=false
```

이 명령은 `vertical_compact`, `layout:=random`, `seed:=13`, `flow:=sort`로 실행한다.
카메라 창 아래쪽 왼편에 고정 카메라 전체 화면, 오른편에 새 검사 위치의 확대 화면이 나온다.
실행 중인 런치는 종료하고 다시 시작해야 변경 사항이 적용된다.

## 검사 동작

- `sim_pick.launch.py`에서 `vertical_compact`와 `vertical_refill`에 적용한다. 실기 런치의 기본 자세는 바꾸지 않았다.
- 로봇 베이스 기준 물체 중심은 (695, −205, 240) mm다. TCP 위치는 파지 높이를 반영해 물체마다 계산한다.
- 물체의 긴 축이 화면에서 수평을 이루도록 기울기 104.36°와 방위각 67.58°를 사용한다. 이 수치는 로봇 관절 명령이 아니다.
- 윗면을 확인한 원통과 H1은 밑면을 한 번 검사한다. 상자와 H2·H3은 물체 중심을 유지하며 손목을 90°씩 돌려 최대 네 방향을 본다. H 또는 F가 판독되면 촬영을 끝낸다.
- 손목 회전은 현재 각도에 가까운 끝에서 시작한다. 양 끝 자세에서 촬영을 마치면 안쪽으로 한 번 돌려 이송한다. 각 회전 전에 5° 간격으로 MoveIt 충돌 검사를 한다.
- 필요한 면을 다 보지 못하면 스티커 없음으로 확정하지 않는다. 윗면 등에서 이미 H 또는 F를 판독한 물체는 추가 검사를 생략한다.

## 시드 13 결과

| 물체 | 판독 | 고정 카메라 검사 횟수 | 이동 |
| --- | --- | --- | --- |
| B6 | N | 4 | N 버퍼를 거쳐 팔레트 |
| C1 | F | 0 | 집기 전에 윗면 확인 후 F 버퍼를 거쳐 팔레트 |
| B4 | N | 4 | N 버퍼를 거쳐 팔레트 |
| C2 | H | 1 | 팔레트 직행 |
| B2 | N | 4 | N 버퍼를 거쳐 팔레트 |

전체 333초 중 분류에 268초, 버퍼에서 팔레트로 옮기는 데 65초가 걸렸다. 5개 모두 계획 위치에서 15mm 이내에 놓였다.
이 측정에서는 두 표시 창을 끄고 소프트웨어 EGL로 카메라를 렌더링했다. 고정 카메라가 3초 내에 새 영상을 전달하지 못해 11회 추가 대기했다.
관절 상태 수신 지연 경고는 없었다. 일반 실행에서는 위 기본 명령을 사용한다. 그래픽 가속을 사용할 수 없을 때는 아래처럼 실행할 수 있다.

```bash
LIBGL_ALWAYS_SOFTWARE=1 LP_NUM_THREADS=3 ros2 launch pbl_task sim_pick.launch.py cell_layout:=vertical_compact layout:=random seed:=13 flow:=sort viewer:=false camera_view:=false shutdown_when_done:=true
```

- 13종의 옆면·밑면 중앙에 붙인 스티커 49개를 모두 확인했다. 배경 스티커가 있는 20가지 조건에서 물체 소속을 잘못 판정한 사례는 없었다.
- 35mm 스티커 중심을 각 면의 네 모서리 방향으로 허용 거리의 96%만큼 옮긴 경우도 196개 모두 판독했다.
- 검사 각도를 1°씩 바꾼 3,523개 자세에서 물체와 화면 가장자리 사이의 최소 간격은 65.49픽셀이다. 도구 축으로 6mm 밀리면 57.61픽셀이다.
- 작업대 전체를 최대 물체 높이인 110mm까지 채운 평면과 그리퍼·카메라의 충돌 형상 사이 최소 거리는 33.22mm였다. C4를 쥔 상태에서 카메라 본체가 가장 가까웠다. 이 값은 정지 검사 및 손목 회전 구간에만 해당한다.
- 전체 실행의 관절 기록 33,282개에서 팔꿈치와 손목 자세가 뒤집히지 않았고 설정 범위 안에 있었다. 보정된 URDF를 사용한 130개 검사 자세의 역기구학 계산도 통과했다.

[검증 기록](verification.txt) · [물체별 화면 여유](framing.csv) · [전체 경로의 부품 간 최소 거리](trajectory-clearance.csv)

## 로봇 연결 없이 검증하기

```bash
cd ~/ur5e_pbl_ws
export PYTHONNOUSERSITE=1 MUJOCO_GL=egl PBL_CELL_LAYOUT=vertical_compact OPENBLAS_NUM_THREADS=1
source /opt/ros/humble/setup.bash
source install/local_setup.bash
PY="$HOME/venvs/ur5e_sim/bin/python"
"$PY" src/pbl_task/tools/verify_vertical.py --square --faces --calibrated
"$PY" src/pbl_task/tools/vertical_clearance.py --square --framing /tmp/ur5e-framing.csv
/usr/bin/python3 -m pytest -q src/pbl_task/test
```

`--square`로 새 시뮬레이션 자세를 검사한다. 옵션을 생략하면 이전 자세의 시험을 재현한다.
`verify_vertical.py`에 `--offsets`를 더하면 모서리 스티커 검사도 수행한다.
스티커 검사는 MuJoCo 분할 영상과 깊이를 이용한다. 실물의 조명, 카메라 외부 보정, 그립 미끄러짐, 케이블 장력은 실기에서 별도 검증이 필요하다.
