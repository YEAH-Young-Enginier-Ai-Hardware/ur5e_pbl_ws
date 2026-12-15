# 수직 파지 후 정면 검사 미리보기

MuJoCo에서 B4 한 개를 작업대 중앙 부근에 놓고 수직으로 들어 올린 뒤, 기존 `scan`과 같은 정면 검사 자세로 내밀었다. 물체는 고정하지 않고 AG95 패드와의 접촉으로 집었다. 기본 시뮬레이션과 실기 런치는 변경하지 않았다.

[로봇과 고정 카메라 동시 재생](vertical-forward.mp4)

| 수직으로 든 순간 | 앞으로 내미는 중 | 검사 자세 |
| --- | --- | --- |
| ![수직 파지](up-robot.png) | ![손목 회전](half-robot.png) | ![정면 검사](out-robot.png) |
| ![수직 파지 화면](up-front.png) | ![이동 중 화면](half-front.png) | ![밑면 스티커와 옆면](out-front.png) |

검사 목표는 베이스 기준 물체 중심 (840, 0, 300) mm와 기울기 90°다. 손목 회전에 따라 물체가 패드 안에서 조금 움직여 마지막 중심은 약 (850, 0, 301) mm다. 고정 카메라에서 위쪽에 옆면, 아래쪽에 H 스티커가 붙은 밑면이 보인다.

물체를 들어 올린 시점과 검사 시점의 베이스 각도 차이는 2.8°다. 손목 1번 관절은 −102.1°에서 −228.1°로 회전했다. 이는 프로젝트의 케이블 보호용 하한 −168.4°를 59.7° 벗어나므로 실기용 경로로 사용할 수 없다.

## 이 컴퓨터에서 재현하기

아래 명령은 별도 폴더에 시뮬레이션 화면과 영상을 저장한다. `--video`를 생략하면 정지 화면만 저장한다.

```bash
cd ~/ur5e_pbl_ws
export PYTHONNOUSERSITE=1 MUJOCO_GL=egl PBL_CELL_LAYOUT=vertical_compact OPENBLAS_NUM_THREADS=1
source /opt/ros/humble/setup.bash
source install/local_setup.bash
~/venvs/ur5e_sim/bin/python src/pbl_task/tools/preview_forward_inspection.py \
  --output /tmp/ur5e-forward-preview --video
```
