# 실물 UR5e 손목 카메라 Hand-Eye 캘리브레이션 검증

2026년 12월 11~12일에 UR5e, AG95, 손목 D435i를 사용해 **카메라 외부 파라미터가 B5 검출 위치와 호버 목표에 주는 영향**을 확인했다. ROS 2 Humble, MoveIt, RViz를 사용했으며 기존 카메라 설정의 기준 커밋은 `d54d6fc`다.

## 검증 조건

| 비교 | 방식 | 확인한 값 |
|---|---|---|
| CAD 기본값 vs. 새 hand-eye | 같은 D435i 프레임을 처리하고, 같은 촬영 관절값에서 두 경로를 계획 | B5 윗면 중심과 50 mm 호버 목표 |
| 기존 main vs. 새 hand-eye | 같은 B5 배치에서 실물 호버를 각각 실행 | 정지 TCP 위치, 손가락 끝 간격 추정, 육안 관찰 |

새 hand-eye의 `d435_mount` 기준 컬러 광학 프레임 `optical_pose`를 아래와 같이 적용했다. XYZ는 m, 쿼터니언 순서는 XYZW다.

```yaml
xyz: [0.0351177369, 0.0018734061, -0.0018798673]
quat_xyzw: [0.0001534636, 0.0111834050, -0.9999361288, 0.0016267086]
```

## RViz 프리뷰 · 카메라 YAML 미적용 vs. 새 hand-eye

같은 D435i 프레임에 카메라 YAML 보정 미적용(CAD 기본값)과 새 hand-eye를 각각 적용했다. 두 검출의 윗면 중심은 수평으로 **215.8 mm** 떨어져 있었다. 각 윗면에 손가락 끝 이격 50 mm와 TCP 팁 오프셋 10.7 mm를 더해 호버 목표를 그렸다. CAD 쪽은 계산으로 얻은 가상 목표이며, 로봇 이동 시험은 아래의 main과 새 hand-eye 비교에서 수행했다.

| 광학 좌표 설정 | 검출 코드 | 윗면 중심 `world` X (mm) | Y (mm) | Z (mm) | 호버 TCP 목표 Z (mm) |
|---|---|---:|---:|---:|---:|
| CAD 기본값 | B1 | 570.20 | 47.46 | 25.25 | 85.95 |
| 새 hand-eye | B5 | 366.06 | −22.66 | 29.45 | 90.15 |

아래 그림은 같은 촬영 관절 자세에서 두 50 mm 호버 목표까지 MoveIt으로 각각 계획한 TCP 궤적이다. 회색은 YAML 미적용(39개 경유점), 주황색은 새 hand-eye(47개 경유점), 초록점은 공통 시작 자세다. 이 프리뷰의 두 경로는 계획만 했다. [검출 위치와 목표 높이 비교 그림](b5-cad-vs-handeye-hover-preview.png)

![같은 촬영 자세에서 계획한 카메라 YAML 미적용과 새 hand-eye의 TCP 호버 궤적](b5-cad-vs-handeye-planning-preview.png)

## 실물 50 mm 호버 · 기존 main vs. 새 hand-eye

같은 B5 배치에서 main 카메라 설정과 새 hand-eye를 각각 적용해 손가락 끝을 B5 윗면 약 50 mm 위에 멈추는 시험을 두 차례 실행했다. 현재 관절에서 직접 계획했고, 두 시험 모두 닫힘 방향 +65.12°를 사용했다. main 시험 후 수직으로 50 mm 이격한 뒤 이전 촬영 자세로 돌아가 후보 설정으로 다시 촬영했다. 두 경로는 RViz에서 검토하고, MoveIt의 경유점 검증을 통과한 뒤 실행했다.

| 설정 | 정지 TCP `world` X (mm) | Y (mm) | Z (mm) | 손가락 끝 간격 추정 (mm) | `wrist_3` 누적 회전 |
|---|---:|---:|---:|---:|---:|
| main | 370.39 | −17.89 | 86.54 | 50.8 | 22.50° |
| 새 hand-eye | 365.92 | −22.02 | 90.53 | 49.2 | 22.06° |

후보 − main의 정지 TCP 차이는 **X −4.47 mm, Y −4.13 mm**이며 수평 거리는 6.08 mm다. 손가락 끝 간격은 검출 윗면 Z와 팁 오프셋 10.7 mm를 사용해 추정했다. 새 hand-eye의 일부 프레임은 현장에서 B5로 확인한 같은 물체를 B2로 분류했다.

아래 그림은 동일 촬영 자세에서 두 설정의 목표를 처음 비교한 MoveIt 계획이다. 표의 후보 결과는 복귀 후 새 캡처에서 다시 계획해 실행한 값이다.

![B5 호버의 main과 hand-eye 초기 계획 비교](b5-hover-planning-preview.png)

## 남은 측정

main 호버는 육안상 B5 중심과 거의 맞았다. 실제 B5 중심 대비 **부호가 있는 X·Y 실측값은 두 설정 모두 미계측**이다. 따라서 현재 수치로는 그리퍼가 어디에 정지했는지와 두 설정 사이의 이동량을 비교할 수 있다. 어느 설정이 실제 B5 중심에 더 가까운지는 두 팁 끝의 중간점을 같은 `world` 좌표 기준으로 측정해야 판단할 수 있다.

## 부록 · D435i 스티커 모델 실시간 추론

손목 D435i의 640×360 RGB 영상 토픽을 구독해 팀원이 인수인계한 `best.pt`를 CPU로 실행했다. 화면에 클래스·신뢰도·검출 박스를 표시하고, 오분류가 발생한 프레임의 원본 이미지와 검출 결과를 저장했다. 고정 카메라는 시험 당시 토픽 발행자가 0개였다. [팀 모델 인수인계](https://github.com/YEAH-Young-Enginier-Ai-Hardware/ur5e_pbl_ws/blob/docs/sticker-vision-handoff/docs/sticker-vision/README.md)

- 신뢰도 기준 0.25에서 보정판과 배선에 `heavy` 박스가 나타났다. 기준을 0.50으로 올려 저장 영상 4장을 재실행하니 해당 박스가 모두 제외됐다.
- 실제 스티커가 있는 같은 배치의 4프레임에서 노란 **취급주의 2개가 `heavy`로 반복 분류**됐다. 신뢰도는 흰 원통 0.599~0.601, 검은 원통 0.656~0.662였다. 주황색 중량물 스티커는 `heavy` 0.683~0.686이었다.
- 흰색 `HANDLE WITH CARE` 스티커에는 신뢰도 0.25에서 `caution`과 `heavy`가 약 0.39로 겹쳐 출력됐다. 노란 취급주의의 분류는 그대로였다.

![취급주의 스티커를 heavy로 분류한 실제 손목 카메라 영상](sticker-confusion.jpg)

### 추론 재현

인수인계 ZIP의 `best.pt` 경로를 지정한다. CPU의 PyTorch·Ultralytics·OpenCV 환경이 필요하다. 저장 프레임 재현에는 ROS가 필요 없고, 실시간 창은 ROS 2 Humble 환경에서 실행한다.

```bash
python3 src/pbl_perception/tools/sticker_camera_view.py \
  --weights /path/to/best.pt --conf 0.50 \
  docs/midterm/2026-12-12/sticker-repro-frame.jpg

source /opt/ros/humble/setup.bash
ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=77 \
  python3 src/pbl_perception/tools/sticker_camera_view.py \
  --weights /path/to/best.pt --show wrist
```

실시간 창에서 `c`는 취급주의 점검 프레임, `h`는 중량물 점검 프레임을 저장하고 `q`로 종료한다. 원본·박스 이미지·신뢰도 로그의 기본 저장 위치는 `data/real/sticker_handoff_check`이다.
