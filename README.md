# 실물 UR5e 손목 카메라 Hand-Eye 캘리브레이션 검증

UR5e, AG95, 손목 D435i로 **카메라 YAML 보정 미적용(CAD 기본값)**과 **직접 구한 hand-eye YAML**을 비교했다. 같은 B5 촬영 프레임과 시작 자세를 사용해 검출 중심과 50 mm 호버 경로를 확인했다.

## RViz 비교

회색은 YAML 미적용, 주황색은 hand-eye 적용 후 같은 B5가 검출된 위치다. 추정 중심의 수평 차이는 **215.8 mm**였다.

![RViz에서 비교한 회색 CAD 박스와 주황색 hand-eye 박스](docs/midterm/2026-12-12/rviz-calibration-closeup.png)

같은 시작 자세에서 MoveIt으로 계산한 두 TCP 경로다. 이 비교 경로는 프리뷰용이다.

![카메라 YAML 미적용과 hand-eye 적용의 B5 호버 TCP 경로](docs/midterm/2026-12-12/b5-cad-vs-handeye-planning-preview.png)

## 실물 호버 결과

직접 구한 hand-eye를 적용해 같은 B5 배치에서 실물 호버를 실행했다. 정지 TCP의 `world` 좌표는 **X 365.92 mm, Y −22.02 mm, Z 90.53 mm**였다. 검출 윗면과 그리퍼 형상으로 추정한 손가락 끝 간격은 **49.2 mm**다. 실제 B5 중심 대비 X·Y 오차는 미계측이다.

[캘리브레이션 값, 검증 조건과 결과, RViz 전체 화면](docs/midterm/2026-12-12/README.md)
