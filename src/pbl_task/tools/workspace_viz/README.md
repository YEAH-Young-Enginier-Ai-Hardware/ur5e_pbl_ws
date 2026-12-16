# UR5e + AG95 작업공간 시각화

프로젝트 `robot.urdf`(UR5e + AG95 + 손목 카메라)의 기구학으로, 그리퍼를 수직 아래로 향해 물체를 집을 수 있는
위치와 실물 `real_pick`의 케이블 범위 안에 드는 위치를 계산하고 한 페이지로 보여 준다. ROS·MoveIt·MuJoCo 없이
순수 Python과 브라우저에서만 동작한다.

결과 페이지: `docs/workspace/index.html` (같은 폴더의 `grid.json`, `robot.json`을 상대 경로로 불러온다)

```bash
cd docs/workspace && python3 -m http.server 8000    # 브라우저에서 http://localhost:8000
```

`file://`로 직접 열면 브라우저가 JSON 불러오기를 막아 3D 보기와 자세 카드가 비어 보인다.

## 페이지에 있는 것

| 구역 | 내용 |
| --- | --- |
| 위에서 본 지도 | TCP 높이 0.02 / 0.10 / 0.20 / 0.30 / 0.45 m, 25 mm 격자. 수직 집기 가능 여부와 케이블 범위 |
| 옆에서 본 단면 | 베이스를 지나는 X–Z 단면, 20 mm 격자. 자세 제한 없는 TCP 도달 범위(몬테카를로)도 함께 |
| 3D 격자 샘플링 | X·Y −1.0~1.1 m, Z 0~0.9 m, 50 mm 격자. 수직 집기 분류와 접근 방향 17개 중 가능한 수 |
| URDF 로봇 | 실제 링크 메시(약 5만 삼각형). 관절 슬라이더, 격자 점 클릭 시 그 위치를 수직으로 집는 자세 |
| 기준 자세 | `scan`, `scan_high`, `vertical`을 로봇 이미지·설명·관절값·케이블 사용률로. claude.ai에서 열면 자세 추가·공유 가능 |
| 현재 자세 기준 | "케이블 기준: 현재 3D 자세" 또는 3D 색 "현재 자세 기준"을 고르면, 로봇의 현재 관절값을 중심으로 브라우저에서 다시 계산 (Web Worker, 수 초) |

판정 기준:

- **수직 집기**: 그리퍼 수직 아래, 손가락 방향 0~157.5°의 8가지 각각에서 그 방향 또는 180° 뒤집은 방향의 IK 해가 있어야 한다.
- **케이블 범위**: 관절별 ±150, 115, 140, 125, 105, 150°(`real_pick` 기본값)를 기준 자세 둘레로 적용, 한 바퀴 차이는 가장 가까운 각으로 맞춘다.
- **현재 자세 기준**: 위에 더해, 현재 자세와 같은 팔 형태(어깨·팔꿈치·손목 방향)의 해만 인정하고, 관절 이동량을 케이블 범위 대비 비율로 표시한다.
- **충돌**: 팔꿈치·손목·TCP가 상판 아래로 가는 해, 손목이 베이스 기둥(반경 0.11 m, 높이 0.20 m 이하) 안을 지나는 해만 뺀다. 링크 메시, 테이블 다리, 마스트, 고정 카메라, 손가락과 상판의 충돌은 보지 않는다.
- **IK**: 표준 UR5e DH 닫힌 형식(해 최대 8개). 프로젝트 URDF와 최대 약 1.2 mm 차이(`python3 urik.py`로 확인).

## 다시 만들기

```bash
cd src/pbl_task/tools/workspace_viz
python3 urik.py                                  # DH 맞춤 오차, IK 왕복 확인
python3 compute.py  /tmp/ws/workspace.json       # 지도·단면, 4코어 약 3분
python3 grid3d.py   /tmp/ws/grid.json            # 3D 격자, 4코어 약 4분
python3 export_robot.py /tmp/ws/robot.json       # URDF 메시 → JSON (open3d 필요)
python3 build_page.py /tmp/ws ../../../../docs/workspace
```

셀 배치 윤곽은 `src/pbl_cell/cell_layouts.py`가 있으면 그 배치들을, 없으면 지금 실물 배치(`current`) 하나를 그린다.
`--workers`로 프로세스 수를 바꿀 수 있다(시뮬레이션과 같이 돌릴 때는 `nice -n 19`와 적은 수를 권장).
