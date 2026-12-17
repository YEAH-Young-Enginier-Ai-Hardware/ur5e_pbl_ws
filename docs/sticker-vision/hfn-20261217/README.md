# D435i 스티커 검출 모델

[통합 패키지 다운로드](./sticker_hfn_release.zip?raw=true) · [SHA-256](sticker_hfn_release.zip.sha256)

YOLO11n 가중치 `best.pt` 하나로 박스와 클래스를 예측한다. 별도 ROI 분류기는 필요 없다.
패키지에는 가중치, `inference.py`, 의존성 목록, 사용 설명서, 예시 사진 3장과 체크섬이 들어 있다.

## 실행

Ubuntu 22.04와 Python 3.10에서 확인했다. 저장소 루트에서 실행한다.

```bash
cd docs/sticker-vision/hfn-20261217
sha256sum -c sticker_hfn_release.zip.sha256
unzip sticker_hfn_release.zip
cd sticker_hfn_release
sha256sum -c SHA256SUMS
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 inference.py --device cpu
```

입력 경로를 생략하면 예시 사진을 처리한다. `predictions/`에서 박스가 표시된 사진과 `results.json`을 확인한다.
다른 사진은 `python3 inference.py frame.jpg`로 처리한다.

| ID | 모델 클래스 | 코드 | 예시 |
| --- | --- | --- | --- |
| 0 | heavy | H · 중량물 | [원기둥 H1](examples/H1.jpg) |
| 1 | fragile | F · 취급주의 | [직육면체 F3](examples/F3.jpg) |
| 2 | normal | N · 일반 | [육각기둥 N2](examples/N2.jpg) |

## 입력과 판정

고정 카메라의 `/front_camera/camera/color/image_raw`를 사용한다. `rgb8`은 BGR로 변환하고 `bgr8`은 그대로 전달한다.
`Detector.detect`의 입력은 OpenCV BGR 배열이며, 각 검출 결과에는 `code`, `score`, 원본 픽셀 좌표 `xyxy`가 포함된다.
검출 입력 크기는 512, 점수 하한은 0.50, NMS IoU는 0.70이다.

```python
from inference import Detector, Vote, in_roi

model = Detector()
vote = Vote()

def inspect_preview(bgr, stamp_seconds):
    boxes = model.detect(bgr)
    candidates = in_roi(boxes, bgr.shape)
    return vote.update(candidates, stamp_seconds), boxes
```

- 위 예시는 물체 한 개를 손으로 검사하는 2D 영역 필터다. 작업대 스티커만 영역에 들어올 경우 오판할 수 있다. 로봇 연동 시 영상 시각의 TCP 자세와 정렬 깊이로 파지 대상에 속한 박스를 선별한 뒤 `Vote`에 전달한다.
- 최근 2.5초 이내 최대 30표 중 최소 10표가 모이고 80% 이상이 현재 클래스와 일치하면 확정한다. 후보가 없거나 여러 개면 기록을 지우고 `HOLD`를 반환한다. 물체를 교체하거나 재파지할 때 `vote.reset()`을 호출한다.
- N은 N1–N5 스티커의 검출 결과다. 미검출을 N으로 변환하지 않는다. 이 패키지는 ROS 토픽을 발행하거나 기존 검사 노드를 변경하지 않는다.

## 평가

D435i(1280×720, 15 fps) 앞에서 사람이 흰색·검은색 물체를 회전시켰다. 원기둥 C3은 아랫면, 직육면체 B4와 육각기둥 H3는 옆면과 아랫면을 촬영했다.
15개 도안의 선별 사진 1,671장을 학습 1,115장, 검증 265장, 시험 291장으로 나눴다. 물체 코드·색상·도안이 같은 촬영본과 재촬영본은 한 세트에 묶었다.
클래스는 촬영 기록에서 가져왔고 기준 박스는 자동으로 생성했다.

| 시험 클래스 | 사진 수 | 위치·클래스 일치 | 오분류 | 미검출 |
| --- | ---: | ---: | ---: | ---: |
| H | 95 | 93 | 1 | 1 |
| F | 96 | 96 | 0 | 0 |
| N | 100 | 99 | 1 | 0 |
| 합계 | 291 | 288 | 2 | 1 |

검출 점수와 기준 박스 IoU가 각각 0.50 이상일 때 위치와 클래스가 일치한 비율은 98.97%다. 일치한 사진 중 한 장에서 추가 박스가 한 개 발생했다.
별도 집계한 시험 mAP50은 99.41%, mAP50–95는 92.96%다.

| 시험 혼동행렬 · 점수 0.50 | 시험 정밀도–재현율 |
| --- | --- |
| ![가로는 정답, 세로는 예측](test/confusion_at_050.png) | ![시험 PR 곡선](test/BoxPR_curve.png) |

[도안별 추론 사례](examples/test_hardest_per_design.jpg) · [오분류 및 미검출](examples/test_errors.jpg) · [추가 박스 전체 화면](examples/extra_N5.jpg)

검은 직육면체의 H2를 N으로, 검은 육각기둥의 N2를 F로 오인했다. H2 한 장은 검출 점수가 0.497로 기준에 미달했다.
이 결과는 고정 카메라에서 손으로 회전시킨 단일 대상에 한정된다. 실제 그리퍼에 의한 가림과 여러 물체가 동시에 보이는 조건은 별도 검증이 필요하다.

### 학습 곡선

사전 학습한 YOLO11n을 배치 크기 24, AdamW로 36에포크 학습하고 검증 성능으로 가중치를 선택했다.

![학습 및 검증 손실과 성능 지표](validation/results.png)
