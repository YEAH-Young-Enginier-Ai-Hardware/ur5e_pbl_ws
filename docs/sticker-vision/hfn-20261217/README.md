# UR5e 고정 D435i 스티커 검사

**[통합용 ZIP 다운로드](./sticker_hfn_release.zip?raw=true)** · [추론 코드](inference.py) · [실행 환경](requirements.txt) · [ZIP 체크섬](sticker_hfn_release.zip.sha256)

YOLO11n이 스티커의 위치와 H·F·N을 한 번에 출력합니다. 모델 파일은 `best.pt` 하나입니다. 기존 V2의 후단 CNN과 `designs.json`은 사용하지 않습니다. 아래 사진은 ZIP을 별도 폴더에 풀고 CPU에서 실행한 결과입니다.

| H 중량물 · 0 heavy | F 취급주의 · 1 fragile | N 일반 · 2 normal |
|---|---|---|
| ![흰 원기둥 H1](examples/H1.jpg) | ![검은 직육면체 F3](examples/F3.jpg) | ![검은 육각기둥 N2](examples/N2.jpg) |

**일반 N은 N1~N5 스티커가 보인다는 뜻입니다.** 기존 프로젝트 문서의 무스티커 규칙과 의미가 다릅니다. 가림, 미검출, 여러 후보가 있는 경우에는 HOLD로 보류하세요.

## 처음 실행하기

ZIP 안에 가중치, 독립 추론 스크립트, requirements.txt, 사용 설명서, 예시 사진 3장과 체크섬이 있습니다. 준비된 Python 환경에서는 압축을 푼 뒤 바로 실행할 수 있습니다. 새 환경을 만드는 절차는 다음과 같습니다.

```bash
unzip sticker_hfn_release.zip
cd sticker_hfn_release
sha256sum -c SHA256SUMS
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 inference.py --device cpu
```

결과는 `predictions/`의 박스 사진과 `results.json`에 저장됩니다. 입력 파일을 지정하려면 `python3 inference.py frame.jpg`를 실행합니다. CPU와 GPU에 따라 점수의 끝자리는 다를 수 있습니다. 시험 환경은 Ubuntu 22.04, Python 3.10, PyTorch 2.6.0, Ultralytics 8.4.212입니다. 배포용 모델에서 학습 PC의 절대 경로를 제거했으며 원본과 499개 텐서가 모두 일치했습니다.

## 시스템 통합

- 고정 카메라의 `/front_camera/camera/color/image_raw`를 사용합니다. RGB8은 BGR로 변환하고 BGR8은 그대로 전달합니다. 디버그 영상은 추론에 사용하지 않습니다.
- `Detector.detect(bgr)`는 전체 화면에서 찾은 모든 박스의 `code`, `score`, `xyxy`를 반환합니다. 좌표는 원본 영상의 픽셀 기준입니다. 입력 크기는 512, 검출 점수는 0.50, NMS IoU는 0.70입니다.
- 한 물체를 손으로 시험할 때만 아래 2D 영역 예시를 씁니다. 실제 로봇에서는 같은 시각의 TCP 자세, 물체 치수, RGB에 정렬한 깊이로 **파지 대상에 속한 후보만** 골라 투표에 넣어야 합니다. 작업대의 스티커만 영역에 들어오면 2D 필터가 이를 잘못 채택할 수 있습니다.
- `Vote`는 최근 2.5초 동안 최대 30개 표를 유지합니다. 단일 후보가 10프레임 이상 모이고 80% 이상이 현재 클래스에 동의하면 판정합니다. 후보가 없거나 여러 개이면 초기화합니다. 물체를 바꾸거나 재파지할 때 `vote.reset()`을 호출합니다.
- 이 패키지는 ROS 메시지를 발행하거나 로봇을 제어하지 않습니다. ROS에서 `label_H`, `label_F`, `label_N`으로 전달하려면 수신 측의 N 처리와 판독 기준도 확인해야 합니다. 80%는 프레임 합의율이며 CNN 점수가 아닙니다.

```python
from inference import Detector, Vote, in_roi

model = Detector()
vote = Vote()

def inspect_preview(bgr, stamp_seconds):
    boxes = model.detect(bgr)
    candidates = in_roi(boxes, bgr.shape)
    return vote.update(candidates, stamp_seconds), boxes
```

## 시험 결과 · 고정 카메라

사람이 D435i 앞에서 흰색과 검은색 물체를 돌려 촬영했습니다. 원기둥 C3은 아랫면, 직육면체 B4와 육각기둥 H3는 아랫면과 옆면을 촬영했습니다. 원본 256개 중 252개에서 210개 촬영 항목과 15개 도안을 포함한 1,671장을 선별했습니다. 물체 코드·색상·도안이 같은 사진과 재촬영본은 하나의 세트로 묶었습니다. 학습 1,115장, 검증 265장, 시험 291장입니다. 클래스는 촬영 기록에서 가져왔고 위치는 자동 생성한 박스를 사용했습니다.

### 실제 추론 기준의 혼동행렬

검출 점수 0.50 이상이고 기준 박스와 IoU가 0.50 이상이면 위치가 일치한 것으로 봅니다. 가로축은 정답, 세로축은 예측입니다. 추가 박스는 정답이 있는 291개와 별도로 셉니다.

![점수 0.50 기준 시험 혼동행렬](test/confusion_at_050.png)

| 정답 | 시험 수 | 위치·분류 일치 | 오분류 | 미검출 |
|---|---:|---:|---:|---:|
| H | 95 | 93 | 1 | 1 |
| F | 96 | 96 | 0 | 0 |
| N | 100 | 99 | 1 | 0 |
| 합계 | 291 | **288 (98.97%)** | 2 | 1 |

정답과 일치한 한 장에서 추가 N 박스도 한 개 나왔습니다. [프레임별 결과](metrics/test_frames.csv)와 [촬영 항목별 결과](metrics/test_groups.csv)에 원본 번호와 판정이 있습니다.

### Ultralytics 성능 그래프

시험 세트 mAP50은 **99.41%**, mAP50–95는 **92.96%**입니다. [수치 원본](metrics/map.json)의 클래스별 값은 정밀도, 재현율, AP50, AP50–95 순서입니다. 아래 자동 생성 혼동행렬은 평가용 점수 하한 0.001을 적용해 낮은 점수의 추가 검출도 포함합니다. 실시간 기준 수치는 위 0.50 표에서 확인하세요. background는 정답과 매칭되지 않은 박스 또는 미검출이며 일반 N과 구별됩니다.

| 데이터 | 혼동행렬 | 정규화 혼동행렬 | 성능 곡선 |
|---|---|---|---|
| 시험 291장 | [원본](test/confusion_matrix.png) | [정규화](test/confusion_matrix_normalized.png) | [PR](test/BoxPR_curve.png) · [F1](test/BoxF1_curve.png) · [정밀도](test/BoxP_curve.png) · [재현율](test/BoxR_curve.png) |
| 검증 265장 | [원본](validation/confusion_matrix.png) | [정규화](validation/confusion_matrix_normalized.png) | [PR](validation/BoxPR_curve.png) · [F1](validation/BoxF1_curve.png) · [정밀도](validation/BoxP_curve.png) · [재현율](validation/BoxR_curve.png) |

| 시험 정밀도–재현율 | 시험 F1–점수 |
|---|---|
| ![PR](test/BoxPR_curve.png) | ![F1](test/BoxF1_curve.png) |

### 학습 과정

RTX 4060 Laptop GPU에서 사전 학습한 YOLO11n을 입력 크기 512, 배치 24, AdamW로 36회 학습했습니다. 검증 결과로 best.pt를 골랐습니다. [학습 이력 CSV](metrics/results.csv)

![훈련과 검증 손실 및 지표](validation/results.png)

## 오류와 도안별 예시

아래는 각 도안에서 오분류·미검출을 우선하고, 그렇지 않으면 점수가 낮은 사진을 뽑은 결과입니다. V는 원본 번호, s는 영상 시작 후 경과 시간입니다. 하늘색은 기준 박스, 초록색은 일치, 빨간색은 오분류입니다.

![15개 도안별 어려운 사례](examples/test_hardest_per_design.jpg)

![추가 검출과 오분류 및 미검출](examples/test_errors.jpg)

- 164번 영상에서 검은 직육면체 H2를 0.67초에 N으로 오인했습니다. 2.00초에는 H 점수가 0.497로 기준에 미달했습니다.
- 247번 영상에서 검은 육각기둥 N2를 3.34초에 F로 오인했습니다.
- 첫 칸의 N5는 정답 위치를 맞췄지만 화면 위쪽에도 N 박스가 생겼습니다. [전체 화면](examples/extra_N5.jpg)에서 확인할 수 있습니다.

## 회전 영상과 다른 환경에서의 확인

시험 사진의 원본 47개 영상에서 75프레임씩 3,525개를 확인했습니다. 이 영상은 위 시험 사진과 같은 촬영에서 나왔습니다. 원본 전체에는 프레임별 기준 박스가 없어 촬영 기록의 클래스와 비교했습니다.

| 입력 크기 | 영상 단위 일치 | 오분류 | 보류 |
|---|---:|---:|---:|
| 512 | 47 | 0 | 0 |
| 320 | 40 | 2 | 5 |

[영상 전체 집계](metrics/motion_summary.csv)는 한 영상에서 유효 표 10개 이상과 80% 합의를 적용했습니다. 320에서는 검은 직육면체 F3를 두 영상에서 H로 오인했습니다. 같은 검출 기록에 실시간 창의 2D 영역과 최근 프레임 규칙을 적용한 [별도 재생 결과](metrics/vote_replay_47.csv)는 일치 2,883프레임, 보류 642프레임, 불일치 0프레임입니다.

**적용 한계**　손목 사진에서는 입력 [512](examples/wrist_512.jpg)에서 1/4, [320](examples/wrist_320.jpg)에서 4/4였으며 두 설정 모두 배경 마커를 H로 오인했습니다. 인쇄지 50개는 입력 512에서 [F 13개](examples/print_F_512.jpg), [H 4개](examples/print_H_512.jpg), 입력 320에서 [F 22개](examples/print_F_320.jpg), [H 21개](examples/print_H_320.jpg)가 위치와 종류 모두 일치했습니다. 512는 이번 고정 카메라 조건의 권장값입니다. 실제 UR5e 파지 중 성능과 여러 작업대 스티커를 동시에 배제하는 성능은 미검증입니다.
