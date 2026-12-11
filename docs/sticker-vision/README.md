# UR5e 물류 스티커 인식

RealSense 컬러 영상에서 취급주의(클래스 0, `caution`)와 중량물(클래스 1, `heavy`) 스티커의 종류와 위치를 검출하는 YOLO 초기 모델입니다. 영상 37개에서 395장을 라벨링하고, 같은 촬영 묶음이 섞이지 않도록 학습 329장, 검증 42장, 테스트 24장으로 나눴습니다.

## RealSense 담당자 전달물

[인수인계 ZIP](./realsense-handoff.zip)을 풀고 `먼저읽기.txt`에 따라 설치합니다. ZIP에는 학습된 `best.pt`, 추론 코드 `detect.py`, 의존성 목록, 예제 이미지와 검증 지표가 있습니다.

```sh
python -m pip install -r requirements.txt
python detect.py --image sample.jpg
python detect.py --show
```

예제 사진 추론은 PC에서 확인했습니다. 세 번째 명령은 RealSense 연결 장비에서 실행합니다. ROS 2가 고정 카메라를 이미 열었다면 `/front_camera/camera/color/image_raw`의 영상을 BGR 배열로 변환해 `infer()`에 전달합니다. 결과에는 클래스, 신뢰도, 원본 컬러 영상 기준 2D 좌표가 들어 있습니다. 기존 검사 노드에 연동하려면 `heavy → label_H`, `caution → label_F`로 매핑해 `/front_camera/detections_2d` 인터페이스에 맞추는 별도 작업이 필요합니다. 검출 결과가 비어 있으면 일반(N)으로 확정하기 전에 가림과 미검출 가능성을 확인합니다.

## 테스트 결과

테스트 24장의 전체 mAP50은 **0.590**, mAP50–95는 **0.142**입니다. 신뢰도 0.25, IoU 0.5에서 스티커 19개 중 10개를 검출했고 오탐 20개와 미검출 9개가 나왔습니다. 청록색은 정답, 주황색은 모델 예측입니다.

![테스트 24장의 정답 박스와 예측 박스 비교](./test_predictions.jpg)

실물 적용 전에는 로봇을 정지한 상태에서 RealSense로 실제 거리·각도·조명별 오탐과 누락을 확인하세요. 로봇 기준의 3D 위치에는 깊이 정렬과 카메라–로봇 좌표 보정이 필요합니다.
