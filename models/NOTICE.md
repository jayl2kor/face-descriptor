# 배포 모델과 검증 자료의 출처

## 검출기

`yunet.fd`는 Shiqi Yu의 [OpenCV Zoo YuNet 2023mar](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)의 파라미터를 변경한 배포 형식이다. 저작권 및 허가문은 [MIT 원문](LICENSE.YuNet)에 있다. 합성곱 채널과 검출 헤드의 저장 순서를 바꾸고 전용 헤더와 손상 검사를 추가했다. 원본 가중치로 재학습하지 않았다. 실험용 FP16 및 블록 INT8 파일은 배포본에서 제외한다.

## 선택 모듈

`mesh.fd`와 `landmark-map.csv`는 Google MediaPipe의 [Face Mesh V2 모델 카드](https://storage.googleapis.com/mediapipe-assets/Model%20Card%20MediaPipe%20Face%20Mesh%20V2.pdf), [Face Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker), [표준 얼굴 기하 자료](https://github.com/google-ai-edge/mediapipe/blob/master/mediapipe/modules/face_geometry/data/canonical_face_model.obj)를 사용했다. Google 및 The MediaPipe Authors의 원자료에 대한 [Apache License 2.0](LICENSE.Apache-2.0)을 동봉한다.

**수정 내역**. Face Landmarker task에서 점 좌표 모델만 추출했다. 출력 중 얼굴 존재 점수, 280개 점의 xy와 자세 계산용 깊이 6개를 남기고 가중치를 재배열했다. 앞 106개 또는 240개만 요청할 수 있다. 표면 점을 고를 때 중립 표준 모델의 정점 간 거리를 썼다. 이 순서는 FDSDK에서 정의했으며 다른 SDK와 번호 호환을 보증하지 않는다. 외부 SDK의 실행기나 상용 가중치를 포함하지 않는다.

## 개발용 파일

검증 입력과 모델의 정확한 다운로드 주소와 SHA-256은 [assets.py](../tools/assets.py)에 기록했다. 실행 시에는 다운로드하지 않는다.

- [NASA 우주비행사 Eileen Collins 사진](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.astronaut)은 공개 도메인 자료다. 소스 테스트에 원본 PNG를 넣었다. 반복 배치는 크기·지연 회귀용이다.
- [NASA Group 21](https://commons.wikimedia.org/wiki/File:NASA_Group_21.jpg)과 [2013 class of NASA astronauts](https://commons.wikimedia.org/wiki/File:2013_class_of_NASA_astronauts.jpg)는 NASA 공개 도메인 자료다. 두 사진에 같은 인물이 포함된다.
- [2017 NASA Astronaut Candidate Class at Ellington Field](https://commons.wikimedia.org/wiki/File:2017_NASA_Astronaut_Candidate_Class_at_Ellington_Field_%2844253677894%29.jpg)는 NASA Goddard Space Flight Center, NASA / James Blair, [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) 자료다. 검증 중 축소, 화면 자르기와 수평 이동을 적용했다. 단체 사진 파일 자체는 배포하지 않는다.
- [BlazeFace short-range](https://storage.googleapis.com/mediapipe-assets/MediaPipe%20BlazeFace%20Model%20Card%20%28Short%20Range%29.pdf)는 별도 비교군으로만 사용한다.

사진은 기능 시험 전용이다. NASA 또는 사진 속 인물의 보증이나 제품 추천을 의미하지 않는다. 원본 코드, 배포 가중치, 원학습 데이터, 실제 처리할 영상의 권리는 별도로 검토해야 한다. 원학습 데이터의 상업적 이용 권리와 개별 제품의 배포 적합성은 현재 미확정이다.
