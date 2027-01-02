# 배포 모델과 검증 자료의 출처

## 검출기

`yunet.fd`는 Shiqi Yu의 [OpenCV Zoo YuNet 2023mar](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)의 파라미터를 변경한 배포 형식이다. 저작권 및 허가문은 [MIT 원문](LICENSE.YuNet)에 있다. 합성곱 채널과 검출 헤드의 저장 순서를 바꾸고 전용 헤더와 손상 검사를 추가했다. `yunet.fd` 자체는 재학습하지 않았다. 실험용 FP16 및 블록 INT8 파일은 배포본에서 제외한다.

### 80px 동영상 검출기

`scan-80.f16`은 위 YuNet의 색상 필터를 휘도에 맞추고 앞쪽 층의 가중치를 옮긴 뒤, 1채널 입력과 한 가지 크기의 출력 격자로 [다시 학습한 모델](../tools/fit_scan.py)이다. 영상의 매 프레임에서 현재 얼굴 후보와 5개 특징점을 계산한다. 합성곱에 배치 정규화를 반영하고 FP16으로 저장했다. 빌드 시 네이티브 라이브러리에 포함한다. [YuNet의 저작권과 MIT 허가문](LICENSE.YuNet)을 배포물에 동봉한다.

- SHA-256 `54530fe11dc5bd244decdadd375e9aec3f240d89c9f0e7d8e22465fc68ff4f34`

## 선택 모듈

`mesh.fd`와 `landmark-map.csv`는 Google MediaPipe의 [Face Mesh V2 모델 카드](https://storage.googleapis.com/mediapipe-assets/Model%20Card%20MediaPipe%20Face%20Mesh%20V2.pdf), [Face Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker), [표준 얼굴 기하 자료](https://github.com/google-ai-edge/mediapipe/blob/master/mediapipe/modules/face_geometry/data/canonical_face_model.obj)를 사용했다. Google 및 The MediaPipe Authors의 원자료에 대한 [Apache License 2.0](LICENSE.Apache-2.0)을 동봉한다.

**수정 내역**. Face Landmarker task에서 점 좌표 모델만 추출했다. 출력 중 얼굴 존재 점수, 280개 점의 xy와 자세 계산용 깊이 6개를 남기고 가중치를 재배열했다. 앞 106개 또는 240개만 요청할 수 있다. 표면 점을 고를 때 중립 표준 모델의 정점 간 거리를 썼다. 이 순서는 FDSDK에서 정의했으며 다른 SDK와 번호 호환을 보증하지 않는다. 외부 SDK의 실행기나 상용 가중치를 포함하지 않는다.

### 192px 고속 106점 모델

`mesh-192.fd`의 원본은 Google과 The MediaPipe Authors의 [Face Landmark with Attention](https://storage.googleapis.com/mediapipe-assets/face_landmark_with_attention.tflite)이다. [MediaPipe CPU 그래프](https://github.com/google-ai-edge/mediapipe/blob/master/mediapipe/modules/face_landmark/face_landmark_cpu.pbtxt)와 [출력 텐서 정의](https://github.com/google-ai-edge/mediapipe/blob/master/mediapipe/modules/face_landmark/tensors_to_face_landmarks_with_attention.pbtxt)를 참고했다. [Apache License 2.0](LICENSE.Apache-2.0)을 동봉한다.

[변환 도구](../tools/pack_attention.py)로 192×192 얼굴 특징, 얼굴 존재 점수, 기본 얼굴 104점과 자세용 깊이 6개, 양쪽 눈 영역과 홍채 중심 두 점의 계산에 필요한 파라미터만 추출했다. 눈꺼풀과 입술의 추가 보정 출력은 포함하지 않는다. 가중치를 전용 실행 순서로 재배열하고 헤더 및 손상 검사를 추가했다. 배포 형식과 실행 코드는 FDSDK에서 작성했다. `tests/data/attention-106.json`은 아래 NASA 사진 일부에 대해 원본 모델이 출력한 좌표를 같은 106점 순서로 정리한 회귀 시험 자료다.

- 원본 SHA-256 `883b7411747bac657c30c462d305d312e9dec6adbf8b85e2f5d8d722fca9455d`
- 변환본 SHA-256 `92a619fb63a3722f89c4ed548d87e5c21fa405240c1445452ab2510b6f3e0950`

### WSP 106점 모델

`mesh-192-wsp.fd`는 위의 `mesh-192.fd`에서 [가중치 변환 도구](../tools/program_106.py)로 만들었다. 같은 [Apache License 2.0](LICENSE.Apache-2.0)을 적용한다. 첫 합성곱에서 RGB 가중치를 더한 휘도 필터와 기존 RGB 필터를 함께 저장했다. 얼굴과 눈 영역의 회귀식 중 바이트가 일치하는 행을 합쳐 499개를 427개로 줄이고 대응표를 추가했다. 재학습하지 않았다. 실행 시 원본에서 검출 상자의 긴 변이 96px 이상이면 중앙 128×128의 휘도와 중간 특징 맵의 경계 확장을 사용한다. 그보다 작으면 192×192 RGB로 실행한다.

- WSP 변환본 SHA-256 `bdab31b70201eb8a79b0c798797c9983c194b36d5a6fc81d0247bee7f92d541f`

### 112px 근거리 106점 모델

`mesh-112.fd`는 위 MediaPipe 가중치에서 휘도 필터와 얼굴 특징을 옮기고 얼굴·눈 회귀 계수를 [보정한 모델](../tools/fit_near.py)이다. [Apache License 2.0](LICENSE.Apache-2.0)을 동봉한다. 얼굴당 중앙 112×112를 입력으로 사용한다. 아래에 명시한 NASA Goddard Space Flight Center / James Blair의 [2017년 단체 사진](https://commons.wikimedia.org/wiki/File:2017_NASA_Astronaut_Candidate_Class_at_Ellington_Field_%2844253677894%29.jpg)([CC BY 2.0](https://creativecommons.org/licenses/by/2.0/))에서 12개 얼굴 영역을 잘라 회전, 크기, 좌우 반전, 밝기와 흐림을 바꿔 보정에 사용했다. 얼굴 104점에는 원 모델 좌표와의 차이를 학습했다. 양쪽 홍채는 기존 눈 전용 신경망의 예측을 이용해 별도의 선형 회귀식을 각각 학습했다. 보정용 사진은 배포 파일에 포함하지 않는다.

- 112px 변환본 SHA-256 `e679b14dd55af1ecd9075bda6f93562a532b0c12362e114d094e139bd457870f`

### 80px 고속 106점 모델

`mesh-80.fd`는 위 112px 모델의 합성곱 가중치와 좌표 회귀식을 바탕으로, 중간 잔차 블록 세 개를 줄이고 80×80 휘도 입력에 맞춰 [CPU에서 다시 학습한 파생 모델](../tools/fit_lite.py)이다. 192px RGB 모델이 만든 좌표, 얼굴 존재 점수, 눈 영역과 자세 정보를 학습 목표로 사용했다. 홍채는 각 눈의 8×8 특징에서 별도로 추정한다. [Apache License 2.0](LICENSE.Apache-2.0)을 동봉한다.

학습용 얼굴은 NASA Goddard Space Flight Center, NASA / James Blair의 [2017년 단체 사진](https://commons.wikimedia.org/wiki/File:2017_NASA_Astronaut_Candidate_Class_at_Ellington_Field_%2844253677894%29.jpg)([CC BY 2.0](https://creativecommons.org/licenses/by/2.0/))에서 잘라서 회전, 반전, 확대·축소, 부분 가림, 위치, 변형, 밝기와 흐림을 바꿨다. 원본 사진과 학습용 입력은 배포 파일에 넣지 않는다.

시험판 7에서는 시험판 6의 80px 모델을 [추가 학습](../tools/fit_stable.py)했다. 위 2017년 사진의 12개 얼굴과 NASA의 [1996년 사진](https://commons.wikimedia.org/wiki/File:Group_portrait_of_1996_astronaut_candidates.jpg) 및 [2000년 사진](https://commons.wikimedia.org/wiki/File:NASA_Astronaut_Group_18.jpg)에서 자른 60개 얼굴을 사용했다. 밝기, 흐림, 기울기, 잘림과 위치를 바꾼 입력에 256px·192px 두 모델의 좌표를 투영했다. 2000년 사진 17명의 홍채 중심을 수기로 표시해 눈 회귀식을 보정했다. 사진 원본이나 학습 패치는 배포하지 않는다.

시험판 8에서는 [가중치 변환 및 학습 도구](../tools/program_lite.py)로 시험판 7의 427×288 회귀 가중치를 특잇값 분해한 뒤 상위 48개 성분을 남겼다. 128채널 잔차 블록 두 개를 제거하고 위 학습용 얼굴 72명의 변형 영상으로 두 행렬과 합성곱을 함께 최적화했다. 2000년 사진의 수동 홍채 표시에서 각 눈의 15×11 밝기 표본을 이용하는 위치 보정 필터 두 개를 학습했다. 평가용 2004·2025년 사진은 학습에서 제외했다. 원 모델과 같은 [Apache License 2.0](LICENSE.Apache-2.0)을 적용한다.

- 시험판 8의 80px 모델 SHA-256 `a740d06ae85a70aa5e154125b029e4b46561e83173bfc69a29e691c7878b094b`
- 시험판 7의 80px 모델 SHA-256 `b5adddf54d0bee1b7fdb389c73d1efe80c319c00888fcc71820a8ee71a126ffe`
- 시험판 6의 80px 모델 SHA-256 `c43fef9fd104d462edfb068c4c69f33c065664f3ddeec02d195b83a3b97a5080`

### 64px 동영상 106점 모델

`mesh-64.fd`는 시험판 8의 `mesh-80.fd`를 바탕으로 한 [Apache License 2.0](LICENSE.Apache-2.0) 모델이다. 마지막 특징 추출 단계의 128개 채널에서 96개를 골라 연결된 필터와 좌표 가중치를 함께 줄였다. 64×64 입력에 맞게 자세와 좌표를 다시 학습하고 눈 주변 보정 모델을 갱신했다. [가중치 변환과 학습 코드](../tools/fit_compact.py)와 [측정 및 재현 방법](../docs/25-compact-106.md)을 공개한다.

- SHA-256 `babc935607ecace7ce8060fad4179ab633cacddd446cb4fcf98793ff6ca0da60`

시험판 9의 두 새 모델은 위 1996년, 2000년, 2017년 사진과 NASA/JSC의 [1994년 사진](https://commons.wikimedia.org/wiki/File:NASA_Astronaut_Group_15.jpg), NASA의 [1998년 사진](https://commons.wikimedia.org/wiki/File:Astronaut_class_of_1998.jpg), NASA/Robert Markowitz의 [2009년 사진](https://commons.wikimedia.org/wiki/File:Astronaut_class_group_20.jpg)에서 가져온 140명의 얼굴로 학습했다. 얼굴과 배경을 잘라 크기, 위치, 반전, 밝기, 회전, 부분 가림을 바꿨다. [사진별 학습 및 평가 구분](../tests/data/compact.json)과 [기존 학습 자료](../tests/data/recall.json)를 함께 사용한다. 원본 사진과 훈련용 입력은 모델 파일에 포함하지 않는다.

## 개발용 파일

검증 입력과 모델의 정확한 다운로드 주소와 SHA-256은 [assets.py](../tools/assets.py)에 기록했다. 실행 시에는 다운로드하지 않는다.

- [NASA 우주비행사 Eileen Collins 사진](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.astronaut)은 공개 도메인 자료다. 소스 테스트에 원본 PNG를 넣었다. 반복 배치는 크기·지연 회귀용이다.
- [NASA Group 21](https://commons.wikimedia.org/wiki/File:NASA_Group_21.jpg)과 [2013 class of NASA astronauts](https://commons.wikimedia.org/wiki/File:2013_class_of_NASA_astronauts.jpg)는 NASA 공개 도메인 자료다. 두 사진에 같은 인물이 포함된다. `tests/data/duo.jpg`는 NASA Group 21 원본의 두 인물을 포함하는 영역(x=3072, y=200, 1152×2048)을 756×1344로 줄인 공개 도메인 시험 자료다. APK와 ZIP의 2명 입력은 이 사진에서 가로 위치를 이동한 네 프레임이다.
- [2017 NASA Astronaut Candidate Class at Ellington Field](https://commons.wikimedia.org/wiki/File:2017_NASA_Astronaut_Candidate_Class_at_Ellington_Field_%2844253677894%29.jpg)는 NASA Goddard Space Flight Center, NASA / James Blair, [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) 자료다. 검증에 축소, 화면 자르기와 수평 이동을 적용했다. 112px 보정과 80px 학습에 사용해 두 모델의 독립 평가에서 제외했다. 원본 파일은 배포하지 않는다.
- NASA의 [2004년 사진](https://commons.wikimedia.org/wiki/File:2004_class_of_astronauts.jpg)과 [2025년 사진](https://commons.wikimedia.org/wiki/File:2025_Astronaut_Candidate_Class.jpg)은 시험판 7의 검증용이다. 각 사진에서 10명씩 잘라 홍채 중심을 표시하고 위치, 크기, 기울기와 밝기를 바꿔 영상을 만들었다. 두 사진을 학습에 쓰지 않았다. 위 1996·2000년 사진과 이 두 사진은 각 파일 설명에 공개 도메인으로 표시되어 있다. [NASA 이미지 이용 안내](https://www.nasa.gov/nasa-brand-center/images-and-media/)를 참고한다.
- NASA의 [2021년 사진](https://commons.wikimedia.org/wiki/File:Jsc2021e062834.jpg)에서 자른 얼굴 10개는 이동, 재진입, 큰 얼굴 평가용이다. 카메라 영상의 출처와 사용한 구간은 [시험판 9 보고서](../docs/25-compact-106.md)에 있다.
- [BlazeFace short-range](https://storage.googleapis.com/mediapipe-assets/MediaPipe%20BlazeFace%20Model%20Card%20%28Short%20Range%29.pdf)는 별도 비교군으로만 사용한다.

사진은 위에 설명한 모델 개발과 기능 시험에 사용했다. NASA 또는 사진 속 인물의 보증이나 제품 추천을 의미하지 않는다. 원본 코드, 배포 가중치, 원학습 데이터, 실제 처리할 영상의 권리는 별도로 검토해야 한다. 원학습 데이터의 상업적 이용 권리와 개별 제품의 배포 적합성은 현재 미확정이다.
