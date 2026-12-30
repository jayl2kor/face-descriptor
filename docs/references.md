# 근거 자료와 읽는 법

[요약](00-executive-summary.md) · [논문 목록 CSV](../research/paper-references.csv) · [벤치마크 출처 CSV](../research/benchmark-references.csv) · [사용 조건 CSV](../research/license-matrix.csv)

조사일 2026-12-29 KST. 공개 영문·중문 문서, 원 논문, 프로젝트별 README와 라이선스를 대조했다. 논문 연도는 원칙적으로 초기 공개 연도이며 학회·권호 연도와 다를 수 있다. P44는 온라인 공개 초록 기준이다. 영구 링크가 없는 저장소 문서는 조사일의 기본 브랜치 기준이다. 실험 착수 시 해당 버전의 커밋과 파일 해시를 별도로 고정한다.

- **공개값**은 저자나 공급사가 보고한 값이다. 측정 환경이 다른 값은 별개 관찰로 유지한다.
- **계산**은 본문의 크기·메모리·시간 식에서 유도했다. **제안**은 실험 조건 또는 판정 규칙이며 **가설**은 반증할 주장이다. **실측**은 직접 수집한 결과에만 쓴다. 이번 단계의 환경 확인 외에 성능 실측은 없다.
- **Unknown**은 확인한 자료로 특정 조건을 확정하지 못했다는 뜻이다. 권한이나 성능을 추정해 채우지 않는다. 출처 간 차이는 각 절에 남겼다.
- [모델 CSV](../research/model-comparison.csv)의 `evidence_ids`는 이 문서의 원문 ID다. `benchmark_ids`의 첫 T 행은 대표 AP의 근거이며 나머지는 같은 계열의 비교 조건이다. `license_id`는 권리표의 L 행과 연결된다. 해당 모델의 원본과 파생 배포본이 다르면 표기된 버전에만 조건을 적용한다.
- AP 열은 백분율이고, 원문에서 0~1로 보고한 값은 100을 곱했다. 처리량은 FPS, 시간은 ms로 유지한다. `-`는 비해당, `Unknown`은 자료 부족이다.
- 재검색 예시로 영문 ‘face detection SDK iPhone 7 technical requirements’, ‘lightweight mobile face detection WIDER FACE’, 중문 ‘人脸检测 小模型 视频检测’ 등을 사용했다. 검출 논문의 선행 연구와 이를 재평가한 후속 논문은 [문헌 검토](02-literature-review.md)에서 연결한다.

## 검출 모델과 공개 저장소

| ID | 원문 | 사용 범위 |
|---|---|---|
| <a id="m01"></a>M01 | [InsightFace · SCRFD](https://github.com/deepinsight/insightface/blob/master/detection/scrfd/README.md) | VGA 표, CPU 단일 스레드 표, 가중치·변환 안내 |
| <a id="m02"></a>M02 | [InsightFace · License](https://github.com/deepinsight/insightface/blob/master/README.md#license) | 코드, 데이터, 학습 모델 사용 조건 |
| <a id="m03"></a>M03 | [OpenCV Zoo · YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) | 형상과 모델 버전, 평가 도구 표 및 MIT 조건 |
| <a id="m04"></a>M04 | [Shiqi Yu · YuNet (구 libfacedetection)](https://github.com/ShiqiYu/YuNet) | 프로젝트 이름 변경, SIMD와 CPU 성능표 |
| <a id="m05"></a>M05 | [Shiqi Yu · YuNet.train](https://github.com/ShiqiYu/YuNet.train/blob/master/README.md) | WIDER FACE 기반 학습 경로와 내보내기 |
| <a id="m06"></a>M06 | [Google AI Edge · Face Detector](https://developers.google.com/edge/mediapipe/solutions/vision/face_detector/index) | 모델군, Pixel 6 전체 작업 지연 표 |
| <a id="m07"></a>M07 | [Google · BlazeFace short-range 카드](https://storage.googleapis.com/mediapipe-assets/MediaPipe%20BlazeFace%20Model%20Card%20%28Short%20Range%29.pdf) | 2021년 카드의 입력과 권장 조건, 라이선스 |
| <a id="m08"></a>M08 | [Google · BlazeFace sparse full-range 카드](https://storage.googleapis.com/mediapipe-assets/MediaPipe%20BlazeFace%20Sparse%20Model%20Card%20%28Full%20Range%29.pdf) | 2021년 카드. 현재 작업 안내와 형상 차이 |
| <a id="m09"></a>M09 | [Linzaer · Ultra-Light-Fast-Generic-Face-Detector-1MB](https://github.com/Linzaer/Ultra-Light-Fast-Generic-Face-Detector-1MB/blob/master/README.md) | Slim/RFB, 단일 스케일과 단말별 측정 |
| <a id="m10"></a>M10 | [Shifeng Zhang · FaceBoxes](https://github.com/sfzhang15/FaceBoxes/blob/master/README.md) | Caffe 학습·모델 배포와 평가 |
| <a id="m11"></a>M11 | [Star-Clouds · CenterFace](https://github.com/Star-Clouds/CenterFace/blob/master/README.md) | SIO와 다중 스케일·반전 분리 |
| <a id="m12"></a>M12 | [dlunion · DBFace](https://github.com/dlunion/DBFace/blob/master/README.md) | 원본 단일 스케일, 모델별 용량 |
| <a id="m13"></a>M13 | [deepcam-cn · YOLO5Face](https://github.com/deepcam-cn/yolov5-face/blob/master/README.md) | ShuffleNetV2 파생 모델, TensorRT 표 |
| <a id="m14"></a>M14 | [NAVER · EResFD](https://github.com/clovaai/EResFD/blob/main/README.md) | WACV 2024 결과와 평가 절차 |
| <a id="m15"></a>M15 | [InsightFace · PrivateFrame](https://github.com/deepinsight/insightface/blob/master/python-package/insightface/app/privateframe/README.md) | 영상 추적과 렌더 분리 및 별도 모델 조건 |
| <a id="m16"></a>M16 | [dlunion · DBFace 중문 설명](https://github.com/dlunion/DBFace/blob/master/README.cn.md) | 원본 1.3 MB 변형의 전방 계산 조건 |
| <a id="m17"></a>M17 | [InsightFace · SCRFD 500M 설정](https://github.com/deepinsight/insightface/blob/master/detection/scrfd/configs/scrfd/scrfd_500m.py) | 백본, PAFPN, 앵커 생성기 |
| <a id="m18"></a>M18 | [InsightFace · SCRFD 2.5G 설정](https://github.com/deepinsight/insightface/blob/master/detection/scrfd/configs/scrfd/scrfd_2.5g.py) | PAFPN과 앵커 생성기 |
| <a id="m19"></a>M19 | [InsightFace · SCRFD 10G 설정](https://github.com/deepinsight/insightface/blob/master/detection/scrfd/configs/scrfd/scrfd_10g.py) | PAFPN과 앵커 생성기 |
| <a id="m20"></a>M20 | [DBFace Small 정의](https://github.com/dlunion/DBFace/blob/master/train/small/dbface.py) | 작은 백본과 중심·상자·점 출력 |
| <a id="m21"></a>M21 | [YOLOv5n-0.5 설정](https://github.com/deepcam-cn/yolov5-face/blob/master/models/yolov5n-0.5.yaml) | ShuffleV2Block, 앵커 및 결합부 |
| <a id="m22"></a>M22 | [Ultra-Light · RFB 구조](https://github.com/Linzaer/Ultra-Light-Fast-Generic-Face-Detector-1MB/blob/master/vision/ssd/mb_tiny_RFB_fd.py) | SSD 기반 검출과 특징 추출기 |

## 런타임과 연산

| ID | 원문 | 사용 범위 |
|---|---|---|
| <a id="r01"></a>R01 | [Apple · MLComputeUnits](https://developer.apple.com/documentation/coreml/mlcomputeunits) | 허용 연산 장치 조합 |
| <a id="r02"></a>R02 | [Apple · Optimize your Core ML usage](https://developer.apple.com/videos/play/wwdc2022/10027/) | 로딩, 예측, Xcode 성능 분석 |
| <a id="r03"></a>R03 | [Apple · Core ML model compression](https://developer.apple.com/videos/play/wwdc2023/10047/) | 가중치 압축과 실행 평가 |
| <a id="r04"></a>R04 | [Apple · MPSImageLanczosScale](https://developer.apple.com/documentation/metalperformanceshaders/mpsimagelanczosscale) | Metal 영상 축소 후보 |
| <a id="r05"></a>R05 | [Apple · vImage 색 변환](https://developer.apple.com/documentation/Accelerate/converting-luminance-and-chrominance-planes-to-an-argb-image) | 휘도와 색차 평면 변환 |
| <a id="r06"></a>R06 | [ONNX Runtime · CoreML EP](https://onnxruntime.ai/docs/execution-providers/CoreML-ExecutionProvider.html) | 정적 형상 및 실행 옵션 |
| <a id="r07"></a>R07 | [ONNX Runtime · XNNPACK EP](https://onnxruntime.ai/docs/execution-providers/Xnnpack-ExecutionProvider.html) | 자체 스레드 풀 및 경합 |
| <a id="r08"></a>R08 | [ONNX Runtime · Quantization](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html) | 정적 보정, 정확도 디버깅 |
| <a id="r09"></a>R09 | [Tencent · ncnn](https://github.com/Tencent/ncnn/blob/master/README.md) | CPU·Vulkan, 변환과 빌드 대상 |
| <a id="r10"></a>R10 | [Alibaba · MNN](https://github.com/alibaba/MNN/blob/master/README.md) | 모바일 GPU와 CPU 경로 |
| <a id="r11"></a>R11 | [Tencent · TNN](https://github.com/Tencent/TNN/blob/master/README.md) | 여러 백엔드 및 얼굴 검출 예제 |
| <a id="r12"></a>R12 | [Google AI Edge · LiteRT](https://developers.google.com/edge/litert/overview) | 지원 대상과 가속 구성 |
| <a id="r13"></a>R13 | [Google AI Edge · PTQ](https://developers.google.com/edge/litert/conversion/tensorflow/quantization/post_training_quantization) | 부동소수점 및 정수 변환, 대표 표본 |
| <a id="r14"></a>R14 | [Google · XNNPACK](https://github.com/google/XNNPACK/blob/master/README.md) | CPU 커널과 플랫폼 |
| <a id="r15"></a>R15 | [TensorFlow · EfficientNet-Lite](https://blog.tensorflow.org/2020/03/higher-accuracy-on-vision-models-with-efficientnet-lite.html) | 모바일 친화 구조와 정수 양자화 |
| <a id="r16"></a>R16 | [OpenCV · Optical Flow](https://docs.opencv.org/3.4.0/db/d7f/tutorial_js_lucas_kanade.html) | Lucas–Kanade 광류와 영상 피라미드 |

## 데이터셋

| ID | 원문 | 사용 범위 |
|---|---|---|
| <a id="d01"></a>D01 | [WIDER FACE 공식 사이트](https://shuoyang1213.me/WIDERFACE/index.html) | 분할, 평가, CC BY-NC-ND 표시 |
| <a id="d02"></a>D02 | [TU Graz · AFLW](https://ivc.tugraz.at/research-project/aflw-dataset/) | 특징점, 신청 절차, 상업 이용 제한 |
| <a id="d03"></a>D03 | [UFDD 공식 사이트](https://ufdd.info/) | 열화 조건과 배포 안내 |
| <a id="d04"></a>D04 | [MobiFace](https://mobiface.github.io/) | 기관 요청 조건과 휴대폰 영상 |
| <a id="d05"></a>D05 | [Salzburg · PLUSFiaQ](https://www.wavelab.at/sources/plusfiaq/) | 다중 얼굴 ID, 주석 품질 유의 사항 |
| <a id="d06"></a>D06 | [Oxford VGG · VPCD](https://www.robots.ox.ac.uk/~vgg/data/Video_Person_Clustering/) | 트랙 규모와 원영상의 별도 권리 |
| <a id="d07"></a>D07 | [YouTube Faces](https://www.cs.tau.ac.il/~wolf/ytfaces/) | 영상 및 검출 결과 파일 형식 |

## 논문과 기술 보고서

| ID | 원문 | 사용 범위 |
|---|---|---|
| <a id="p01"></a>P01 | [BlazeFace: Sub-millisecond Neural Face Detection on Mobile GPUs (2019)](https://arxiv.org/abs/1907.05047) | 고정 해상도와 앵커 수를 줄이는 전면 카메라 기준선 |
| <a id="p02"></a>P02 | [Sample and Computation Redistribution for Efficient Face Detection (2021)](https://arxiv.org/abs/2105.04714) | 표본 및 연산 재배분을 각각 검증 |
| <a id="p03"></a>P03 | [FaceBoxes: A CPU Real-time Face Detector with High Accuracy (2017)](https://arxiv.org/abs/1708.05234) | 빠른 초기 축소와 조밀한 앵커의 상충 |
| <a id="p04"></a>P04 | [RetinaFace: Single-stage Dense Face Localisation in the Wild (2019)](https://arxiv.org/abs/1905.00641) | 다중 과제와 랜드마크의 비용 |
| <a id="p05"></a>P05 | [YOLO5Face: Why Reinventing a Face Detector (2021)](https://arxiv.org/abs/2105.12931) | 경량 YOLO와 얼굴 전용 헤드 비교 |
| <a id="p06"></a>P06 | [EResFD: Rediscovery of the Effectiveness of Standard Convolution for Lightweight Face Detection (2022)](https://arxiv.org/abs/2204.01209) | 일반 합성곱을 대조군으로 채택 |
| <a id="p07"></a>P07 | [B-FPGM: Lightweight Face Detection via Bayesian-Optimized Soft FPGM Pruning (2025)](https://arxiv.org/abs/2501.16917) | EResFD 후속 연구로 구조화 가지치기 검토 |
| <a id="p08"></a>P08 | [LatentSync: Taming Audio-Conditioned Latent Diffusion Models for Lip Sync with SyncNet Supervision (2024)](https://arxiv.org/abs/2412.09262) | 립싱크 연구의 전처리와 상용 SDK를 분리 |
| <a id="p09"></a>P09 | [MobileNetV2: Inverted Residuals and Linear Bottlenecks (2018)](https://arxiv.org/abs/1801.04381) | 역잔차와 선형 병목 |
| <a id="p10"></a>P10 | [Searching for MobileNetV3 (2019)](https://arxiv.org/abs/1905.02244) | 하드웨어 인식 탐색과 활성화 비용 |
| <a id="p11"></a>P11 | [MobileNetV4 -- Universal Models for the Mobile Ecosystem (2024)](https://arxiv.org/abs/2404.10518) | 여러 가속기용 블록과 해상도 비교 |
| <a id="p12"></a>P12 | [ShuffleNet V2: Practical Guidelines for Efficient CNN Architecture Design (2018)](https://arxiv.org/abs/1807.11164) | 메모리 접근과 병렬성 고려 |
| <a id="p13"></a>P13 | [GhostNet: More Features from Cheap Operations (2019)](https://arxiv.org/abs/1911.11907) | 값싼 특징 생성과 실제 메모리 이동 비교 |
| <a id="p14"></a>P14 | [MobileOne: An Improved One millisecond Mobile Backbone (2022)](https://arxiv.org/abs/2206.04040) | 학습 시 분기를 추론 시 통합 |
| <a id="p15"></a>P15 | [RepVGG: Making VGG-style ConvNets Great Again (2021)](https://arxiv.org/abs/2101.03697) | 단순 합성곱으로 변환한 뒤 동등성 확인 |
| <a id="p16"></a>P16 | [FastViT: A Fast Hybrid Vision Transformer using Structural Reparameterization (2023)](https://arxiv.org/abs/2303.14189) | 토큰 혼합과 메모리 접근 비용 |
| <a id="p17"></a>P17 | [EfficientFormer: Vision Transformers at MobileNet Speed (2022)](https://arxiv.org/abs/2206.01191) | 지연 인식 설계 대조군 |
| <a id="p18"></a>P18 | [Feature Pyramid Networks for Object Detection (2016)](https://arxiv.org/abs/1612.03144) | 여러 해상도 특징을 결합 |
| <a id="p19"></a>P19 | [Finding Tiny Faces (2016)](https://arxiv.org/abs/1612.04402) | 문맥과 이미지 피라미드 비용 검토 |
| <a id="p20"></a>P20 | [Slicing Aided Hyper Inference and Fine-tuning for Small Object Detection (2022)](https://arxiv.org/abs/2202.06934) | 타일 중첩과 병합 비용 측정 |
| <a id="p21"></a>P21 | [Simple Online and Realtime Tracking (2016)](https://arxiv.org/abs/1602.00763) | 칼만 예측과 할당의 기준선 |
| <a id="p22"></a>P22 | [ByteTrack: Multi-Object Tracking by Associating Every Detection Box (2021)](https://arxiv.org/abs/2110.06864) | 낮은 점수 상자를 기존 트랙에 재연결 |
| <a id="p23"></a>P23 | [Fully-Convolutional Siamese Networks for Object Tracking (2016)](https://arxiv.org/abs/1606.09549) | 표적별 탐색 비용과 드리프트 검증 |
| <a id="p24"></a>P24 | [Deep Feature Flow for Video Recognition (2016)](https://arxiv.org/abs/1611.07715) | 키프레임 특징의 광류 기반 재사용 |
| <a id="p25"></a>P25 | [Distilling the Knowledge in a Neural Network (2015)](https://arxiv.org/abs/1503.02531) | 교사 출력 분포를 학생 학습에 사용 |
| <a id="p26"></a>P26 | [FitNets: Hints for Thin Deep Nets (2014)](https://arxiv.org/abs/1412.6550) | 중간 특징 정합은 별도 실험 |
| <a id="p27"></a>P27 | [Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference (2017)](https://arxiv.org/abs/1712.05877) | 정수 연산 및 모의 양자화 검증 |
| <a id="p28"></a>P28 | [Training Region-based Object Detectors with Online Hard Example Mining (2016)](https://arxiv.org/abs/1604.03540) | 어려운 음성과 양성 표본의 선택 편향 검토 |
| <a id="p29"></a>P29 | [Pushing the Limits of Unconstrained Face Detection: a Challenge Dataset and Baseline Results (2018)](https://arxiv.org/abs/1804.10275) | 악천후와 흐림 및 위양성 스트레스 시험 |
| <a id="p30"></a>P30 | [MobiFace: A Novel Dataset for Mobile Face Tracking in the Wild (2018)](https://arxiv.org/abs/1805.09749) | 휴대폰 영상 추적 실패 조건 검토 |
| <a id="p31"></a>P31 | [WIDER FACE: A Face Detection Benchmark (2015)](https://arxiv.org/abs/1511.06523) | 공식 AP와 자체 크기별 재현율을 분리 |
| <a id="p32"></a>P32 | [PyramidBox: A Context-assisted Single Shot Face Detector (2018)](https://arxiv.org/abs/1803.07737) | 주변 문맥과 크기 기반 표본 변형 검토 |
| <a id="p33"></a>P33 | [MobileNets: Efficient Convolutional Neural Networks for Mobile Vision Applications (2017)](https://arxiv.org/abs/1704.04861) | 깊이별 분리 합성곱 대조군 |
| <a id="p34"></a>P34 | [SSD: Single Shot MultiBox Detector (2015)](https://arxiv.org/abs/1512.02325) | BlazeFace의 사전 상자 기반 선행 연구 |
| <a id="p35"></a>P35 | [CenterFace: Joint Face Detection and Alignment Using Face as Point (2019)](https://arxiv.org/abs/1911.03599) | 중심점 기반 검출과 정렬 결합 |
| <a id="p36"></a>P36 | [FDLite: A Single Stage Lightweight Face Detector Network (2024)](https://arxiv.org/abs/2406.19107) | 추가 경량 모델과 재현 조건 검토 |
| <a id="p37"></a>P37 | [The Impact of Image Resolution on Face Detection: A Comparative Analysis of MTCNN, YOLOv XI and YOLOv XII models (2025)](https://arxiv.org/abs/2507.23341) | 해상도별 검출 성능 후속 연구 |
| <a id="p38"></a>P38 | [Filter-Pruning of Lightweight Face Detectors Using a Geometric Median Criterion (2023)](https://arxiv.org/abs/2311.16613) | EResFD 가지치기와 B-FPGM 사이의 선행 연구 |
| <a id="p39"></a>P39 | [FIVA: Facial Image and Video Anonymization and Anonymization Defense (2023)](https://arxiv.org/abs/2309.04228) | 가림 면적과 실제 식별 위험을 구분 |
| <a id="p40"></a>P40 | [Now You See Me, Now You Don't: A Unified Framework for Expression Consistent Anonymization in Talking Head Videos (2026)](https://arxiv.org/abs/2601.11635) | 최근 대화 영상 연구와 다중 얼굴 누락 문제의 범위 비교 |
| <a id="p41"></a>P41 | [YuNet: A Tiny Millisecond-level Face Detector (2023)](https://home.cis.rit.edu/~cnspci/references/dip/face_recognition/yunet2023.pdf) | 원문 표 1로 해상도별 AP와 지연을 짝지음. 초록 지연과 분리 |
| <a id="p42"></a>P42 | [Detecting Masked Faces in the Wild With LLE-CNNs (2017)](https://openaccess.thecvf.com/content_cvpr_2017/papers/Ge_Detecting_Masked_Faces_CVPR_2017_paper.pdf) | MAFA의 최소 얼굴 크기와 가림 유형 |
| <a id="p43"></a>P43 | [FDDB: A Benchmark for Face Detection in Unconstrained Settings (2010)](https://people.cs.umass.edu/~elm/papers/fddb.pdf) | 타원 주석과 별도 ROC 평가 |
| <a id="p44"></a>P44 | [Benchmarking deep learning inference engines, runtimes, and optimization pipelines for face detection on embedded platforms (2026)](https://www.sciencedirect.com/science/article/abs/pii/S0141933126001134) | 공개 초록만 확인. 하드웨어와 런타임 조합별 평가의 최근 사례 |
