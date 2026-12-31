# 03. 모델 비교와 첫 후보 선정

[요약](00-executive-summary.md) · [18개 모델·구현 상세](../research/model-comparison.csv) · [측정별 조건 38건](../research/benchmark-references.csv)

**첫 검증은 YuNet 계열과 BlazeFace 단거리 모델로 시작한다.** YuNet은 해상도 변화와 CPU 비용을 추적하기 쉽다. BlazeFace는 작은 고정 입력에서의 지연을 확인할 비교군이다. 사용 권한이 있는 환경에서만 SCRFD-500M을 추가해 작은 얼굴 성능과 비용의 차이를 확인한다. 세 모델의 역할이 달라 속도 순위를 매기지 않는다.

## 같은 연구 안에서 확인되는 차이

아래는 YuNet 논문 표 1의 WIDER FACE 검증 분할, 단일 스케일, i7-12700K, ONNX Runtime CPU 결과다. 단위는 AP 백분율과 평균 추론 ms다. 연구진이 변환한 모델을 비교한 표이고 현재 배포본 재현 결과는 없다. [P41](references.md#p41)

| 모델 | 320² Easy / Medium / Hard | 320² ms | 640² Easy / Medium / Hard | 640² ms |
|---|---:|---:|---:|---:|
| YuNet | 83.6 / 74.7 / 39.5 | 2.2 | 89.9 / 86.9 / 69.1 | 11.3 |
| SCRFD-0.5g | 85.0 / 75.4 / 37.2 | 3.4 | 90.7 / 88.2 / 68.4 | 17.8 |
| RetinaFace-0.25 | 76.5 / 61.1 / 27.1 | 4.2 | 89.3 / 83.1 / 54.1 | 22.0 |
| YOLO5Face-n, 논문 표기 | 85.8 / 79.3 / 44.5 | 7.2 | 90.7 / 88.0 / 73.4 | 20.1 |

YuNet의 320²→640² 변화는 Hard AP **+29.6%p**, 평균 시간 **+9.1ms**다. 원본 입력 결과는 Hard 81.1%와 16.3ms다. 초록의 320² 1.6ms는 표의 2.2ms와 차이가 있어 비교에는 표만 사용했다. 81.1%와 1.6ms를 같은 조건으로 인용하지 않는다. Hard에는 가림과 자세도 작용하므로 8~16px 재현율로 대체할 수 없다. [P41](references.md#p41) [P31](references.md#p31)

SCRFD 논문 표 4는 검증 이미지의 긴 변을 640으로 제한하고 **시간만** VGA 640×480, NVIDIA 2080 Ti에서 측정했다. 연산량은 원문에서 multiply-add로 설명한다. 다른 표의 FLOPs와 통합 환산하지 않는다. [P02](references.md#p02) [M01](references.md#m01)

| 변형 | 파라미터 M | 연산 G | Easy / Medium / Hard (%) | 추론 ms | FP16 가중치 계산값 |
|---|---:|---:|---:|---:|---:|
| 500M | 0.57 | 0.508 | 90.57 / 88.12 / 68.51 | 3.6 | 약 1.14 MB |
| 2.5G | 0.67 | 2.53 | 93.78 / 92.16 / 77.87 | 4.2 | 약 1.34 MB |
| 10G | 3.86 | 9.98 | 95.16 / 93.87 / 83.05 | 4.9 | 약 7.72 MB |

가중치 계산은 반올림된 파라미터 수 × 2바이트다. 그래프와 상수, 정렬, 런타임 작업 공간은 빠져 있다. 10G의 경우 단순 INT8도 약 3.86MB여서 2MB 배포 가설과 충돌한다. 2.5G·10G는 고정밀 비교 후보다.

## 다른 조건의 근거와 한계

| 계열 | 공개 근거 | 프로젝트 판단 |
|---|---|---|
| BlazeFace / MediaPipe | 128² FP16 GPU 추론이 iPhone 7에서 1.8ms다. Pixel 6의 단거리 작업 전체 평균은 CPU 2.94ms, GPU 7.41ms다. [P01](references.md#p01) [M06](references.md#m06) | 장치와 시간 경계가 다르다. 단거리 카드가 권장하는 얼굴 크기는 각 변의 20% 이상이다. 군중의 유일한 검출기로 채택하지 않는다. [M07](references.md#m07) |
| YuNet 배포본 / libfacedetection | OpenCV Zoo README의 소개 문장과 평가 표가 다르다. 표의 기본 모델 Hard AP는 0.7503이다. libfacedetection은 현재 YuNet으로 개명했다. [M03](references.md#m03) [M04](references.md#m04) | 논문, Zoo, C++ 내장 배열을 구분한다. 같은 가중치가 확인된 경우에만 실행기 비용으로 해석한다. |
| Ultra-Light Slim / RFB | 320×240 단일 스케일에서 Hard 39.5/43.8%, 640×480에서 53.9/57.9%다. [M09](references.md#m09) | 작은 파일과 저해상도 손실을 동시에 검증하는 대안이다. |
| FaceBoxes / RetinaFace MobileNet | SCRFD의 동일 표에서 Hard 24.18/47.32%다. [P02](references.md#p02) [P03](references.md#p03) [P04](references.md#p04) | 초기 축소와 문맥·랜드마크의 차이를 비교하는 대조군이다. |
| CenterFace / DBFace | CenterFace의 원본 단일 입력과 증강 Hard가 78.2/87.5%다. DBFace-Small-H는 원본 1회 Hard 72.8%다. [M11](references.md#m11) [M12](references.md#m12) | 다중 스케일 비용과 중심점 기반 후처리를 분리한다. DBFace의 작은 변형 보고 시간을 다른 변형에 붙이지 않는다. [M16](references.md#m16) |
| YOLOv5n-0.5-face | 긴 변 640 기준 Hard 73.82%, 0.447M 파라미터다. [P05](references.md#p05) [M13](references.md#m13) | 모델 이름이 유사하다. 체크포인트와 결합 배포 조건을 확인한 뒤 채택한다. |
| EResFD / FDLite | 일반 합성곱 소형 구조와 BLite의 대안이다. FDLite 표 2는 0.242M, 0.943 GFLOPs로 초록의 0.26M과 다르다. [P06](references.md#p06) [P07](references.md#p07) [P36](references.md#p36) | 재현 가능한 내보내기와 실기기 지연 확보 전에는 자체 구조 설계 참고용으로 둔다. |

**버전 통제**. Zoo의 고정형 2023mar와 동적 2026may, MediaPipe 장거리 희소 모델의 2021년 카드 160×192와 작업 안내 192×192는 파일명을 포함해 따로 기록한다. 실제 텐서 형상이 다른 모델을 강제로 맞추지 않는다. [M03](references.md#m03) [M06](references.md#m06) [M08](references.md#m08) [사용 조건](05-datasets-and-licensing.md)이 충족되지 않으면 공개값 대조만 남긴다.
