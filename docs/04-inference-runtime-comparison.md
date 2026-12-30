# 04. 추론 엔진과 하드웨어 검증 순서

[요약](00-executive-summary.md) · [측정 경계](07-benchmark-protocol.md) · [라이선스](../research/license-matrix.csv)

## 현재 환경과 장비 우선순위

2026-12-29 KST에 작업 폴더와 장비를 확인했다. 최초 파일은 instruction.md 하나였고 Git 저장소, 기존 SDK, 평가 영상, 모델, 벤치마크가 없었다. uname, lscpu, free, nvidia-smi, df 기준이다.

| 구분 | 관찰 또는 계획 | 결과 사용 범위 |
|---|---|---|
| 현재 확인한 장비 | Ubuntu 20.04.6 x86_64, i9-14900KF, 논리 CPU 32개, 메모리 약 31GiB, RTX 4080 SUPER 16,376MiB, 여유 디스크 약 227GiB | 추후 평가기 검증 및 CPU 대조용. GPU는 필요 시 별도 정확도 확인용 |
| 1차 목표 | Apple Silicon Mac 1대. 세부 칩·메모리·OS·전원 모드 Unknown. 현재 세션에서 xcrun 미확인 | 장치 확보 후 같은 Mac에서 CPU와 Core ML 경로 비교. Linux 기록으로 Mac 성능 판정 불가 |
| 확장 | 목표 iPhone과 Android 보급형·상위 기기, Windows x64 | 기기·OS별 독립 판정. Mac 성공을 모바일 성공으로 전이하지 않음 |

## 실행기별 의사결정

| 후보 | 우선할 실험 | 비용 또는 탈락 조건 |
|---|---|---|
| ONNX Runtime CPU / CoreML EP [R06](references.md#r06) [R08](references.md#r08) | Linux와 Mac의 동일 ONNX 기준선, Mac에서 정적 형상·CoreML EP 추가 | 지원되지 않는 연산의 CPU 복귀와 그래프 분할·복사 비용을 기록 |
| Apple Core ML 및 ANE [R01](references.md#r01) [R02](references.md#r02) [R03](references.md#r03) | 같은 Mac에서 네이티브 경로의 CPU 전용, CPU+GPU, CPU+Neural Engine, 전체 허용 조합 | 허용 장치와 실제 배치를 분리한다. ANE 단독 실행으로 추정하지 않는다. 예측·로딩·첫 실행을 분리 |
| Accelerate / vImage [R05](references.md#r05) | CPU의 NV12 평면 변환, 축소와 재사용 버퍼 기준선 | 풀사이즈 색 변환이 지배적이면 목표 크기로 직접 변환하는 경로 시험 |
| Metal Performance Shaders [R04](references.md#r04) | GPU 텍스처를 이미 가진 경우 축소와 입력 표면 공유 비교 | GPU 업로드와 대기, 재변환 포함 지연이 크면 CPU 경로 유지 |
| LiteRT / 구 TensorFlow Lite [R12](references.md#r12) [R13](references.md#r13) | BlazeFace 배포 형식과 Android/iOS 단말의 CPU·가속 경로 비교 | 모델·가속기·버전별 지원 차이, 정수 변환과 CPU 잔여 연산 확인 |
| XNNPACK [R07](references.md#r07) [R14](references.md#r14) | CPU 커널 대조. LiteRT 또는 ORT 안에서 사용 여부를 명시 | ORT 스레드 풀과 중첩 시 1·2·4 스레드 및 대기 정책 비교 |
| ncnn [R09](references.md#r09) | ARM CPU·Vulkan, Windows와 Android를 아우르는 대조군 | 변환된 출력과 장치 간 전송 확인. Apple은 네이티브 경로 이후 |
| MNN [R10](references.md#r10) | CPU·Metal·OpenCL·Vulkan 중 목표 기기에서 지원되는 경로 | 추가 변환과 패키징 비용을 상쇄하는 실측 이득이 있어야 유지 |
| TNN [R11](references.md#r11) | ARM·x86, Metal·OpenCL 및 예제 기반 변환 가능성 조사 | 현재 툴체인 호환성, 지원 연산자와 유지 비용 확인 후 편입 |

**순서 제안**. 처음에는 ONNX CPU, 네이티브 Core ML, 원래 형식의 LiteRT만 운영한다. 동일 가중치 변환이 검증된 경우에만 실행기 차이를 비교한다. CoreML EP는 네이티브와의 통합 비용이 문제일 때 대조한다. 추가 모바일 엔진은 1차 경로의 미지원 연산, 지연 또는 배포 제약이 확인되면 후보별로 하나씩 시험한다.

## 5ms 안에서 보이지 않는 비용

1080p를 1920×1080, 4K를 UHD 3840×2160으로 두고 패딩 없는 8비트 버퍼를 계산했다. 메모리 단위 MB는 1,000,000바이트다. 실제 버퍼의 stride, 평면 정렬과 동시 보유 개수는 별도 측정한다.

| 한 프레임 | NV12, 픽셀당 1.5바이트 | BGRA, 픽셀당 4바이트 |
|---|---:|---:|
| 1080p | 3.1104 MB | 8.2944 MB |
| UHD 4K | 12.4416 MB | 33.1776 MB |

**4K NV12 한 장을 SDK가 복사해도 10MB를 넘는다.** 320² RGB FP32 텐서는 약 1.23MB, 640²는 약 4.92MB다. 호출자 소유 입력과 SDK 소유 버퍼의 경계를 표시하고 앱 전체 피크도 기록한다. 공유 표면은 숨은 복사가 없는 경우에만 무복사로 분류한다.

1. 입력이 NV12일 때 원본 BGRA 경유, 평면 축소 뒤 변환, 통합 변환을 대조한다. 색 범위·행렬·회전·letterbox와 보간법의 차이를 고정 이미지로 확인한다.
2. 반복 할당과 버퍼 풀을 비교한다. SIMD 정렬과 메모리 레이아웃 변환을 프로파일링한다. 소유권이 끝나기 전에는 재사용하지 않는다.
3. 전 후보 디코딩과 점수 선별 후 디코딩을 비교한다. NMS 전 상한을 조일 때 10명 이상 장면과 겹치는 얼굴의 손실을 기록한다.
4. GPU 제출부터 완료까지, CPU 대기와 큐 체류를 포함한다. 추론 2ms와 추적 1ms가 같은 프레임에서 직렬로 소요되면 나머지는 2ms다. 이는 예산 계산이며 각 단계 P95의 합으로 E2E P95를 대신할 수 없다.
5. FP32 기준 → FP16 → INT8 가중치만 → 활성값 포함 정수 경로를 구별한다. 저장 형식과 실행 정밀도를 따로 적고 대표 보정 표본은 시험 분할에서 제외한다. 초기화·첫 호출·장시간 열화는 별도 기록한다. [R03](references.md#r03) [R08](references.md#r08) [R13](references.md#r13)
