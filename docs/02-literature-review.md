# 02. 어떤 연구를 어떤 실험으로 이어갈 것인가

[요약](00-executive-summary.md) · [논문 44편](../research/paper-references.csv) · [실험 설계](09-experiment-plan.md)

**첫 비교의 질문은 같은 시간 안에 어떤 얼굴이 남고 어떤 얼굴이 사라지는가이다.** 아래의 효과와 위험은 논문에서 가져온 원리를 이 프로젝트에 적용할 때 검증할 가설이다.

## 연구의 연결 관계

- SSD의 다중 해상도 사전 상자에서 BlazeFace는 모바일 GPU의 커널 실행 비용을 고려해 특징 해상도와 앵커 구성을 바꿨다. FaceBoxes는 앞단 축소와 조밀한 앵커로 CPU 쪽 해법을 제시한다. 둘 다 작은 얼굴을 원본 크기로 분리해 검증해야 한다. [P34](references.md#p34) [P01](references.md#p01) [P03](references.md#p03)
- RetinaFace의 다중 과제와 문맥 특징, PyramidBox의 크기별 학습을 출발점으로 SCRFD는 고정된 입력 예산에서 표본과 연산을 어느 단계에 배치할지 검토한다. YuNet은 같은 CPU에서 여러 계열을 다시 평가해 입력 크기 효과를 드러냈다. FDLite의 BLite 백본은 추가 후보다. [P04](references.md#p04) [P32](references.md#p32) [P02](references.md#p02) [P41](references.md#p41) [P36](references.md#p36)
- CenterFace의 중심점 예측과 YOLO5Face의 앵커 기반 회귀는 후처리 비용까지 대조한다. 최근 해상도 연구의 모델·분할이 달라지면 수치 이전을 피한다. [P35](references.md#p35) [P05](references.md#p05) [P37](references.md#p37)
- EResFD의 일반 합성곱 실험, 기하 중앙값 기반 필터 제거, 2025년 B-FPGM의 층별 제거율 탐색을 연결해서 본다. B-FPGM 표의 원 EResFD와 재현 모델 Hard AP는 각각 0.8041, 0.7731이다. 같은 구조명도 학습·평가 조건 고정이 선행되어야 한다. [P06](references.md#p06) [P38](references.md#p38) [P07](references.md#p07)
- 2026년 Anon-NET은 대화 영상의 표현 보전, FIVA는 비식별화와 방어를 다룬다. 여기서는 화면에 들어온 모든 얼굴을 가릴 위치와 시점이 우선이다. 가림 면적은 재식별 방지의 충분조건이 아니다. [P40](references.md#p40) [P39](references.md#p39) 공개 PrivateFrame은 검출·추적 결과를 재사용해 다시 렌더링하는 운영 사례다. [M15](references.md#m15)

## 백본과 실행 비용

| 비교군 | 검증할 원리 | 중단 또는 확대 기준 |
|---|---|---|
| MobileNet·V2·V3·V4 [P33](references.md#p33) [P09](references.md#p09) [P10](references.md#p10) [P11](references.md#p11) | 깊이별 분리 합성곱, 역잔차, 탐색된 블록, 하드웨어별 확장 | 같은 특징 해상도에서 채널 확장 직후의 피크 버퍼와 연산자별 시간을 비교 |
| ShuffleNetV2·GhostNet [P12](references.md#p12) [P13](references.md#p13) | 채널 분리·재배열과 저비용 특징 생성 | 분할·결합 과정의 복사 때문에 지연이 늘면 일반 합성곱 유지 |
| EfficientNet-Lite [R15](references.md#r15) | 모바일 친화 연산과 해상도·폭 조절 | 축소 폭별 INT8 지원과 작은 얼굴 손실을 같이 기록 |
| MobileOne·RepVGG [P14](references.md#p14) [P15](references.md#p15) | 학습 시 다중 분기를 배포 시 합성곱으로 접기 | 변환 전후 출력 오차, 모델 크기, 실기기 시간 모두 확인 |
| FastViT·EfficientFormer [P16](references.md#p16) [P17](references.md#p17) | 혼합 구조와 지연 인식 설계 | 고해상도 특징에서 메모리가 급증하거나 일부 연산이 CPU로 돌아오면 후순위 |
| 경량 FPN·문맥·P2 [P18](references.md#p18) [P19](references.md#p19) [P32](references.md#p32) | 높은 공간 해상도와 주변 정보로 작은 얼굴 보완 | P3부터 시작한 모델에 한 요소씩 추가하고 크기 구간별 개선 확인 |

같은 FLOPs에서도 읽고 쓰는 바이트, 텐서 배치 변환, 동시 실행 폭, 커널 호출 수와 장치 동기화가 다르다. 블록별 벽시계 시간과 실제 계산 장치를 먼저 확인한다. 분류 모델의 논문 지연을 검출 지연으로 환산하지 않는다. [P12](references.md#p12) [P01](references.md#p01) [P06](references.md#p06) [P44](references.md#p44)

## 작은 얼굴과 학습 비용

원본 축소에서 이미 사라진 세부 묘사는 특징 피라미드만으로 복구하기 어렵다. **입력 경로**에서는 전역 단일 해상도, 이미지 피라미드, 겹치는 타일, 저해상도 탐색 뒤 원본 ROI 정밀화 순으로 비교한다. 타일은 경계 중복과 호출 수, ROI는 첫 탐색에 잡히지 않은 얼굴을 별도 집계한다. **특징 경로**에서는 P2와 문맥 블록, **학습 경로**에서는 크기별 샘플링, 작은 얼굴 복사·붙여넣기, 어려운 사례 재학습을 한 번에 하나씩 추가한다. 합성 표본은 사용권과 실제 분포 차이를 기록한다. [P18](references.md#p18) [P19](references.md#p19) [P20](references.md#p20) [P32](references.md#p32) [P28](references.md#p28)

| 방법 | 기대 효과와 정확도 위험 | 상대 공수와 호환성 확인 |
|---|---|---|
| 저해상도 학습 → 점진적 해상도 확대 | 초기 학습량 절감 가능. 최종 해상도의 작은 표본이 적으면 편향 | 중. 배포 형상별 검증과 해상도 고정 학습 대조군 |
| Teacher–Student 출력 증류와 특징 증류 [P25](references.md#p25) [P26](references.md#p26) | 학생의 약한 특징을 보완할 수 있으나 교사의 누락·편향도 전파 | 높음. 교사 권리와 학습 메모리 확인, 특징 어댑터 배포 제외 |
| 어려운 양성·음성 채굴 [P28](references.md#p28) | 가림 재현율과 배경 오탐 개선 가능. 주석 누락을 음성으로 오학습할 위험 | 중. 재검수와 반복 샘플 상한, 추론 그래프 불변 |
| FP16, INT8 PTQ, QAT [P27](references.md#p27) [R03](references.md#r03) [R08](references.md#r08) [R13](references.md#r13) | 저장량과 대역폭 감소 여지. 낮은 점수·작은 좌표의 오차가 임계값을 넘을 수 있음 | 낮음→높음. FP16 뒤 대표 표본 PTQ, 정수 커널 이익이 확인된 경우에만 QAT |
| 연산자 융합·구조 재매개변수화 [P14](references.md#p14) [P15](references.md#p15) | 중간 버퍼·호출 축소. 정규화 통계나 패딩 차이로 출력 변동 | 중. 변환 전후 회귀 시험 및 장치별 그래프 확인 |
| 구조화 가지치기·하드웨어 인식 NAS [P07](references.md#p07) [P10](references.md#p10) | 채널·층을 실제 제거해 지연 개선 시도. 희소율과 속도 이득이 비례하지 않을 수 있음 | 높음. 정렬 단위로 줄여 재학습하고 장치 실측으로 선택 |

## 영상에서의 시간 정보

매 프레임 독립 검출을 대조군으로 둔다. SORT의 칼만 필터와 할당은 상자만으로 동작한다. ByteTrack은 높은 점수로 연결하지 못한 트랙에 낮은 점수의 검출을 다시 대응시킨다. 얼굴 영상에서 같은 이득이 나는지는 교차·가림 직후의 ID 전환과 노출로 검증한다. [P21](references.md#p21) [P22](references.md#p22)

검출을 건너뛴 구간은 Lucas–Kanade 희소 광류와 칼만 예측을 비교한다. 신뢰할 수 있는 점이 적거나 역방향 오차가 커지면 재검출한다. 얼굴별 Siamese 추적과 랜드마크 추적은 얼굴 수에 따른 비용을 먼저 확인한다. 특징 재사용은 장면 전환 시 캐시 폐기와 워핑 비용까지 포함한다. 속도 이득이 적으면 매 프레임 경량 전역 검출과 조건부 정밀화로 단순화한다. [R16](references.md#r16) [P23](references.md#p23) [P24](references.md#p24) [실패별 대응](11-risks-and-open-questions.md)을 적용한다.
