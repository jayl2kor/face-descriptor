# 갤럭시 시험판 9의 1·2명 검출과 106점

**기본 모드의 검출과 106점 처리 시간은 시험판 8의 45.0–52.9%였다.** 개발 PC 한 코어에서 360p·720p·1080p, 1·2명, NV12·RGBA를 조합한 12개 조건의 P50이다. 각 조건에서 시간을 이전의 2/3 이하로 줄이는 목표를 충족했다. 두 버전을 같은 30fps 프레임으로 번갈아 실행한 NV12 시험에서도 48.0–51.4%였다.

- **검출과 좌표**　사진 기반 15,120건에서 106점까지 얻지 못한 얼굴은 13건에서 0건으로 줄었다. 106점의 흔들림은 줄었고, 720p·1080p에서 사람이 표시한 홍채 중심과의 평균 차이는 조금 커졌다.
- **적용 범위**　시험판 9의 `Face106.open(context, 96)` 또는 검출 96/80px 자동, `LITE_64`, CPU 1스레드를 사용한다. GPU와 NPU는 사용하지 않는다. 첫 호출과 고정 해상도 검출의 단축률은 더 작다.
- **기기 검증**　ARM64 실행 결과와 메모리는 에뮬레이션으로 확인했다. Galaxy S10과 iPhone 7의 호출 시간, 발열, BytePlus 대비 성능과 106점 3ms 성공률은 별도 실기기 측정 대상이다. [APK·AAR·네이티브 ZIP](https://github.com/jayl2kor/face-descriptor/releases/tag/v0.1.0-android.9) · [측정 방법](android-106.md)

![Android ARM64에서 반환한 홍채 포함 106점. 첫 번째 사진은 1명 샘플, 뒤의 두 사진은 2명 샘플이다](../benchmarks/compact64/preview.jpg)

## 한 코어에서 측정한 호출 시간

비교 기준은 [v0.1.0-android.8](https://github.com/jayl2kor/face-descriptor/releases/tag/v0.1.0-android.8)의 검출 긴 변 96px와 80px 랜드마크다. Linux의 Intel Core i9-14900KF에서 두 버전을 같은 Clang 19, Release, AVX2·FMA 설정으로 빌드했다. `taskset`으로 논리 CPU 8 하나에 고정했다. 회전 방향별 추가 실험은 CPU 14 하나를 썼다. 수치는 **시험판 8 → 9** 순서이며 시간 단위는 ms다.

측정 구간은 메모리에 올라온 카메라 형식의 프레임을 받아 얼굴 검출, 추가 검사, 추적, 전원 106점과 좌표 검사까지 마칠 때다. 앱 시작, 모델 로딩, 프레임 준비·디코딩, 카메라 읽기, 화면 그리기와 필터 처리는 제외한다. 106점 열은 해당 프레임에 나온 모든 얼굴을 합한 시간이다. 단계별 중앙값의 합은 전체 중앙값과 다를 수 있다.

### 연속 처리

[기본 샘플 원자료](../benchmarks/compact64/compare.jsonl)는 앱에 포함된 4프레임을 반복한다. 1080p는 확대 입력이라 새 피사체가 추가되지 않는다. 매 실행마다 첫 호출을 따로 기록하고 20프레임 예열 후 600프레임씩 4회 측정했다. 표의 각 열은 회차별 통계의 중앙값이다. 두 버전 모두 28,800프레임, 얼굴 43,200건을 모두 처리했다.

| NV12 | 검출 P50 | 전원 106점 P50 | 합계 P50 | 합계 P95 | 첫 호출 합계 | P50 비율 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 360p 1명 | 0.090 → 0.030 | 0.101 → 0.057 | 0.192 → 0.087 | 0.201 → 0.093 | 0.318 → 0.219 | 45.4% |
| 360p 2명 | 0.089 → 0.029 | 0.201 → 0.113 | 0.290 → 0.143 | 0.304 → 0.149 | 0.405 → 0.285 | 49.2% |
| 720p 1명 | 0.093 → 0.031 | 0.103 → 0.057 | 0.196 → 0.088 | 0.210 → 0.094 | 0.329 → 0.250 | 45.0% |
| 720p 2명 | 0.095 → 0.031 | 0.206 → 0.116 | 0.301 → 0.147 | 0.325 → 0.157 | 0.430 → 0.323 | 48.8% |
| 1080p 1명 | 0.096 → 0.032 | 0.103 → 0.057 | 0.199 → 0.090 | 0.210 → 0.095 | 0.350 → 0.283 | 45.2% |
| 1080p 2명 | 0.095 → 0.032 | 0.204 → 0.115 | 0.299 → 0.147 | 0.322 → 0.155 | 0.441 → 0.324 | 49.1% |

| RGBA | 검출 P50 | 전원 106점 P50 | 합계 P50 | 합계 P95 | 첫 호출 합계 | P50 비율 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 360p 1명 | 0.086 → 0.035 | 0.105 → 0.058 | 0.191 → 0.093 | 0.206 → 0.099 | 0.320 → 0.236 | 48.8% |
| 360p 2명 | 0.085 → 0.034 | 0.209 → 0.116 | 0.295 → 0.151 | 0.313 → 0.160 | 0.420 → 0.295 | 51.0% |
| 720p 1명 | 0.092 → 0.040 | 0.105 → 0.059 | 0.197 → 0.099 | 0.209 → 0.103 | 0.327 → 0.276 | 50.2% |
| 720p 2명 | 0.092 → 0.039 | 0.210 → 0.118 | 0.303 → 0.157 | 0.330 → 0.163 | 0.451 → 0.333 | 51.9% |
| 1080p 1명 | 0.098 → 0.044 | 0.108 → 0.060 | 0.207 → 0.104 | 0.229 → 0.112 | 0.383 → 0.302 | 50.5% |
| 1080p 2명 | 0.096 → 0.043 | 0.216 → 0.122 | 0.312 → 0.165 | 0.341 → 0.181 | 0.483 → 0.381 | 52.9% |

12가지 조건에서 전체 평균 시간은 이전의 45.0–52.7%, P95는 44.8–53.1%였다. 전원 106점의 P50은 55.4–56.4%였다. 첫 호출은 전체 화면에 YuNet을 사용하므로 68.9–84.4%였다. 연속 처리는 한 코어를 계속 쓰는 조건이다.

### 30fps 입력과 카메라 방향

[시간 간격을 둔 측정](../benchmarks/compact64/paced.jsonl)은 한 버전씩 300프레임을 처리했다. CPU 열은 대기를 포함한 프로세스 CPU 사용률로 코어 1개를 계속 쓰면 100%다. 안드로이드 앱 CPU 사용률은 여기에 포함되지 않는다. 유휴 시간 동안 코어 주파수와 절전 상태가 바뀌어 연속 처리와 절대 시간이 다르고 인원순으로 증가하지 않는 경우가 있다.

[같은 프레임을 번갈아 처리하는 측정](../benchmarks/compact64/paired-30fps.jsonl)은 한 번의 30fps 주기마다 두 버전을 모두 실행한다. 24회 예열 후 304프레임을 처리하며 어느 버전이 먼저 실행되는지 균등하게 바꾼다. 두 방식의 절대 시간은 따로 비교한다.

| NV12 | 개별 실행 P50 | 개별 실행 P95 | 개별 CPU % | 교차 실행 P50 | 교차 실행 P95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 360p 1명 | 0.235 → 0.116 | 0.261 → 0.138 | 0.73 → 0.37 | 0.225 → 0.111 | 0.252 → 0.131 |
| 360p 2명 | 0.340 → 0.177 | 0.360 → 0.206 | 1.04 → 0.56 | 0.329 → 0.169 | 0.365 → 0.197 |
| 720p 1명 | 0.416 → 0.167 | 0.487 → 0.254 | 1.28 → 0.57 | 0.242 → 0.118 | 0.299 → 0.154 |
| 720p 2명 | 0.389 → 0.217 | 0.423 → 0.264 | 1.21 → 0.70 | 0.336 → 0.169 | 0.391 → 0.213 |
| 1080p 1명 | 0.281 → 0.157 | 0.321 → 0.175 | 0.88 → 0.49 | 0.255 → 0.122 | 0.299 → 0.149 |
| 1080p 2명 | 0.393 → 0.200 | 0.421 → 0.229 | 1.21 → 0.63 | 0.366 → 0.185 | 0.398 → 0.206 |

720p를 [150프레임씩 4회 더 측정](../benchmarks/compact64/paced-720-repeat.jsonl)한 P50은 1명 0.275 → 0.139ms, 2명 0.375 → 0.209ms였다. 별도의 [센서 방향별 검증](../benchmarks/compact64/rotations-30fps.jsonl)에서는 NV12의 Y와 UV 쌍을 미리 돌려 놓고 SDK에 보정 각도를 전달했다. 0°·90°·180°·270° × 세 해상도 × 두 인원의 24개 조합에서 버전당 7,296프레임을 모두 처리했고 교차 실행 P50 비율은 41.9–54.4%였다.

### 고정 해상도와 작은 얼굴

[224·320·480px 고정 검출](../benchmarks/compact64/sizes.jsonl)은 실험을 위해 시험판 9의 64px 랜드마크를 직접 지정했다. 이 설정은 검출망을 줄이지 않는다. 각 입력당 600프레임을 한 번씩 측정했다.

| 검출 긴 변 | 720p 1명 합계 P50 | 720p 2명 합계 P50 | 360p~1080p 전체 P50 비율 |
| --- | ---: | ---: | ---: |
| 224px | 0.504 → 0.457 | 0.606 → 0.517 | 84.5–93.9% |
| 320px | 0.947 → 0.906 | 1.052 → 0.964 | 90.5–96.1% |
| 480px | 2.002 → 1.946 | 2.115 → 2.001 | 94.6–102.1% |

360p 2명에 480px를 지정한 경우 2.093 → 2.136ms로 약 2.1% 느려졌다. 고정 크기의 18개 조건은 2/3 목표에 도달하지 못했다. 1–2명 위주로 속도가 중요하면 `96`을 사용한다.

[얼굴 폭별 720p 시험](../benchmarks/compact64/stress.jsonl)은 얼굴 폭이 짧은 변의 10%·25%·35%인 1·2명 영상이다. 총 7,680프레임에서 시험판 9의 P50은 이전의 37.9–51.4%, P95는 61.1–102.7%였다. 얼굴 폭 10%의 1명 조건에서 P95는 0.283 → 0.291ms였다. 얼굴이 작고 확인이 어려울수록 재검사가 늘어날 수 있다.

## 누락과 좌표 품질

[시험 데이터](../tests/data/recall.json)의 2004년·2025년 사진에서 학습에 쓰지 않은 20명을 잘라 합성했다. 1·2명, 두 번째 사람 입장, 낮은 밝기와 얼굴 기울기를 포함한다. 짧은 변 대비 얼굴 폭은 조건별 8–60%다. 해상도마다 3,680프레임에서 5,040개 얼굴을 기대한다. [판정 코드](../tools/recall_106.py)는 기준 상자와 겹침 비율(IoU)이 0.5 이상인 얼굴을 일대일로 짝짓고 106점이 유효한지 확인한다.

| 입력 | 초기 320px + 256px | 시험판 8 | 시험판 9 | 기준과 짝이 없는 검출 8 → 9 |
| --- | ---: | ---: | ---: | ---: |
| [360p](../benchmarks/compact64/quality-360.json) | 4,900 | 5,036 | 5,040 | 4 → 0 |
| [720p](../benchmarks/compact64/quality-720.json) | 4,883 | 5,037 | 5,040 | 1 → 0 |
| [1080p](../benchmarks/compact64/quality-1080.json) | 4,872 | 5,034 | 5,040 | 4 → 0 |
| 합계 | 14,655 | 15,107 | 15,120 | 9 → 0 |

초기판은 `f9f6e95`의 검출기와 256px 모델이다. 세 버전 모두 106점을 반환한 얼굴만 아래 비교에 썼다. 수치는 각 기준 상자 대각선 길이의 %다. **106점 차이**는 초기판 출력까지의 평균 거리다. **홍채 오차**는 사람이 표시한 두 홍채 중심까지의 거리다. **흔들림**은 기준 상자의 평행 이동을 뺀 뒤 연속 프레임의 같은 점 사이 거리를 평균했다. 초기판 출력도 오차가 있으므로 106점 차이만으로 절대 정확도를 판단할 수 없다.

| 입력 | 공통 얼굴 / 연속 쌍 | 106점 차이 | 차이 P95 | 홍채 오차 | 홍채 P95 | 흔들림 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 360p | 4,896 / 4,234 | 0.9334 → 0.8640 | 1.5402 → 1.4943 | 0.5444 → 0.5432 | 1.3395 → 1.2133 | 0.0922 → 0.0168 |
| 720p | 4,882 / 4,222 | 0.9258 → 0.8513 | 1.5626 → 1.4885 | 0.4997 → 0.5062 | 1.1589 → 1.1541 | 0.1106 → 0.0586 |
| 1080p | 4,868 / 4,208 | 0.9311 → 0.8670 | 1.5727 → 1.5096 | 0.4969 → 0.5051 | 1.1558 → 1.1253 | 0.0862 → 0.0384 |

세 해상도 모두 흔들림과 106점 차이가 줄었다. 홍채 오차 평균은 720p에서 0.0065%p, 1080p에서 약 0.0083%p 증가했다. 두 입력 모두 홍채 오차 P95는 줄었다. 눈에 정밀하게 붙이는 필터는 이 차이를 실제 카메라에서 확인하는 것이 좋다.

### 화면을 가득 채우는 얼굴

![큰 얼굴과 화면 가장자리에서 잘린 얼굴의 ARM64 106점](../benchmarks/compact64/large.jpg)

[원본 사진의 얼굴을 확대·회전한 시험](../tools/closeup_106.py)에서 720p·1080p를 합쳐 완전히 보이는 288장과 화면 경계에서 잘린 128장을 따로 셌다. [개발 PC](../benchmarks/compact64/close.jsonl)와 [Android ARM64 에뮬레이션](../benchmarks/compact64/arm64.json)의 FP16·FP32에서 각각 416장 모두 얼굴 1개, IoU 0.5 이상, 유효한 106점 조건을 통과했다. 상자의 일치와 점 개수를 확인한 시험이다.

잘린 128장 중 ARM64 각 경로에서 98장은 106점 중 일부가 화면 밖에 있었다. 가려진 윤곽도 추정해 반환하므로 필터에서 픽셀을 직접 읽을 때는 좌표가 이미지 안인지 검사한다. 완전히 보이는 288장에서는 이런 사례가 없었다.

### 움직임과 재입장

[2021년 사진](../tests/data/compact.json)에서 학습에 쓰지 않은 10명으로 평행 이동, 확대·축소, 회전을 주는 [64프레임 영상](../tools/motion_106.py)을 만들었다. 얼굴을 원래 위치와 크기로 역변환한 뒤 두 버전 모두 연속으로 106점을 반환한 지점끼리 비교했다. 아래 표는 움직임을 보정하고 남은 점별 이동량의 평균이다. 단위는 기준 얼굴 대각선의 %다.

| 입력 | 1명 | 2명 | 큰 얼굴 | 중간 입장 | 퇴장 후 재입장 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [360p](../benchmarks/compact64/motion-360.json) | 0.244 → 0.144 | 0.344 → 0.160 | 0.211 → 0.129 | 0.385 → 0.184 | 0.240 → 0.153 |
| [720p](../benchmarks/compact64/motion-720.json) | 0.248 → 0.137 | 0.288 → 0.145 | 0.217 → 0.132 | 0.330 → 0.152 | 0.243 → 0.152 |
| [1080p](../benchmarks/compact64/motion-1080.json) | 0.255 → 0.147 | 0.311 → 0.151 | 0.222 → 0.141 | 0.328 → 0.150 | 0.251 → 0.149 |

- 해상도당 3,200프레임과 얼굴 4,100건이다. 세 해상도에서 106점을 얻은 얼굴은 12,300건 중 12,248건에서 12,300건으로 늘었다. 기준에 없는 상자는 245건에서 13건으로 줄었다. 시험판 9의 추가 상자는 720p 7건, 1080p 6건으로 모두 재입장 시나리오에서 나왔다. 빈 프레임에서는 두 버전 모두 추가 검출이 없었다.
- 합성 영상에서 사용하는 얼굴 주변에 단체 사진 속 이웃 얼굴 일부가 보이는 경우가 있다. 이 때문에 짝이 없는 상자를 전부 배경 오탐으로 해석하면 안 된다. 106점 평균이 개선돼도 개별 부위가 항상 좋아지지는 않았다. 예를 들어 720p 재입장에서 두 홍채의 잔여 이동량은 0.0765%에서 0.0789%로 늘었다.
- [장시간 반복 검사](../benchmarks/compact64/drift.json)는 720p의 같은 4프레임을 1·2명 각각 9,000프레임 반복했다. 첫 주기의 같은 프레임과 비교해 시험판 9의 최대 단일 점 차이는 0.000068픽셀이었다. 두 버전 모두 ID 변경은 없었다. 같은 프레임이 돌아올 때 오차가 누적되는지를 확인하는 검사다.

## 대화 영상

공개 영상 네 개를 사용했다. 구도와 확대 비율을 바꾼 재생은 같은 원본을 공유한다. 개발 중 누락과 편향을 찾아 수정하는 데도 이 영상을 썼다. 독립적인 현장 검증은 추후 필요하다.

| 번호 | 자료 | 구간 | 구성 |
| --- | --- | --- | --- |
| 1 | [NASA와 뉴욕 과학관 대화](https://commons.wikimedia.org/wiki/File%3ANASA_Astronaut_Discusses_Life_In_Space_With_New_York_Hall_Of_Science_Museum_%E2%80%93_July_18%2C_2025_%28jsc2025m000131%29.webm) | 4분 30초부터 20초 | 1명 |
| 2 | [NASA와 CNN 대화](https://commons.wikimedia.org/wiki/File%3ANASA_Astronauts_Discuss_Life_In_Space_With_CNN_%E2%80%93_July_9%2C_2025_%28iss073m261901550%29.webm) | 1분 30초부터 20초 | 2명 |
| 3 | [NASA 인터뷰 영상](https://commons.wikimedia.org/wiki/File%3AMeet_Artemis_Team_Member_Stephanie_Wilson.webm) | 58초부터 5초 | 1명, 어두운 장면과 화면 전환 |
| 4 | [NASA와 챌린저 러닝 센터 대화](https://commons.wikimedia.org/wiki/File%3ANASA_Astronauts_Discuss_Life_In_Space_With_Challenger_Learning_Center_%E2%80%93_Friday%2C_March_20%2C_2026_%28iss074m260791523_NASA_Astronauts_Discuss_Life_In_Space_With_Challenger_Learning_Center_260320%29.webm) | 1분 45초부터 20초 | 2명, 작은 얼굴과 옆모습 |

### 프레임마다 인물별 위치 확인

[인물마다 고정한 영역](../tools/interview_106.py) 안에 얼굴 중심이 있고 106점이 모두 나오면 성공으로 셌다. 두 사람을 한 사람으로 중복 집계하지 않는다. 얼굴 위치가 그 영역 안에서 정확히 맞는지는 다음 ARM64 검사에서 별도로 확인한다.

[영상 1·2](../benchmarks/compact64/interview.json)와 [영상 3·4](../benchmarks/compact64/additional.json)에서 총 9,150프레임을 이어서 확인했다. 예상 얼굴 15,150건 중 완료 건수는 **14,440 → 15,150건**, 중복·영역 외 상자는 **274 → 0건**이었다. 화면이 바뀌는 영상 3에서 두 버전 모두 ID가 한 번 바뀌었다.

[영상 1·2 시간](../benchmarks/compact64/interview.jsonl)과 [영상 3·4 시간](../benchmarks/compact64/additional.jsonl)은 150프레임 단위로 나눠 네이티브 도구에서 재생했다. 구간마다 다시 시작하고 예열하므로 전체 영상을 이어서 본 품질 검사와 추적 이력이 다르다. 아래는 구간별 통계의 중앙값이다. 16가지 조건의 P50은 이전의 45.0–58.7%, 구간 평균의 평균은 49.4–66.9%, P95는 51.4–95.5%였다. 재검사가 필요한 작은 얼굴에서는 느린 프레임의 개선 폭이 작았다.

| 영상 | 구도 | 인원 | 위치와 106점 완료 8 → 9 / 예상 | 합계 P50 | 합계 P95 |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | 세로 360p | 1명 | 600 → 600 / 600 | 0.197 → 0.115 | 0.325 → 0.246 |
| 2 | 세로 360p | 2명 | 1198 → 1200 / 1200 | 0.295 → 0.171 | 0.396 → 0.243 |
| 1 | 세로 720p | 1명 | 600 → 600 / 600 | 0.216 → 0.126 | 0.348 → 0.260 |
| 2 | 세로 720p | 2명 | 1199 → 1200 / 1200 | 0.314 → 0.183 | 0.419 → 0.269 |
| 1 | 세로 1080p | 1명 | 600 → 600 / 600 | 0.232 → 0.136 | 0.371 → 0.279 |
| 2 | 세로 1080p | 2명 | 1198 → 1200 / 1200 | 0.331 → 0.192 | 0.444 → 0.278 |
| 1 | 가로 720p | 1명 | 600 → 600 / 600 | 0.266 → 0.120 | 0.273 → 0.256 |
| 2 | 가로 720p | 2명 | 1200 → 1200 / 1200 | 0.429 → 0.193 | 0.444 → 0.383 |
| 1 | 가로 확대 720p | 1명 | 600 → 600 / 600 | 0.208 → 0.117 | 0.344 → 0.255 |
| 2 | 가로 확대 720p | 2명 | 1198 → 1200 / 1200 | 0.309 → 0.163 | 0.323 → 0.224 |
| 4 | 세로 360p | 2명 | 1039 → 1200 / 1200 | 0.355 → 0.192 | 0.404 → 0.381 |
| 4 | 세로 720p | 2명 | 1044 → 1200 / 1200 | 0.378 → 0.198 | 0.445 → 0.360 |
| 4 | 세로 1080p | 2명 | 1040 → 1200 / 1200 | 0.399 → 0.208 | 0.451 → 0.431 |
| 3 | 가로 720p | 1명 | 150 → 150 / 150 | 0.210 → 0.105 | 0.239 → 0.196 |
| 4 | 가로 720p | 2명 | 1200 → 1200 / 1200 | 0.423 → 0.191 | 0.439 → 0.393 |
| 4 | 가로 확대 720p | 2명 | 974 → 1200 / 1200 | 0.386 → 0.200 | 0.673 → 0.346 |

### ARM64에서 기준 상자와 좌표 비교

[검증 도구](../tools/arm_interviews.py)는 원본에서 각 사람의 고정 영역을 48픽셀씩 넓혀 자르고, 320px 검출과 256px 랜드마크를 매번 추적 없이 실행한다. 모바일 출력은 원본 좌표계로 돌려서 비교한다. 기준 얼굴과 IoU가 0.5 이상이고 106점이 있는 경우만 완료로 세며, 좌표 차이는 두 버전이 모두 완료한 얼굴에서 구한다. 값은 기준 얼굴 대각선에 대한 106점 평균 거리의 %다. 이 검사는 위의 개발 PC 위치 검사와 같은 원본을 사용하므로 두 검사 건수를 더하지 않는다.

| 영상과 구도 | FP16 완료 8 → 9 | FP16 좌표 차이 | FP32 완료 8 → 9 | FP32 좌표 차이 |
| --- | ---: | ---: | ---: | ---: |
| 1 세로 | 600 → 600 | 1.621 → 1.104 | 600 → 600 | 1.618 → 1.118 |
| 2 세로 | 1199 → 1200 | 1.274 → 1.154 | 1199 → 1200 | 1.265 → 1.102 |
| 3 가로 | 150 → 150 | 2.367 → 2.446 | 150 → 150 | 2.366 → 2.435 |
| 4 세로 | 961 → 1200 | 1.127 → 1.061 | 955 → 1200 | 1.109 → 1.084 |
| 4 가로 | 1200 → 1200 | 1.178 → 1.342 | 1200 → 1200 | 1.201 → 1.259 |
| 4 가로 확대 | 893 → 1200 | 1.422 → 1.076 | 890 → 1200 | 1.419 → 1.112 |

[FP16](../benchmarks/compact64/interview-max.json)은 5,003 → 5,550건, [FP32](../benchmarks/compact64/interview-cortex-a53.json)는 4,994 → 5,550건이었다. 두 경로 모두 시험판 9의 상자 수가 기대한 5,550건과 일치했다. 두 경로에서 모두 영상 3과 영상 4의 가로 원경은 평균 좌표 차이가 커졌다. 영상 4의 가로 확대에서 FP16으로 재생할 때 약한 중복 상자가 다음 프레임의 ID를 바꾸던 사례는, 재검출 상자가 이미 선택된 얼굴과 더 잘 겹치면 중복 후보의 근거로 쓰지 않도록 고쳤다.

## Android ARM64와 메모리

[배포 AAR](https://github.com/jayl2kor/face-descriptor/releases/download/v0.1.0-android.9/fdsdk-android-arm64.aar)에서 뽑은 ARM64 라이브러리로 NV12·RGBA 호출, 픽셀 연산과 106점을 검사했다. QEMU의 `max`에서는 NEON+FP16, `cortex-a53`에서는 NEON FP32 경로가 실행됐다. CPU 이름은 에뮬레이터의 명령어 지원 설정을 뜻한다.

[명령어 집계기](../tools/arm_workload.py)는 프레임별로 실제 실행한 `libfdsdk.so`의 `.text` 구간 AArch64 명령어를 센다. 시스템 라이브러리와 입출력 도구는 제외한다. 아래 표는 같은 입력, 같은 순서의 검출과 106점 합계에서 시험판 8을 100%로 둔 비율이다. 메모리 접근 비용과 명령별 처리 시간이 다르므로 **이 비율을 기기 실행 시간으로 환산할 수 없다.**

| [720p NV12](../benchmarks/compact64/instructions.json) | 첫 프레임 | 두 번째 | 세 번째 | 네 번째 |
| --- | ---: | ---: | ---: | ---: |
| FP16 1명 | 79.7% | 79.9% | 47.7% | 47.7% |
| FP16 2명 | 73.2% | 73.2% | 51.8% | 51.9% |
| FP32 1명 | 77.4% | 77.5% | 46.0% | 46.0% |
| FP32 2명 | 70.4% | 70.4% | 49.7% | 49.8% |

[360p](../benchmarks/compact64/instructions-360.json)·720p·[1080p](../benchmarks/compact64/instructions-1080.json)의 세 번째와 네 번째 프레임은 46.0–52.0%였다. [대화 영상 앞 4프레임](../benchmarks/compact64/instructions-interview.json)은 재검사가 있어 첫 프레임이 최대 96.4%, 세 번째와 네 번째가 50.1–57.9%였다. 4프레임은 전환 전후의 연산량을 확인하는 표본이다.

[네이티브 ZIP의 재생 도구](../tools/live_bench.cpp)에도 같은 AAR의 라이브러리를 연결했다. 720p NV12, 검출 96/80px 자동, CPU 1스레드로 600프레임씩 1·2명을 재생했다. FP16과 FP32에서 각각 1명 600건, 2명 1,200건의 106점이 나왔다. [전체 2,400프레임](../benchmarks/compact64/arm64.json)에서 생략과 예측 대체가 0건이었다. 30fps는 재생 요청 속도이며 에뮬레이터가 30fps를 충족했다는 의미는 없다.

### 4MB 예산

1MB를 1,000,000바이트로 두고 `fd_memory_bytes`와 `fd_mesh_memory_bytes`를 더했다. 검출기와 106점 모델을 `fd_mesh_create_for_engine`으로 연결해 작업 공간을 한 번만 센다. 경량 검출기 상수 18,592바이트와 FP32로 풀어 저장한 가중치도 포함한다. 카메라·출력 버퍼, Java·JNI 객체, 실행 코드, 스택, 시스템 라이브러리와 할당기의 관리 비용은 제외한다.

| [Android ARM64, CPU 1스레드](../benchmarks/compact64/arm64.json) | 기본 샘플 | 대화 영상에서 재검사 포함 최댓값 |
| --- | ---: | ---: |
| FP16 | 839,484 B | 1,538,876 B |
| FP32 | 959,804 B | 1,617,724 B |

각 산술 경로에서 360p·720p·1080p × 1·2명 × 검출 긴 변 96·128·160·224·320·480px의 36개 입력을 검사했다. 1스레드와 2스레드가 반환한 54개 얼굴의 좌표가 일치했다.

[Linux 메모리 측정](../benchmarks/compact64/memory.jsonl)에서는 별도 프로세스마다 입력 첫 프레임을 먼저 메모리에 올린 뒤 모델을 만들고 같은 프레임을 30회 처리했다. 6개 조건을 각각 3회 측정했다. `/proc/self/smaps_rollup`의 RSS를 초기화 직후와 매 호출 뒤에 표본 추출한 결과, 시작점 대비 최대 증가량은 실행별 1,363,968–1,527,808바이트였다. 표본 사이의 순간 최대치, Android 프로세스 전체의 RSS나 PSS는 이 방법으로 알 수 없다.

## 변경 내용

[시험판 8](24-programmed-106.md)의 기본 검출기와 `mesh-80.fd`를 출발점으로 삼았다. 영상에서 상자만 추적하고 점 계산을 건너뛰면 입을 벌리거나 눈을 감는 동작을 놓칠 수 있다. 두 버전 모두 매 프레임 전체 화면을 검사하고 검출한 모든 얼굴의 106점을 원본에서 구한다. 이 비교에서 `hold_frames=0`이고 SDK 작업 스레드는 1개다.

### 얼굴 검출

- 긴 변 96px의 9:16 입력은 처음에 패딩을 포함한 64×96 YuNet으로 처리한다. 1–2명의 같은 ID가 두 프레임 연속 안정적이고 시간 간격이 100ms 미만이면 다음 프레임부터 48×80의 새 검출기를 쓴다. 720×1280에서 실제 영상 영역은 45×80이다. 가로 영상은 두 축이 바뀐다. 자동 전환은 짧은 변과 긴 변의 비가 0.5–0.6인 직사각형 영상용이다.
- [경량 검출기](../tools/fit_scan.py)는 YuNet의 첫 색상 필터를 휘도 입력에 맞추고 앞쪽 가중치를 옮겨 학습했다. 8픽셀 간격의 6×10 격자 하나에서 점수, 상자와 5점을 구한다. 이동 평균 가중치에 배치 정규화를 합친 9,296개 반정밀도 값이 [scan-80.f16](../models/scan-80.f16)에 있다. 빌드할 때 라이브러리에 포함하므로 앱이 별도로 읽을 파일은 늘지 않는다.
- [현재 프레임 검사](../src/fdsdk.cpp)에서 새 위치를 발견하거나 기존 얼굴을 확인하지 못하면 같은 프레임 안에 다시 찾는다. 기존 상자의 겹침과 영상 일치도가 낮거나 점수가 약하면 원본에서 주변을 잘라 32×32 YuNet으로 확인한다. 이 후보만으로 새 ID를 만들지 않는다. 이미 잡은 얼굴에 더 잘 맞는 재검출 결과는 새 후보의 근거로 쓰지 않는다. 32px 상자의 위쪽 편향을 얼굴 높이의 5%만큼 보정하고, 반복해서 자를 때 높이가 줄면 이전 높이까지 최대 10% 복원한다.
- 새 후보는 신뢰도가 높거나 움직임이 있으면 즉시, 정적인 저신뢰 후보는 20프레임 간격으로 큰 검출망에 넘길 수 있다. 별도의 [움직임 검사](../src/motion.cpp)도 두 번째 얼굴을 찾는다. 저조도나 정지 상태에서 새 사람이 늦게 잡힐 수 있다. 사람 수가 많거나 얼굴이 작을 때는 명시적으로 큰 검출 크기를 고를 수 있다.
- [추적기](../src/tracking.cpp)는 7×7 표본의 밝기로 이동을 찾고, 밝기 차를 뺀 최소제곱 방식으로 작은 회전과 확대를 보정한다. 센서가 옆으로 놓여도 얼굴 기준으로 표본 간격과 탐색 순서를 맞춘다. 새 영상 정보가 부족하면 위치를 강제로 고정하지 않는다.
- [전처리](../src/input.cpp)는 NV12·NV21에서 조건에 맞는 정수 배율의 2×2 표본을 벡터화하고 80px 검출에는 휘도부터 읽는다. 회전 버퍼나 카메라 해상도의 RGB 복사본을 만들지 않는다.

### 106점 가중치와 연산량

[가중치 변환 코드](../tools/fit_compact.py)는 시험판 8 회귀망의 마지막 특징 채널 128개에 공통 마스크를 걸고 학습 표본에서 손실에 대한 민감도를 구한다. 상위 96개가 측정한 민감도 합의 약 91.6%를 차지했다. 처음 3에포크 동안 나머지 채널의 기여를 줄인 뒤 합성곱, 잔차 연결, 활성화 계수와 좌표 투영 행렬에서 해당 채널을 실제로 제거한다. 좌표 투영의 내부 차원은 48이다.

- 입력 80×80을 64×64로 바꾸고 [연산기](../src/attention.h)에서 경계 확장과 축소를 결합했다. 4×4 특징을 12×12로 확장한 뒤 생기는 6×6 출력에서 동일한 연산을 묶어 25개 위치를 투영한 뒤 36개 위치를 복원한다.
- 256px 얼굴과 192px 눈 모델을 기준으로 학습한다. 시험판 8에서 신뢰도가 높은 양성 표본은 해당 모델의 좌표를 목표값에 20% 섞는다. 별도의 학습용 검출 상자 13,275건 중 13,258건으로 눈꺼풀 16점을 제외한 88점의 평균 편차를 계산해 출력 가중치에 반영한다.
- 홍채 중심 2개는 원본의 작은 눈 영역을 이용해 다시 보정한다. 106점에 포함되는 점이다. 64px 모델 파일은 238,900바이트이며 새 형식은 `FDSL0306`이다. [모델 출처·라이선스·해시](../models/NOTICE.md)를 함께 확인한다.
- 같은 상자를 넣어 시험판 8과 9에서 기존 80·112·192 WSP·192·256px 모델을 비교했다. 세 해상도, 1·2명, NV12·RGBA의 [360건](../benchmarks/compact64/compatibility.json)에서 점 개수, 얼굴 존재 점수와 모든 좌표가 일치했다. 검출 결과까지 고정하려면 시험판 8 라이브러리를 함께 사용해야 한다.

## 재현하기

### CPU 빌드와 기본 입력

Linux, CMake, Clang, Python 3.11, NumPy 1.26.4와 OpenCV 4.11 환경에서 실행했다. 실행할 코어 번호는 `taskset -pc $$`로 확인해 바꿀 수 있다. [시험판 9 네이티브 ZIP](https://github.com/jayl2kor/face-descriptor/releases/download/v0.1.0-android.9/fdsdk-android-arm64-106.zip)을 `dist`에 두거나 [Android 빌드 안내](android-106.md)에 따라 생성한다. 비교할 때 시험판 8과 9 ZIP의 NV12 입력 7개는 바이트 단위로 같았다.

```sh
export CC=clang CXX=clang++ OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/python:$PWD/tools"
python tools/assets.py group0 group1 nasa2004 nasa2021 nasa2025
mkdir -p .cache/base8 .cache/initial .cache/check9 .cache/inputs9
git archive f9f6e95 -- CMakeLists.txt include src tools | tar -x -C .cache/initial
git archive v0.1.0-android.8 -- CMakeLists.txt include src tools | tar -x -C .cache/base8
git show v0.1.0-android.8:models/mesh-80.fd > .cache/base8/mesh-80.fd
for src in .cache/initial .cache/base8 .; do
  cmake -S "$src" -B "$src/build-clang" -DCMAKE_BUILD_TYPE=Release -DFD_AVX2=ON -DBUILD_TESTING=OFF
  cmake --build "$src/build-clang" --target fdsdk --parallel 4
done
cmake --build build-clang --target fd_live_bench fd_near_features fd_memory_106 --parallel 4
export FDSDK_LIB="$PWD/build-clang/libfdsdk.so"
old=.cache/base8/build-clang
mesh=.cache/base8/mesh-80.fd
out=.cache/check9
unzip -oq dist/fdsdk-android-arm64-106.zip -d .cache/inputs9
inputs=.cache/inputs9/fdsdk-android-arm64-106
for w in 360 720 1080; do
  python tools/recall_106.py .cache/initial/build-clang/libfdsdk.so "$old/libfdsdk.so" "$mesh" --width "$w" > "$out/quality-$w.json"
  taskset -c 8 python tools/motion_106.py "$old" "$mesh" --width "$w" --timings "$out/motion-$w.jsonl" > "$out/motion-$w.json"
done
python tools/closeup_106.py --edges 96 > "$out/close.jsonl"
python tools/drift_106.py "$old" "$mesh" "$inputs" > "$out/drift.json"
taskset -c 8 python tools/bench_recall.py "$old" "$mesh" "$inputs" --output "$out"
c++ -Iinclude -O3 -std=c++17 tools/bench_pair.cpp -ldl -pthread -o .cache/bench_pair
taskset -c 8 .cache/bench_pair "$old/libfdsdk.so" "$mesh" "$FDSDK_LIB" models/mesh-64.fd "$inputs" > "$out/paired-30fps.jsonl"
for rotation in 0 90 180 270; do
  taskset -c 14 .cache/bench_pair "$old/libfdsdk.so" "$mesh" "$FDSDK_LIB" models/mesh-64.fd "$inputs" "$rotation"
done > "$out/rotations-30fps.jsonl"
python tools/verify_compact.py "$out"
```

[결과 검사기](../tools/verify_compact.py)는 버전별 조건·반복 횟수와 전원 106점 완료를 검사한 뒤 기본 모드의 각 P50 비율이 2/3 이하인지 확인한다. 고정 크기 224·320·480px는 비율을 별도로 출력한다. 저장소의 기록은 인수 없이 `python tools/verify_compact.py`로 확인한다.

선택적으로 위 입력의 상주 메모리 증가량을 확인할 수 있다.

```sh
for w in 360 720 1080; do
  for n in 1 2; do
    stem=input
    if [ "$n" = 2 ]; then stem=duo; fi
    for trial in 1 2 3; do
      build-clang/fd_memory_106 models/yunet.fd models/mesh-64.fd "$inputs/$stem-$w.nv12" 96 "$w" "$((w*16/9))" "$n" 1
    done
  done
done > "$out/memory.jsonl"
```

### 대화 영상 준비

위 네 영상의 원본 WebM을 순서대로 `1.webm`부터 `4.webm`으로 저장한다. 원본 링크는 [대화 영상](#대화-영상)에 있다. 긴 영상 1·2·4는 앞 64MiB만 받아도 해당 구간을 포함한다. 이 경우 컨테이너를 옮길 때 파일이 잘렸다는 메시지가 나올 수 있다. 영상 3은 전체를 사용한다. 원본 영상은 저장소에 넣지 않았다.

```sh
video=.cache/video9
mkdir -p "$video"
for i in 1 2 3 4; do
  ffmpeg -nostdin -loglevel error -i "$i.webm" -map 0:v:0 -c copy -y "$video/$i.mkv"
done
decode_clip() {
  ffmpeg -nostdin -loglevel error -threads 5 -ss "$2" -i "$video/$1.mkv" -an -filter_threads 1 \
    -vf "$3" -frames:v "$4" -pix_fmt nv12 -f rawvideo -y "$video/$5.nv12"
}
decode_clip 1 270 fps=30 600 1
decode_clip 2 90 fps=30 600 2
decode_clip 3 58 fps=30,scale=1280:720 150 3check
decode_clip 4 105 fps=30 600 4check
taskset -c 8 python tools/interview_106.py "$old" "$mesh" "$video" --timings "$out/interview.jsonl" > "$out/interview.json"
taskset -c 8 python tools/interview_106.py "$old" "$mesh" "$video" --additional --timings "$out/additional.jsonl" > "$out/additional.json"
```

각 JSON의 `source_nv12_sha256`으로 디코딩 결과를 비교한다. 디코더와 크기 변환 방식에 따라 원시 픽셀 값이 달라질 수 있다.

### Android ARM64 재생

[두 시험판의 AAR](https://github.com/jayl2kor/face-descriptor/releases)에서 각각 `jni/arm64-v8a/libfdsdk.so`를 가져온다. QEMU 사용자 모드와 Android ARM64의 `system/bin/linker64`, `system/lib64`가 들어 있는 루트 경로가 필요하다. 아래에서 `QEMU`와 `SYSROOT`는 각각 실행 파일과 루트 디렉터리의 절대 경로다. 검증에는 QEMU 4.2.1, NDK r28c, API 24용 ARM64 빌드를 사용했다.

```sh
mkdir -p .cache/a8 .cache/a9
unzip -p v8.aar jni/arm64-v8a/libfdsdk.so > .cache/a8/libfdsdk.so
unzip -p dist/fdsdk-android-arm64.aar jni/arm64-v8a/libfdsdk.so > .cache/a9/libfdsdk.so
arm="$ANDROID_NDK_HOME/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android24-clang++"
for name in trace_106 observe_106; do
  "$arm" -O3 -std=c++17 -static-libstdc++ -Iinclude "tools/$name.cpp" -L.cache/a9 -lfdsdk -ldl -o ".cache/$name"
done
for w in 360 720 1080; do
  python tools/arm_workload.py "$QEMU" "$SYSROOT" .cache/trace_106 "$inputs" --width "$w" \
    --previous .cache/a8/libfdsdk.so models/yunet.fd "$mesh" \
    --current .cache/a9/libfdsdk.so models/yunet.fd models/mesh-64.fd > "$out/instructions-$w.json"
done
for cpu in max cortex-a53; do
  python tools/arm_interviews.py "$QEMU" "$SYSROOT" .cache/observe_106 "$video" --cpu "$cpu" \
    --previous .cache/a8/libfdsdk.so "$mesh" --current .cache/a9/libfdsdk.so models/mesh-64.fd > "$out/interview-$cpu.json"
done
```

여러 영상의 검증을 동시에 진행하려면 `arm_interviews.py`에 `--jobs 6`을 줄 수 있다. 영상마다 별도 프로세스에서 SDK 1스레드로 처리한다. 이 검사는 출력과 연산량을 확인하는 용도다. [Galaxy S10 측정 절차](android-106.md)는 APK나 네이티브 ZIP을 사용한다.

### 모델 다시 만들기

이미 포함된 가중치를 쓰면 이 과정은 필요 없다. 가중치 변환과 학습에는 PyTorch 2.6 CPU 환경을 사용했다. 위 빌드에서 생성한 `fd_near_features`와 시험판 8의 검출기를 사용해 학습용 표본과 보정 상자를 만든다. 아래 명령은 저장소의 모델 파일을 덮어쓰지 않는다.

```sh
python tools/assets.py group2 nasa1994 nasa1996 nasa1998 nasa2000 nasa2009
(
  export FDSDK_LIB="$PWD/$old/libfdsdk.so"
  for part in 0 1 2 3 4 5 6 7; do
    python tools/fit_stable.py --part "$part"
    python tools/fit_compact.py --part "$part"
  done
  OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=6 python tools/fit_compact.py --seed "$mesh"
  for part in 0 1 2 3 4 5 6 7 8 9 10 11; do
    python tools/scan_views.py "$part"
  done
  python tools/fit_scan.py --warmup
  python tools/fit_scan.py
)
sha256sum .cache/mesh-64.fd .cache/scan-80.f16
```

- [기존 학습 분할](../tests/data/recall.json), [추가 학습 분할](../tests/data/compact.json), 2017년 단체 사진에 있는 얼굴 140명을 사용했다. [학습용 얼굴 생성기](../tools/fit_stable.py)가 만든 80px 표본 64,268건과 64px 표본 65,356건을 합쳐 129,624건으로 28에포크를 학습했다. 홍채 보정에는 2000년 학습용 인물 17명의 수기 표식을 사용했다.
- [검출기 표본](../tools/scan_views.py)은 합성 장면 131,072장과 단체 사진을 자른 65,536장이다. 가로·세로 각각 마지막 1,024장을 해당 단계의 학습에서 뺐다. 4개 묶음으로 8에포크를 예열한 다음 12개 묶음의 학습 구간에서 매 에포크 65,536장을 골라 25에포크를 학습했다.
- 같은 개발 환경에서 두 파일을 다시 만들어 저장소 파일과 바이트 단위로 일치하는지 확인했다. 수치 연산 라이브러리와 CPU가 바뀌면 반올림 차이가 생길 수 있다. 새 `scan-80.f16`을 적용하려면 라이브러리를 다시 빌드한다.
