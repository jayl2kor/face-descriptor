# FDSDK

사진과 영상에서 여러 얼굴을 찾고, 같은 영상 안에서 위치를 추적하고, 얼굴별 랜드마크를 추출하거나 얼굴을 검게 가린다. C++17 CPU 추론기와 C API, Android AAR, Python 바인딩을 제공한다. 실행 중 네트워크 연결이나 모델 다운로드가 필요 없다.

## 갤럭시에서 바로 써 보기

**[갤럭시 테스트 APK 다운로드](https://github.com/jayl2kor/face-descriptor/releases/download/v0.1.0-android.9/fdsdk-galaxy-arm64.apk)** · [배포 파일 전체](https://github.com/jayl2kor/face-descriptor/releases/tag/v0.1.0-android.9) · [SHA-256 확인](https://github.com/jayl2kor/face-descriptor/releases/download/v0.1.0-android.9/SHA256SUMS.txt)

**시험판 9에서 1·2명 영상의 얼굴 검출과 전원 106점 계산 시간이 시험판 8의 약 절반으로 줄었다.** 360p·720p·1080p 기본 샘플을 개발 PC의 CPU 한 코어에서 연속 처리한 결과다. 매 프레임 전체 화면을 검사하고 검출한 얼굴마다 홍채 중심을 포함한 106점을 원본에서 새로 계산한다. GPU와 NPU는 사용하지 않는다.

기본값은 검출 긴 변 96/80px 자동 전환, 랜드마크 64×64, CPU 1스레드다. [시험판 8과 비교](docs/25-compact-106.md)한 사진 기반 시험에서 106점까지 얻지 못한 얼굴은 15,120건 중 **13건에서 0건**으로 줄었다. Android ARM64 에뮬레이션에서 기본 샘플의 네이티브 SDK 할당량은 **0.84~0.96MB**였다. **Galaxy S10의 3ms 달성 여부와 앱 CPU 사용률은 실기기에서 확인해야 한다.**

Android 7.0 이상, 64비트 ARM 앱을 지원하는 기기용이다. APK는 테스트 인증서로 서명했다. [설치 방법과 Kotlin 예제](docs/android-106.md)를 참고한다.

| 용도 | 다운로드 | 포함 내용 |
| --- | --- | --- |
| 갤럭시에서 설치 후 확인 | [APK](https://github.com/jayl2kor/face-descriptor/releases/download/v0.1.0-android.9/fdsdk-galaxy-arm64.apk) | 사진 106점 표시와 360p·720p·1080p·4K 측정 |
| Kotlin·Java 앱 연동 | [AAR](https://github.com/jayl2kor/face-descriptor/releases/download/v0.1.0-android.9/fdsdk-android-arm64.aar) | `org.fdsdk.Face106`, JNI, ARM64 라이브러리, 모델 |
| C·C++ 연동 및 ADB 측정 | [네이티브 ZIP](https://github.com/jayl2kor/face-descriptor/releases/download/v0.1.0-android.9/fdsdk-android-arm64-106.zip) | 헤더, 공유 라이브러리, 모델, 예제, NV12 입력 7종, 일괄 측정 도구 |

1. 갤럭시에서 APK를 설치한 뒤 **FDSDK 106**을 연다. 확대된 얼굴에 검출 상자와 106점이 표시된다. 사진을 누르면 전체 사진과 얼굴별 확대 화면을 번갈아 볼 수 있다.
2. **사진 선택**으로 기기의 사진을 확인한다. 최대 10명을 처리한다. 앱은 카메라, 전체 사진 접근, 인터넷 권한을 요청하지 않는다.
3. **검출과 106점 성능 측정**에서 **측정 시작**을 누른다. 기본 입력은 720×1280의 1명 샘플이다.

### Galaxy S10에서 3ms 확인하기

**목표는 얼굴 검출이 끝난 뒤 3ms 안에 모든 얼굴의 106점을 계산하고 좌표 검사를 마치는 것이다.** 2명이면 두 얼굴의 212점이 모두 나올 때까지 잰다.

1. **검출 96/80px · 자동**, **106점 64px · 고속**, **CPU 1스레드**, NV12, 600프레임·30fps로 설정한다. 720×1280과 1080×1920에서 각각 1명과 2명으로 측정한다. 앱에서 이미 읽어 온 RGBA를 쓴다면 같은 조건에서 **RGBA · 읽기 완료 후**도 비교한다.
2. **전원 106점 3ms 이내**가 **600/600**인지 확인한다. 얼굴 누락, 예상 인원 불일치, 예측으로 대체한 프레임, 점 누락과 시간 초과는 실패로 센다.
3. **106점 3ms · SDK 4MB**에 **통과**가 표시되는지 확인한다. 예열 뒤 600회와 별도로 **첫 실행**도 전원 106점이 3ms 이내에 나와야 하며, 검출기와 랜드마크 모델의 네이티브 할당량 합계가 4,000,000바이트 이하여야 한다.
4. **측정 JSON 공유**로 결과를 저장한다. [기기 측정 안내](docs/android-106.md#전원-106점-3ms와-메모리-4mb-확인)에서 메모리 범위와 첫 실행 기록을 확인할 수 있다.

| 확인할 항목 | 측정 JSON | 해석 |
| --- | --- | --- |
| 3ms 이내에 전원을 처리한 프레임 수 | `all_landmarks_within_3ms` | 예정 프레임 수인 `slots`와 비교한다 |
| 전원 106점과 메모리 | `landmarks_3ms_and_memory_pass` | 첫 실행을 포함해 모든 조건을 만족하면 `true` |
| 106점 처리 시간 | `first_landmarks_ms`, `landmarks_ms` | 첫 실행과 예열 후 통계를 구분한다 |
| 검출과 106점을 합친 시간 | `wall_ms[0]`, `wall_ms[1]`, `wall_ms[2]` | 평균, P50, P95다. 시험판 8과 9의 같은 입력에서 P50 비율을 비교한다 |
| 재생 중 앱 CPU | `cpu_one_core_pct` | 한 코어를 계속 사용하면 100%다 |

카메라 읽기와 후속 필터는 호출 시간에서 제외한다. 3ms는 측정 기준이며 동기 호출이 3ms에 강제로 중단되지는 않는다.

### Android 앱에서 모델 선택하기

| 용도 | Kotlin·Java 호출 |
| --- | --- |
| 가까운 1~2명, 기본 고속 모델 | `Face106.open(context, 96)` |
| 검출 크기만 224px로 올리고 64px 모델 유지 | `Face106.open(context, 224, Face106.Model.LITE_64, 1)` |
| 시험판 8의 80px 랜드마크 모델 사용 | `Face106.open(context, 96, Face106.Model.LITE_80, 1)` |
| 시험판 5의 112px 모델과 비교 | `Face106.open(context, 96, Face106.Model.NEAR_112, 1)` |
| 작은 얼굴을 놓치거나 눈과 윤곽이 흔들릴 때 | `Face106.open(context, 224, Face106.Model.WSP_192, 1)` |

`Face106.open(context, edge)`는 검출 긴 변이 96px일 때 `LITE_64`, 나머지 크기에서는 `WSP_192`를 선택한다. 모두 CPU 1스레드로 실행한다. 기존 256px 모델과 2스레드 조합은 `Face106.open(context, 224, Face106.Model.STANDARD_256, 2)`로 선택한다.

9:16 영상은 처음에 패딩 포함 64×96으로 검사한다. 동일한 1·2명이 두 프레임 연속 확실하게 잡히면 다음 프레임부터 전체 화면을 48×80으로 검사한다. 추적이 불안정하거나 새 사람이 나타나면 같은 프레임에서 원본의 해당 영역이나 전체 화면을 다시 검사한다. 이 시간도 `wall_ms`에 들어간다. 80px 검사를 시도한 프레임 수는 `reduced_scan_frames`, 추가 검사가 발생한 프레임 수는 `extra_pass_frames`다.

`mesh-64.fd`의 형식은 `FDSL0306`이다. 라이브러리와 모델을 함께 교체한다. 시험판 9에서도 기존 모델 5종을 읽을 수 있다. 이전 버전과 검출까지 비교하려면 각 버전의 APK 또는 ZIP을 사용한다.

![720p ARM64 출력. 왼쪽은 1명, 가운데와 오른쪽은 2명 영상에서 잘라낸 각 얼굴의 106점](benchmarks/compact64/preview.jpg)

[시험판 9의 106점 샘플과 측정 보고서](docs/25-compact-106.md) · [시험판 8의 가중치 최적화와 검증](docs/24-programmed-106.md) · [시험판 7의 얼굴 누락·106점 흔들림·지연 시간 비교](docs/23-recall-106.md) · [시험판 6의 106점 3ms 측정과 큰 얼굴 검증](docs/22-lite-106.md) · [이전 싱글코어 측정](docs/21-single-kernels.md) · [106점 모델별 품질 비교](docs/19-single-106.md) · [BytePlus 사양과 관련 논문 조사](docs/20-mobile-references.md) · [검출 크기별 시험](docs/17-portrait-106.md)

<details>
<summary>시험판 9의 Android 화면과 샘플 구성</summary>

<p>
  <img src="docs/images/android-compact.png" width="254" alt="기본 샘플 얼굴에 106점을 표시한 확대 화면">
</p>

위 사진은 시험판 9를 Android 7.0 ARM64 에뮬레이터에서 실행한 화면이다. 세로 시험은 1명 샘플과 서로 다른 2명이 나온 샘플을 세 가지 해상도로 재생한다. 4K 측정에는 같은 얼굴을 열 위치에 놓고 움직인 샘플을 사용한다. 실제 카메라와 필터를 연결할 때는 입력 변환과 화면 출력 시간도 측정해야 한다.

</details>

## 성능과 검증 범위

### 시험판 9와 시험판 8의 검출 포함 시간

개발 PC의 한 코어에서 기본 설정과 NV12 입력으로 측정했다. 단위는 ms이고 순서는 시험판 8 → 9다. 전원 106점은 검출한 모든 얼굴의 점을 계산한 시간이다. 30fps 비교는 같은 프레임을 두 버전에 번갈아 전달했다.

| 입력 | 연속 합계 P50 | 전원 106점 P50 | 30fps 합계 P50 | 30fps 합계 P95 |
| --- | ---: | ---: | ---: | ---: |
| 360p 1명 | 0.192 → 0.087 | 0.101 → 0.057 | 0.225 → 0.111 | 0.252 → 0.131 |
| 360p 2명 | 0.290 → 0.143 | 0.201 → 0.113 | 0.329 → 0.169 | 0.365 → 0.197 |
| 720p 1명 | 0.196 → 0.088 | 0.103 → 0.057 | 0.242 → 0.118 | 0.299 → 0.154 |
| 720p 2명 | 0.301 → 0.147 | 0.206 → 0.116 | 0.336 → 0.169 | 0.391 → 0.213 |
| 1080p 1명 | 0.199 → 0.090 | 0.103 → 0.057 | 0.255 → 0.122 | 0.299 → 0.149 |
| 1080p 2명 | 0.299 → 0.147 | 0.204 → 0.115 | 0.366 → 0.185 | 0.398 → 0.206 |

- [연속 처리](benchmarks/compact64/compare.jsonl)에서 NV12·RGBA 12개 조건의 P50은 이전의 45.0~52.9%였다. 시험판 9는 총 28,800프레임에서 얼굴 43,200건의 106점을 모두 반환했다. [같은 30fps 입력을 두 버전에 번갈아 전달한 시험](benchmarks/compact64/paired-30fps.jsonl)에서도 검출 포함 P50은 이전의 48.0~51.4%였다.
- [실제 대화 영상](docs/25-compact-106.md#대화-영상)에서는 4개 영상을 16개 조건으로 재생해 예상 얼굴 15,150건 모두에서 106점을 얻었다. 검출 포함 P50은 이전의 45.0~58.7%였다. 작은 얼굴이거나 고개를 돌리는 장면에서는 재검사가 늘어 P95 개선 폭이 작았다.
- **첫 호출과 고정 224·320·480px 검출에는 같은 단축률을 적용할 수 없다.** 고정 크기의 18개 조건은 이전의 84.5~102.1%였다. 720p·1080p에서 수기 홍채 중심과의 평균 오차는 얼굴 상자 대각선 대비 약 0.0065~0.0083%p 커졌고 P95와 106점 흔들림은 줄었다. [좌표와 큰 얼굴 검증, ARM64 연산량, 재현 방법](docs/25-compact-106.md)을 참고한다.

### 시험판 8의 인식률과 지연 시간

학습에 쓰지 않은 20명의 사진으로 1명·2명·중간 입장·저조도·기울어진 얼굴을 구성했다. 해상도별 3,680프레임과 얼굴 5,040건을 검사했다. 기준 상자와 검출 상자의 IoU가 0.5 이상이고 106점 모두 유효한 경우를 셌다.

| 입력 | 초기 320 + 256 | 시험판 7 | 시험판 8 |
| --- | ---: | ---: | ---: |
| [360×640](benchmarks/programmed/quality-360.json) | 97.22% | 99.68% | **99.92%** |
| [720×1280](benchmarks/programmed/quality-720.json) | 96.88% | 99.80% | **99.94%** |
| [1080×1920](benchmarks/programmed/quality-1080.json) | 96.67% | 99.64% | **99.88%** |

기준 상자와 대응하지 않은 검출은 16건에서 9건으로 줄었다. 세 버전이 모두 처리한 얼굴에서 실제 이동을 제외한 106점 흔들림은 30.1%, 수동으로 표시한 홍채 중심과의 평균 거리는 17.5% 줄었다. 360p 홍채 오차 P95는 얼굴 대각선 대비 1.318%에서 1.341%로 늘었다. 홍채 외 104점의 위치는 기존 모델 출력과 비교했다. 이 시험은 사진을 변형해 구성했으므로 실제 카메라 영상에서 인식률이 달라질 수 있다.

| PC 단일 코어 · NV12 | 시험판 7 검출 포함 | 시험판 8 검출 포함 | 시험판 7 전원 106점 | 시험판 8 전원 106점 |
| --- | ---: | ---: | ---: | ---: |
| 360p 1명 | 0.206ms | 0.188ms | 0.117ms | 0.100ms |
| 360p 2명 | 0.322ms | 0.286ms | 0.232ms | 0.199ms |
| 720p 1명 | 0.211ms | 0.192ms | 0.118ms | 0.100ms |
| 720p 2명 | 0.328ms | 0.292ms | 0.235ms | 0.200ms |
| 1080p 1명 | 0.216ms | 0.196ms | 0.120ms | 0.102ms |
| 1080p 2명 | 0.337ms | 0.298ms | 0.239ms | 0.203ms |

Core i9-14900KF의 논리 CPU 한 개에 고정하고 [600회씩 네 번 연속 호출](benchmarks/programmed/compare.jsonl)한 실행별 중앙값의 중앙값이다. 30fps에서는 실행별 편차가 컸다. [버전별 단독 측정과 같은 프레임 교차 측정](docs/24-programmed-106.md#30fps-측정)을 함께 확인할 수 있다.

[Android ARM64 에뮬레이션](benchmarks/programmed/arm64.json)에서 큰 얼굴과 화면에 일부만 걸친 얼굴 416건 모두 106점이 나왔다. 화면 밖으로 나간 점이 있을 수 있어 필터가 픽셀을 읽기 전에 좌표 범위를 확인해야 한다.

![시험판 8의 720p ARM64 큰 얼굴과 화면 경계의 106점](benchmarks/programmed/large.jpg)

<details>
<summary>시험판 5와 6의 성능 및 큰 얼굴 검증 기록</summary>

### PC 싱글코어에서 112px와 80px 비교

112px 모델에서 잔차 블록 세 개를 제거하고, 80×80 입력에 맞춰 합성곱 가중치와 양쪽 홍채 추정기를 다시 학습했다. 720p·1080p에서 **전원 106점 계산 시간은 49–50%, 검출까지 포함한 호출 시간은 35–42% 줄었다.** Linux의 i9-14900KF 한 코어에 고정하고 검출 96px, NV12로 600프레임씩 네 번 연속 실행했다. 표는 각 실행의 P50 중 중앙값이다.

| 원본 | 인원 | .5 전원 106점 (112px) | .6 전원 106점 (80px) | .6 검출 포함 |
| --- | ---: | ---: | ---: | ---: |
| 720×1280 | 1 | 0.234ms | 0.118ms | 0.207ms |
| 720×1280 | 2 | 0.466ms | 0.234ms | 0.323ms |
| 1080×1920 | 1 | 0.236ms | 0.119ms | 0.211ms |
| 1080×1920 | 2 | 0.468ms | 0.235ms | 0.327ms |

### PC에서 전원 106점을 3ms 안에 반환한 프레임 수

아래는 80px 모델로 360p·720p·1080p의 1명과 2명 샘플을 재생한 결과다. 최대 시간은 예열 후 측정한 106점 구간만 포함한다.

| 시험과 원본 기록 | 3ms 이내 / 전체 | 최대 시간 |
| --- | ---: | ---: |
| [96px 연속 호출 · NV12와 RGBA](benchmarks/lite/compare.jsonl) | 28,800 / 28,800 | 0.333ms |
| [96px 30fps · NV12](benchmarks/lite/paced.jsonl) | 3,600 / 3,600 | 2.409ms |
| [224·320·480px 연속 호출 · NV12](benchmarks/lite/sizes.jsonl) | 10,799 / 10,800 | 4.776ms |
| [초과 조건 재측정 · 1080p 224px 2명](benchmarks/lite/repeat.json) | 6,000 / 6,000 | 0.477ms |

1080p 224px 2명에서 한 번 3ms를 초과했다. 원인은 확인되지 않았다. 같은 입력과 SDK 설정으로 다른 논리 코어에서 재측정했다.

### Android ARM64 연산량과 큰 얼굴 검증

[ARM64 에뮬레이션](benchmarks/lite/arm64.json)에서 720p 1·2명 샘플의 106점을 계산할 때 실행한 명령어 수는 직전 버전보다 FP16에서 49.3%, FP32에서 50.1% 줄었다. 이 수치로 S10의 실행 시간을 추정할 수는 없다. 검출 96px와 `LITE_80` 조합의 네이티브 SDK 할당량은 **1.71~1.91MB**였다. 앱, 코드, 영상 버퍼는 별도다.

영상 폭의 60·75·90%를 차지하는 얼굴 288건과 일부가 잘린 128건에서 **416건 모두 106점을 반환했다.** 8명의 사진을 확대·회전한 시험이며, 사람이 표시한 정답 좌표와의 오차는 측정하지 않았다. 왼쪽 위 예시처럼 기울어진 얼굴의 눈 위치가 어긋날 수 있고, 2명 영상 샘플에서는 112px 모델보다 점이 더 흔들렸다. 화면 밖으로 나간 점은 추정값이다. 민트색은 얼굴 104점, 주황색은 홍채 중심 두 점이다.

![720p ARM64에서 큰 얼굴과 화면 경계에 걸친 얼굴의 106점 출력](benchmarks/lite/large.jpg)

[측정 원본과 106점 위치 비교](docs/22-lite-106.md) · [S10 측정과 Kotlin 예제](docs/android-106.md) · [이전 모델 비교](docs/19-single-106.md)

</details>

### 이전 4K 시험과 검증 범위

[이전 4K CPU 2코어 성능 보고서 다운로드](https://github.com/jayl2kor/face-descriptor/releases/download/v0.1.0-android.1/fdsdk-106-report.html) · 샘플 사진과 검출 크기별 측정 결과를 포함한다. 내려받은 HTML 파일을 브라우저에서 열면 된다.

**현재 단계는 실험용 SDK 0.1이다.** 일반 영상에는 `adaptive`, 사진에는 `photo`, 작은 얼굴이 중요한 오프라인 검토에는 `accurate`를 우선 권한다. 원본을 공개하기 전에는 결과를 검수해야 한다. 실기기와 각도별 검증 상태는 [구현 결과와 사양 대조표](docs/12-implementation-results.md)에 정리했다.

**이전 4K 시험의 CPU 2스레드 합산 메모리는 3.46MB였다.** Linux 2코어, 4K 30fps, 검출 320×192의 2분 시험에서 3,600프레임 모두 10명 전원의 106점을 반환했다. 랜드마크는 평균 9.43ms, P95 11.38ms로 매 프레임 10ms 목표에는 미달했다. 실기기는 미측정이다. [이전 4K 시험 결과](docs/16-compact-106.md) · [106점 확대 보기](benchmarks/compact/sample.html) · [이전 측정](docs/15-two-core-106.md)

## 바로 실행하기

Linux x86-64 번들에는 바로 쓸 수 있는 공유 라이브러리가 포함되어 있다. 압축 해제 후 해당 폴더에서 `export FDSDK_LIB="$PWD/dist/linux-x86_64/lib/libfdsdk.so"`를 설정하고 아래 Python 예제로 이동한다. AVX2와 FMA를 지원하면 `linux-avx2` 경로를 선택할 수 있다. 직접 빌드한 결과를 사용하려면 `unset FDSDK_LIB`를 실행한다.

저장소 루트에서 실행한다. 기본 빌드는 CPU별 기본 명령어를 사용한다. AVX2와 FMA가 있는 x86 환경에서 측정 결과를 재현하려면 첫 명령에 `-DFD_AVX2=ON`을 추가한다.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --parallel 4
ctest --test-dir build -C Release --output-on-failure
cmake --install build --config Release --prefix "$PWD/dist/local"
```

[헤더](include/fdsdk.h)와 [가림 예제](examples/redact.c)는 C 프로젝트에서 바로 쓸 수 있다. 검출에는 `models/yunet.fd`만 필요하다. 106점은 `models/mesh-64.fd`(기본 고속), `models/mesh-80.fd`(시험판 8), `models/mesh-112.fd`(근거리), `models/mesh-192-wsp.fd`(가변 휘도·RGB), `models/mesh-192.fd`(RGB) 중 하나를 추가로 연다. 106·240·280점 공용 모델은 `models/mesh.fd`다. 배포할 때 [원본 모델 고지](models/NOTICE.md)와 각 라이선스를 포함한다.

### Python과 명령행 예제

Python 3.11에서 검증했다. 예제에는 NumPy와 OpenCV만 사용한다. 아래 명령은 패키지를 처음 준비할 때 인터넷 연결이 필요할 수 있다. 측정 및 원본 모델 비교용 추가 의존성은 [requirements.txt](requirements.txt)에 분리했다.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install numpy==1.26.4 opencv-python-headless==4.11.0.86
export PYTHONPATH="$PWD/python"
python -m fdsdk tests/data/astronaut.png --mode photo --landmarks 106
python -m fdsdk tests/data/astronaut.png --mode photo --redact masked.png
python -m fdsdk input.mp4 --mode adaptive --max-faces 64 --redact masked.mp4 --jsonl results.jsonl
```

`FDSDK_LIB`로 공유 라이브러리 경로를 지정할 수 있다. Windows 다중 구성 빌드는 `build/Release/fdsdk.dll`을 지정한다. 출력 파일이 이미 있으면 예제가 중단된다. 이미지 출력은 PNG, 영상 출력은 원본 명목 FPS의 무음 MP4다. 회전 메타데이터는 자동 적용하지 않는다. `--rotation 90`처럼 인물의 머리가 위를 향하도록 필요한 시계방향 회전각을 준다. JSONL에는 얼굴 위치와 선택한 점 좌표가 포함되므로 접근 권한과 보관 기간을 제한한다.

```python
import cv2
from fdsdk import Detector, Mesh

frame = cv2.imread("tests/data/astronaut.png")
with Detector("adaptive", max_faces=64) as detector, Mesh() as mesh:
    result = detector.detect(frame, timestamp_us=0)
    for face in result:
        if face.source != 2:
            points = mesh.predict(frame, face, count=280)
            print(face.id, face.xywh, points.count)
    ok = detector.redact(frame, result, margin=0.35)
    if not ok or not any(face.source != 2 for face in result):
        frame.fill(0)
```

검출만 하는 경우 `Mesh`를 만들지 않아도 된다. 영상은 스트림마다 엔진 한 개에 증가하는 마이크로초 타임스탬프를 전달한다. 사진에는 타임스탬프를 생략한다. 엔진과 메시 인스턴스는 한 번에 한 스레드에서만 호출한다.

### 4K 영상에서 검출과 106점 처리에 메모리 공유하기

C에서는 검출기 생성 후 `fd_mesh_create_for_engine(detector, mesh_path, 2, &mesh)`로 한 번 연결한다. 같은 쌍의 함수는 순서대로 호출한다. 두 작업 스레드에는 호출 스레드가 포함된다. 예측한 얼굴이나 점이 빠진 결과를 걸러내는 절차는 [필터 연결 예제](examples/filter106.cpp)를 참고한다.

```python
from fdsdk import Detector, Mesh

with Detector("fast", input_long=320) as detector, Mesh(
    "models/mesh-192.fd", workers=2, detector=detector
) as mesh:
    result = detector.detect((y, uv), timestamp_us=0, fmt="nv12")
    faces = [face for face in result if face.source != 2]
    marks = mesh.predict_batch((y, uv), faces, 106, fmt="nv12")
    print(detector.memory + mesh.memory, [mark.count for mark in marks])
```

`y`와 `uv`는 호출자가 제공한 NV12 평면이다. 예제의 합계는 SDK 모델, 상태 및 작업 공간의 바이트 수다. 고해상도나 다른 종횡비를 쓰면 버퍼가 커질 수 있다.

## 모드 선택

| 이름 | 기본 전역 입력 긴 변 | 기본 상한 | 용도와 비용 |
|---|---:|---:|---|
| `close` | 160 | 10 | 큰 얼굴 중심의 근거리 영상. 작은 얼굴을 많이 놓친다. |
| `fast` | 320 | 10 | 매 프레임 전역 검출. 단일 CPU 지연 기준선 |
| `balanced` | 416 | 10 | Python 기본 설정. 일반 이미지와 영상 |
| `adaptive` | 320 또는 480 | 10 | 영상에서 움직임과 사라진 트랙을 재검사한다. 다수의 작은 얼굴이 보이면 전역 해상도를 높인다. |
| `photo` | 640 | 64 | 고해상도 전역 1회. 사진에서 우선 시도한다. |
| `accurate` | 640 | 64 | 전역과 원본 타일을 모두 검사한다. 4K에서는 처리 시간이 크게 늘어난다. |

입력 종횡비를 유지하고 32배수로 패딩한다. 가로 16대9 영상에서 224는 224×128, 320은 320×192, 480은 480×288이 된다. `score`, `min_face`, `max_faces`, `input_long`, `refine_interval`, `motion_regions`, `tile_size`, `tile_overlap`, `tile_budget`, `hold_frames` 등은 엔진 생성 때 설정한다. `min_face`는 원본 상자의 짧은 변에 대한 출력 필터다. 임계값보다 큰 얼굴의 검출을 보장하지 않는다.

## 입력과 실패 처리

- BGR, RGB, BGRA, RGBA, NV12, NV21, I420을 받는다. 원본 폭과 높이는 각각 128~16384, YUV 4:2:0은 짝수 크기와 BT.601 제한 범위를 사용한다. 메모리와 행 간격은 호출자가 소유하고 호출 중 유지한다. 원본 센서의 왼쪽 위를 기준으로 `x, y, width, height`와 5점 좌표를 반환한다.
- 결과 상한은 1~64다. `available`, `count`와 `flags`를 함께 읽는다. 후보 저장소가 가득 차면 `available`도 실제 총인원보다 작을 수 있다. 영상 시작, 장면 전환, 해상도·회전 변경, 역순이나 중복 시각, 500ms 초과 공백은 추적을 초기화한다. `id`는 스트림 내 임시 번호다.
- `fd_redact_bgr`는 유효한 BGR 목적지에 직접 쓴다. 잘못된 결과, 상한 초과, 불완전한 타일 순회는 전체 검정 처리 후 오류를 반환한다. 목적지 자체가 잘못되면 호출자는 출력을 버려야 한다. 예측 상자는 여백을 15%p 추가한다. 검출 0건이 정상인 영상도 있어 C 함수는 0건만으로 차단하지 않는다.
- CLI는 추가로 실제 관측 수가 `--min-observed`보다 적으면 화면 전체를 가린다. 기본값은 1이고 `--margin` 기본값은 0.35다. 알려진 인원이 많으면 하한을 높인다. 사람 수가 알려지지 않은 상황에서는 일부 얼굴만 검출되는 경우를 이 규칙으로 막을 수 없다. C API 결과는 반드시 같은 프레임에서만 사용한다.

## 시험과 배포

Android NDK r28c와 API 24 ARM64 사용자 모드 에뮬레이션으로 네이티브 기능을 확인했다. 이번 빌드의 Android와 iOS 실기기 성능은 미측정이다. Linux에서 [Android 빌드 환경](docs/android-106.md#소스에서-다시-빌드하기)을 준비하고 `tools/package-galaxy.sh`를 실행하면 APK, AAR, 네이티브 ZIP과 체크섬을 `dist/`에 만든다. 네이티브 ZIP만 필요할 때는 `tools/package-android.sh`를 실행한다.

[측정 명령과 결과](docs/12-implementation-results.md) · [원래 연구 계획](docs/00-executive-summary.md) · [모델 출처와 권리](models/NOTICE.md) · [기기별 빌드 도구](tools/build-mobile.sh)

```sh
python -m pip install pytest==8.4.2
PYTHONPATH=python python -m pytest -q tests
tools/build-mobile.sh native
```

Apple 도구가 갖춰진 Mac에서는 `tools/build-mobile.sh macos` 또는 `tools/build-mobile.sh ios`로 정적 라이브러리를 빌드한다. Android는 `ANDROID_NDK_HOME`을 설치된 NDK 경로로 설정한 후 `tools/build-mobile.sh android`를 실행한다. 각 플랫폼의 실제 검증 범위는 결과 문서를 따른다.

`PYTHON=.venv/bin/python tools/package-ios.sh`를 실행하면 Xcode 프로젝트 생성 스크립트, 앱 소스, 모델, 4K 입력이 든 `dist/fdsdk-ios-arm64-106.zip`을 만든다. [iPhone에서 측정](docs/ios-106.md)과 [Android에서 측정](docs/android-106.md)은 동일한 CPU 벤치마크를 사용한다.
