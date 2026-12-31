# FDSDK

사진과 영상에서 여러 얼굴을 찾고, 같은 영상 안에서 위치를 추적하고, 얼굴별 랜드마크를 추출하거나 얼굴을 검게 가린다. C++17 CPU 추론기와 C API, Android AAR, Python 바인딩을 제공한다. 실행 중 네트워크 연결이나 모델 다운로드가 필요 없다.

## 갤럭시에서 바로 써 보기

**[갤럭시 테스트 APK 다운로드](https://github.com/jayl2kor/face-descriptor/releases/download/v0.1.0-android.5/fdsdk-galaxy-arm64.apk)** · [배포 파일 전체](https://github.com/jayl2kor/face-descriptor/releases/tag/v0.1.0-android.5) · [SHA-256 확인](https://github.com/jayl2kor/face-descriptor/releases/download/v0.1.0-android.5/SHA256SUMS.txt)

Android 7.0 이상, 64비트 ARM 앱을 지원하는 기기용이다. APK는 테스트 인증서로 서명했다. [설치 방법과 Kotlin 예제](docs/android-106.md)를 참고한다.

1. 갤럭시에서 APK를 설치한 뒤 **FDSDK 106**을 연다. 확대된 얼굴에 검출 상자와 106점이 표시된다. 사진을 누르면 전체 사진과 얼굴별 확대 화면을 번갈아 볼 수 있다.
2. **사진 선택**으로 기기의 사진을 확인한다. 최대 10명을 처리한다. 앱은 카메라, 전체 사진 접근, 인터넷 권한을 요청하지 않는다.
3. **검출과 106점 성능 측정**의 기본값은 720×1280, 1명, 검출 긴 변 96px, **106점 112px · 근거리**, CPU 1스레드, NV12, 600프레임·30fps다. 2명 입력과 RGBA도 선택할 수 있다. **측정 시작**을 누르면 호출 평균과 P95, 얼굴 위치, 106점, 전원 처리 수, 앱 CPU와 SDK 메모리가 표시된다. **측정 JSON 공유**로 결과를 내보낼 수 있다.

가까운 1~2명이 주로 나오는 영상에는 `Face106.open(context, 96)`을 사용한다. 원본을 그대로 넣으면 9:16 영상의 검출 입력은 패딩을 포함해 64×96이 된다. 얼굴을 못 찾거나 직전 프레임에 보인 얼굴이 사라지면 같은 프레임을 128×224로 다시 검사한다. 106점은 검출된 인원 모두에 대해 원본에서 매번 계산한다. GPU와 NPU는 쓰지 않는다.

**작은 얼굴이 들어오거나 눈과 윤곽이 흔들리면** `Face106.open(context, 224, Face106.Model.WSP_192, 1)`을 비교한다. 새로 들어온 작은 두 번째 얼굴은 근거리 설정에서 놓칠 수 있다. 더 작은 얼굴에는 320·480을 권한다. 96 이외의 두 인자 호출은 이제 WSP와 CPU 1스레드가 기본이다. 이전 기본 조합은 `Face106.open(context, 224, Face106.Model.STANDARD_256, 2)`로 선택한다.

![720p ARM64 출력의 106점. 왼쪽은 한 명, 가운데와 오른쪽은 두 명 영상의 각 얼굴](benchmarks/single/near.jpg)

[최신 싱글코어 측정](docs/21-single-kernels.md) · [106점 모델별 품질 비교](docs/19-single-106.md) · [BytePlus 사양과 관련 논문 조사](docs/20-mobile-references.md) · [검출 크기별 시험](docs/17-portrait-106.md)

<p>
  <img src="docs/images/android-106.png" width="254" alt="기본 샘플 얼굴에 106점을 표시한 확대 화면">
</p>

위 사진은 이전 시험판의 Android 7.0 ARM64 에뮬레이터 화면이다. 세로 시험은 1명 샘플과 서로 다른 2명이 나온 샘플을 세 가지 해상도로 재생한다. 4K 측정에는 같은 얼굴을 열 위치에 놓고 움직인 샘플을 사용한다. 실제 카메라와 필터를 연결할 때는 입력 변환과 화면 출력 시간도 측정해야 한다.

| 용도 | 다운로드 | 포함 내용 |
| --- | --- | --- |
| 갤럭시에서 설치 후 확인 | [APK](https://github.com/jayl2kor/face-descriptor/releases/download/v0.1.0-android.5/fdsdk-galaxy-arm64.apk) | 사진 106점 표시와 360p·720p·1080p·4K 측정 |
| Kotlin·Java 앱 연동 | [AAR](https://github.com/jayl2kor/face-descriptor/releases/download/v0.1.0-android.5/fdsdk-android-arm64.aar) | `org.fdsdk.Face106`, JNI, ARM64 라이브러리, 모델 |
| C·C++ 연동 및 ADB 측정 | [네이티브 ZIP](https://github.com/jayl2kor/face-descriptor/releases/download/v0.1.0-android.5/fdsdk-android-arm64-106.zip) | 헤더, 공유 라이브러리, 모델, 예제, NV12 입력 7종, 일괄 측정 도구 |

## 성능과 검증 범위

**직전 시험판 대비 PC 싱글코어에서 720p·1080p의 검출과 106점 합산 시간이 약 10% 줄었다.** 두 버전 모두 검출 긴 변 96px, NEAR_112, NV12를 사용했다. 연속으로 600프레임씩 네 번 처리하고 각 실행의 P50 중 중앙값을 표에 담았다.

| 원본 | 인원 | Android .4 소스 | Android .5 소스 | 단축 |
| --- | ---: | ---: | ---: | ---: |
| 720×1280 | 1 | 0.359ms | 0.324ms | 9.6% |
| 720×1280 | 2 | 0.618ms | 0.556ms | 10.0% |
| 1080×1920 | 1 | 0.365ms | 0.328ms | 10.1% |
| 1080×1920 | 2 | 0.627ms | 0.561ms | 10.5% |

[측정 조건과 30fps 결과, ARM64 비교](docs/21-single-kernels.md) · [이전 모델 비교](docs/19-single-106.md) · [이전 2스레드 비교](docs/18-fast-106.md)

**Galaxy S10에서 새 버전의 속도와 앱 CPU 사용률은 미측정이다.** APK에서 5.4ms와 6.4ms 이내에 검출 전원의 106점이 나온 호출 수를 확인할 수 있다. 지원되는 ARM64 CPU에서 NEON FP16, 나머지에서는 NEON FP32를 사용한다. 96px + NEAR의 네이티브 SDK 할당량은 ARM64 기능 시험에서 약 1.76~2.00MB였다. 앱, 코드와 영상 버퍼는 별도다. [S10 측정과 Kotlin 예제](docs/android-106.md)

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

[헤더](include/fdsdk.h)와 [가림 예제](examples/redact.c)는 C 프로젝트에서 바로 쓸 수 있다. 검출에는 `models/yunet.fd`만 필요하다. 106점은 `models/mesh-112.fd`(근거리), `models/mesh-192-wsp.fd`(가변 휘도·RGB), `models/mesh-192.fd`(RGB) 중 하나를 추가로 연다. 106·240·280점 공용 모델은 `models/mesh.fd`다. 배포할 때 [원본 모델 고지](models/NOTICE.md)와 각 라이선스를 포함한다.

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
