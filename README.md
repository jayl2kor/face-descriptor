# FDSDK

사진과 영상에서 여러 얼굴을 찾고, 같은 영상 안에서 위치를 추적하고, 얼굴 영역을 검게 가린다. C++17로 구현한 CPU 추론기와 C API, Python 바인딩, 명령행 예제를 제공한다. 기본 실행에는 네트워크 연결이나 모델 다운로드가 필요 없다.

**현재 단계는 실험용 SDK 0.1이다.** 일반 영상에는 `adaptive`, 사진에는 `photo`, 작은 얼굴이 중요한 오프라인 검토에는 `accurate`를 우선 권한다. 원본을 공개하기 전에는 결과를 검수해야 한다. 실기기와 각도별 검증 상태는 [구현 결과와 사양 대조표](docs/12-implementation-results.md)에 정리했다.

## 바로 실행하기

Linux x86-64 번들에는 바로 쓸 수 있는 공유 라이브러리가 포함되어 있다. 압축 해제 후 해당 폴더에서 `export FDSDK_LIB="$PWD/dist/linux-x86_64/lib/libfdsdk.so"`를 설정하고 아래 Python 예제로 이동한다. AVX2와 FMA를 지원하면 `linux-avx2` 경로를 선택할 수 있다. 직접 빌드한 결과를 사용하려면 `unset FDSDK_LIB`를 실행한다.

저장소 루트에서 실행한다. 기본 빌드는 CPU별 기본 명령어를 사용한다. AVX2와 FMA가 있는 x86 환경에서 측정 결과를 재현하려면 첫 명령에 `-DFD_AVX2=ON`을 추가한다.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --parallel 4
ctest --test-dir build -C Release --output-on-failure
cmake --install build --config Release --prefix "$PWD/dist/local"
```

[헤더](include/fdsdk.h)와 [가림 예제](examples/redact.c)는 C 프로젝트에서 바로 쓸 수 있다. 검출에는 `models/yunet.fd`만 필요하다. 밀집 랜드마크와 자세 출력을 요청할 때 `models/mesh.fd`를 추가로 연다. 배포할 때 [원본 모델 고지](models/NOTICE.md)와 각 라이선스를 포함한다.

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

## 모드 선택

| 이름 | 기본 전역 입력 긴 변 | 기본 상한 | 용도와 비용 |
|---|---:|---:|---|
| `close` | 160 | 10 | 큰 얼굴 중심의 근거리 영상. 작은 얼굴을 많이 놓친다. |
| `fast` | 320 | 10 | 매 프레임 전역 검출. 단일 CPU 지연 기준선 |
| `balanced` | 416 | 10 | Python 기본 설정. 일반 이미지와 영상 |
| `adaptive` | 320 또는 480 | 10 | 영상에서 움직임과 사라진 트랙을 재검사한다. 다수의 작은 얼굴이 보이면 전역 해상도를 높인다. |
| `photo` | 640 | 64 | 고해상도 전역 1회. 사진에서 우선 시도한다. |
| `accurate` | 640 | 64 | 전역과 원본 타일을 모두 검사한다. 4K에서는 처리 시간이 크게 늘어난다. |

입력 종횡비를 유지하고 32배수로 패딩한다. 16대9 영상에서 320은 320×192가 된다. `score`, `min_face`, `max_faces`, `input_long`, `refine_interval`, `motion_regions`, `tile_size`, `tile_overlap`, `tile_budget`, `hold_frames` 등은 엔진 생성 때 설정한다. `min_face`는 원본 상자의 짧은 변에 대한 출력 필터다. 임계값보다 큰 얼굴의 검출을 보장하지 않는다.

## 입력과 실패 처리

- BGR, RGB, BGRA, RGBA, NV12, NV21, I420을 받는다. 원본 폭과 높이는 각각 128~16384, YUV 4:2:0은 짝수 크기와 BT.601 제한 범위를 사용한다. 메모리와 행 간격은 호출자가 소유하고 호출 중 유지한다. 원본 센서의 왼쪽 위를 기준으로 `x, y, width, height`와 5점 좌표를 반환한다.
- 결과 상한은 1~64다. `available`, `count`와 `flags`를 함께 읽는다. 후보 저장소가 가득 차면 `available`도 실제 총인원보다 작을 수 있다. 영상 시작, 장면 전환, 해상도·회전 변경, 역순이나 중복 시각, 500ms 초과 공백은 추적을 초기화한다. `id`는 스트림 내 임시 번호다.
- `fd_redact_bgr`는 유효한 BGR 목적지에 직접 쓴다. 잘못된 결과, 상한 초과, 불완전한 타일 순회는 전체 검정 처리 후 오류를 반환한다. 목적지 자체가 잘못되면 호출자는 출력을 버려야 한다. 예측 상자는 여백을 15%p 추가한다. 검출 0건이 정상인 영상도 있어 C 함수는 0건만으로 차단하지 않는다.
- CLI는 추가로 실제 관측 수가 `--min-observed`보다 적으면 화면 전체를 가린다. 기본값은 1이고 `--margin` 기본값은 0.35다. 알려진 인원이 많으면 하한을 높인다. 사람 수가 알려지지 않은 상황에서는 일부 얼굴만 검출되는 경우를 이 규칙으로 막을 수 없다. C API 결과는 반드시 같은 프레임에서만 사용한다.

## 시험과 배포

[측정 명령과 결과](docs/12-implementation-results.md) · [원래 연구 계획](docs/00-executive-summary.md) · [모델 출처와 권리](models/NOTICE.md) · [기기별 빌드 도구](tools/build-mobile.sh)

```sh
python -m pip install pytest==8.4.2
PYTHONPATH=python python -m pytest -q tests
tools/build-mobile.sh native
```

Apple 도구가 갖춰진 Mac에서는 `tools/build-mobile.sh macos` 또는 `tools/build-mobile.sh ios`로 정적 라이브러리를 빌드한다. Android는 `ANDROID_NDK_HOME`을 설치된 NDK 경로로 설정한 후 `tools/build-mobile.sh android`를 실행한다. 각 플랫폼의 실제 검증 범위는 결과 문서를 따른다.
