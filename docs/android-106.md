# Android ARM64에서 얼굴별 106점 확인하기

Android 7.0 이상(API 24+)에서 64비트 ARM 앱을 지원하는 갤럭시용 시험판이다. 기본 설정은 추론을 호출 스레드 하나에서 처리한다. 비교용으로 2스레드도 선택할 수 있다. GPU와 NPU를 사용하지 않는다. **이 버전의 Galaxy S10 호출 시간은 실기기에서 다시 측정해야 한다.**

| 세로 카메라 입력 | 설정 | 실제 검출 크기 | 용도 |
| --- | --- | --- | --- |
| 360×640, 720×1280, 1080×1920 | 96 | 64×96 | 가까운 1·2명용 기본값. 필요할 때 원본 영역이나 전체 화면 재검사 |
| 동일 | 128 | 96×128 | 가까운 인물, 고정 크기 비교 |
| 동일 | 160 | 96×160 | 가까운 인물, 고정 크기 비교 |
| 동일 | 224 | 128×224 | 얼굴 크기가 변할 때 우선 비교 |
| 동일 | 320 | 192×320 | 중간 크기 얼굴 |
| 동일 | 480 | 288×480 | 작은 얼굴과 가림 |

검출기의 가로·세로는 32의 배수다. 224에서는 9:16 영상을 126×224로 맞추고 좌우에 1픽셀씩 채운다. 가로 영상은 두 축을 바꾼다. 원본을 앱에서 먼저 축소할 필요가 없다. 106점은 **원본 영상**에서 각 얼굴을 선택한 모델 크기로 잘라 매번 계산한다. 작은 얼굴이 누락될 수 있으므로 224에서는 실제 인원과 검출 수를 함께 확인한다.

**시험판 8의 기본 설정**은 검출 긴 변 96px, 106점 입력 80×80, CPU 1스레드다. 매 프레임 전체 화면을 검사한다. 작은 얼굴이 사라지면 원본의 해당 영역을 64×64로, 첫 화면에서 다른 얼굴이 있을 만한 곳이나 새 움직임이 보이면 96×96으로 추가 검사한다. 찾지 못했거나 위치가 불분명할 때는 전체 화면을 긴 변 224px 또는 320px로 다시 검사할 수 있다. 이 시간은 검출과 전체 호출 시간에 포함된다. 검출 인원은 두 명으로 제한하지 않는다.

한 스트림에서 같은 인물이 움직이면 이전 영상의 밝기 표본과 현재 원본을 비교해 얼굴을 자르는 위치를 안정화한다. 106점은 매번 현재 영상에서 새로 추론한다. 새 인물이 배경과 비슷하거나 가려진 경우 여전히 놓칠 수 있다. 검출과 106점의 합계인 `wall_ms`와 추가 검사가 실행된 프레임 수 `extra_pass_frames`를 함께 비교한다. [초기·직전 버전과 인식률 비교](https://github.com/jayl2kor/face-descriptor/blob/v0.1.0-android.8/docs/24-programmed-106.md)

**106점 모델은 검출 크기와 별도로 선택한다.** `106점 80px · 고속`은 얼굴별로 밝기 정보 80×80을 사용한다. 시험판 8에서는 두 개의 잔차 블록을 줄이고 좌표 가중치 행렬을 48개 성분으로 분해한 뒤 다시 학습했다. 각 눈에서 원본 밝기 15×11개를 표본으로 읽어 홍채 위치를 보정한다. 시험판 8의 `mesh-80.fd`에는 새 형식 `FDSL0206`을 사용하므로 APK, AAR 또는 네이티브 ZIP의 라이브러리와 모델을 함께 업데이트한다. 새 라이브러리는 시험판 6·7의 `FDSL0106`도 읽는다. 눈과 입의 세부 위치가 112px 모델과 달라질 수 있다. `106점 112px · 근거리`는 밝기 정보와 보정된 회귀식으로 양쪽 홍채를 포함한 모든 점을 매번 계산한다. 홍채 위치와 윤곽의 정확도가 중요하면 같은 영상에 WSP나 컬러 모델을 비교한다. `106점 WSP · 128/192px`는 검출 상자의 긴 변이 원본에서 96px 이상이면 중앙 128×128의 밝기 정보를 쓴다. 더 작은 얼굴에는 192×192 RGB 입력을 쓴다. 기존 192px 좌표계를 유지하며 매 프레임 얼굴별로 양쪽 홍채까지 다시 계산한다. 모델을 바꾸면 얼굴 윤곽이 이동하거나 점이 더 흔들릴 수 있다. 작은 얼굴에서 첫 판정이 실패하면 여백을 줄여 한 번 더 추론한다. 80px와 112px 모델은 큰 얼굴에서도 첫 판정에 실패하면 눈과 입의 위치로 기울기를 다시 추정하고 한 번 더 추론한다. 같은 조건에서 `106점 192px · 컬러`와 `106점 256px · 기존`을 비교할 수 있다. [시험판 6의 3ms 시험과 큰 얼굴 샘플](https://github.com/jayl2kor/face-descriptor/blob/v0.1.0-android.6/docs/22-lite-106.md)

## 갤럭시에 테스트 앱 설치하기

1. [GitHub 시험판](https://github.com/jayl2kor/face-descriptor/releases/tag/v0.1.0-android.8)에서 [fdsdk-galaxy-arm64.apk](https://github.com/jayl2kor/face-descriptor/releases/download/v0.1.0-android.8/fdsdk-galaxy-arm64.apk)를 받는다. 파일을 확인하려면 같은 페이지의 [SHA256SUMS.txt](https://github.com/jayl2kor/face-descriptor/releases/download/v0.1.0-android.8/SHA256SUMS.txt)와 내려받은 파일의 SHA-256을 대조한다.
2. 갤럭시의 **내 파일 → 다운로드**에서 APK를 열고 설치한다. 테스트 인증서로 서명한 앱이다. 기기 또는 조직의 설치 정책을 따른다. 개발용 기기에 ADB가 이미 연결돼 있다면 아래 명령으로도 설치할 수 있다.
3. **FDSDK 106**을 연다. 샘플에 얼굴 상자와 106점이 보이는지 확인한 뒤 **사진 선택**을 눌러 한 장을 분석한다. 사진을 누를 때마다 얼굴별 확대 화면과 전체 사진을 순서대로 보여 준다. 사진은 긴 변이 약 2,048px 이내가 되도록 축소해 읽으며, 앱에서 업로드하거나 파일로 저장하지 않는다. 작은 얼굴은 480px를 선택한 뒤 사진을 다시 열어 비교한다.
4. **검출과 106점 성능 측정**에서 기본값인 720×1280, 검출 96px, 106점 80px, CPU 1스레드, NV12, 600프레임·30fps로 시작한다. **전원 106점 3ms 이내**가 600/600이고 **106점 3ms · SDK 4MB**에 **통과**가 뜨는지 확인한다. 이 판정에는 첫 실행도 포함한다. 검출까지 포함한 호출 평균, P95, 얼굴 위치와 앱 CPU도 기록한다. 화면에서 읽은 픽셀을 쓰는 앱과 비교할 때는 **RGBA · 읽기 완료 후**도 선택한다. 이 옵션에서는 미리 RGBA로 변환한 샘플로 측정한다. 같은 해상도의 **2명** 입력으로 바꿔 두 얼굴의 106점이 모두 나오는지 확인한다. 1080×1920과 360×640에도 각각 1명과 2명 샘플이 있다. 같은 입력을 224px + WSP로도 비교한다. 작은 얼굴은 320·480도 측정한다. 3840×2160을 선택하면 기존 10명 시험을 실행한다. 프레임을 버리지 않으므로 600프레임에 20초 이상 걸릴 수 있다.
5. **측정 JSON 공유**로 기기 모델명, Android API, 입력 조건과 시간·메모리 수치를 내보낸다. 사진이나 얼굴 좌표는 공유 내용에 들어가지 않는다.

```sh
adb shell getprop ro.product.cpu.abilist
adb install -r fdsdk-galaxy-arm64.apk
adb shell am start -n org.fdsdk.galaxy/org.fdsdk.GalaxyActivity
```

세로 1명 샘플은 NASA 우주비행사 사진 한 장에서, 2명 샘플은 NASA Group 21 사진의 서로 다른 두 사람에서 만들었다. 각 장면의 720×1280 영역을 옆으로 옮긴 네 프레임을 반복한다. 1080p는 확대본이다. 기존 4K 샘플은 한 얼굴을 열 곳에 배치했다. 실제 인물별 검출률, 조명, 가림과 각도에 따른 정확도 평가는 별도다. 재생 중 앱 캐시에 최대 약 50MB가 필요하다. 4K RGBA 재생용 네 프레임은 별도로 약 133MB를 쓴다. 측정이 끝나면 임시 입력과 결과 파일을 지운다. 앱에는 실시간 카메라 캡처와 필터가 포함되지 않는다.

## Kotlin과 Java 앱에 AAR 연결하기

[fdsdk-android-arm64.aar](https://github.com/jayl2kor/face-descriptor/releases/download/v0.1.0-android.8/fdsdk-android-arm64.aar)를 앱 모듈의 `libs/`에 두고 `app/build.gradle.kts`에 추가한다. ARM64 라이브러리, JNI, 모델, 점 순서 CSV와 고지가 AAR에 들어 있다. 같은 모듈에 ZIP의 공유 라이브러리를 중복으로 넣지 않는다. [Android 라이브러리 연동 안내](https://developer.android.com/studio/projects/android-library)에서 로컬 AAR 사용법을 확인할 수 있다.

```kotlin
android {
    defaultConfig {
        minSdk = 24
        ndk { abiFilters += "arm64-v8a" }
    }
}
dependencies {
    implementation(files("libs/fdsdk-android-arm64.aar"))
}
```

**시험판 6과 기본 설정이 같다.** `Face106.open(context, 96)`은 `LITE_80`, 나머지 크기는 `WSP_192`를 사용한다. 시험판 5의 96px 기본 모델은 `Face106.open(context, 96, Face106.Model.NEAR_112, 1)`로 선택한다. 둘 다 추론은 호출 스레드 하나에서 진행한다. 모델만 지정해도 1스레드다. 이전 두 인자 호출과 같은 모델과 스레드 수를 쓰려면 `Face106.open(context, 224, Face106.Model.STANDARD_256, 2)`를 사용한다. 192px 컬러 모델은 `Face106.Model.FAST_192`로 선택한다. 한 스트림에 한 인스턴스를 만든다. 초기화와 추론은 UI 스레드 밖에서 실행하고 프레임마다 같은 결과 버퍼를 재사용한다. 예제의 `analyze`는 검출한 모든 얼굴에 106점이 있을 때 결과를 돌려준다.

```kotlin
import android.content.Context
import java.io.Closeable
import java.nio.ByteBuffer
import org.fdsdk.Face106

class FaceStream(context: Context) : Closeable {
    private val sdk = Face106.open(context.applicationContext, 96, Face106.Model.LITE_80, 1)
    private val result = Face106.Result()

    fun analyze(nv21: ByteBuffer, width: Int, height: Int, stride: Int,
                rotation: Int, timestampUs: Long): Face106.Result? {
        sdk.process(nv21, width, height, stride, Face106.Yuv.NV21,
                    rotation, timestampUs, result)
        return result.takeIf { it.complete() }
    }

    fun reset() = sdk.reset()
    override fun close() = sdk.close()
}
```

- RGBA8888을 이미 가지고 있다면 `sdk.processRgba(rgba, width, height, rowBytes, rotation, timestampUs, result)`로 직접 버퍼를 넘긴다. 메모리의 첫 행이 위쪽이고 픽셀 순서가 R, G, B, A여야 한다. 행 간격은 바이트 단위다. 이 경로에는 `Bitmap`이나 전체 화면 복사가 필요 없다. 그래픽 버퍼에서 CPU 메모리로 읽는 시간은 별도로 측정한다.
- YUV 입력은 `ByteBuffer.allocateDirect` 등으로 만든 직접 버퍼다. 현재 `position()`부터 Y 평면, 그 뒤에 NV21의 VU 또는 NV12의 UV가 연속으로 있어야 한다. 두 평면의 행 간격은 같은 바이트 수이고 가로·세로는 짝수다. 필요한 길이는 `stride × height × 3 / 2`바이트다. 픽셀 데이터는 호출이 끝날 때까지 유지한다. CameraX의 `YUV_420_888`은 각 평면의 행·픽셀 간격을 확인하고 필요하면 변환한다.
- `rotation`은 정방향으로 만드는 시계 방향 회전각 0, 90, 180, 270 중 하나다. `timestampUs`는 단조 증가하는 마이크로초 값이다. 카메라 전환이나 영상 탐색 시 `reset()`을, 스트림 종료 시 `close()`를 호출한다. 사진은 소프트웨어 `ARGB_8888` 비트맵과 `sdk.detect(bitmap, result)`를 사용한다.
- `result.size()`는 반환된 얼굴 수이고 `available()`은 상한 적용 전 개수다. `complete()`는 한 명 이상 검출되고 상한 초과, 부분 스캔, 예측, 유효성 오류 없이 전원 106점일 때만 참이다. 예상 인원이 정해져 있으면 `size()`도 비교한다. `flags()`는 C 헤더의 `fd_flags`를 반환한다.
- 얼굴 `i`의 상자는 `boxes[5*i]`부터 x, y, 폭, 높이, 점수 순이다. `pointCount(i) == 106`이면 점 `j`의 x, y는 `xy[212*i + 2*j]`와 바로 다음 값이다. 회전 전 원본 좌표이므로 미리보기의 자르기와 좌우 반전은 표시 단계에서 적용한다. 같은 결과 객체는 다음 호출에서 덮어쓴다. 점 순서는 `assets/fdsdk/landmark-map.csv`에 정의돼 있다.
- 스레드 수에 호출자가 포함된다. 1이면 추론용 보조 스레드를 만들지 않는다. Android의 CPU 코어 배정은 고정하지 않는다. `memoryBytes()`는 현재 인스턴스의 네이티브 검출기와 랜드마크 할당량을 더한다. Java 객체나 `Bitmap`을 복사하는 비용은 별도다.

## 네이티브 ZIP으로 C와 C++에 연결하기

[네이티브 ZIP](https://github.com/jayl2kor/face-descriptor/releases/download/v0.1.0-android.8/fdsdk-android-arm64-106.zip)을 풀고 아래 상대 경로를 사용한다. 모델 로드와 스레드 생성은 영상 처리 전에 한 번만 한다.

- `lib/libfdsdk.so`와 `include/fdsdk.h`를 C/C++ 프로젝트에 연결한다. C ABI 2에서 `fd_mesh_create_for_engine`과 `fd_landmarks_batch`를 지원한다.
- `share/fdsdk/yunet.fd`와 선택한 모델을 앱에서 읽을 수 있는 일반 파일로 준비한다. `share/fdsdk/mesh-80.fd`, `share/fdsdk/mesh-112.fd`, `share/fdsdk/mesh-192-wsp.fd`와 `share/fdsdk/mesh-192.fd`는 106점 전용이고 `share/fdsdk/mesh.fd`는 106·240·280점을 지원한다. `fd_mesh_model_name(mesh)`로 모델을 확인한다. `fd_mesh_input_size(mesh)`는 WSP와 컬러 192 모델에서 모두 192를 반환한다. 모델 로더에는 실제 파일 경로를 넘긴다. 해당 디렉터리에 좌표 순서를 정의한 CSV와 모델 고지가 있다.
- `fd_defaults(FD_FAST, &opts)` 다음에 `opts.input_long = 96; opts.hold_frames = 0;`을 설정한 뒤 `fd_create`로 스트림별 검출기를 만든다. `fd_mesh_create_for_engine(detector, mesh_path, 1, &mesh)`로 연결한다. 두 단계 모두 호출 스레드에서 실행한다.
- `fd_process`에 원본 센서 좌표계의 영상과 단조 증가하는 마이크로초 시각을 넣는다. NV12, NV21, I420 입력은 각 평면의 행 간격을 바이트로 지정한다. 카메라 평면의 픽셀 간격과 메모리 배열이 이 형식과 맞는지 먼저 확인한다. 어댑터에서 복사가 필요하면 그 비용까지 앱 예산에 포함한다.
- `examples/filter106.cpp`를 참고해 검출된 얼굴을 한 번에 `fd_landmarks_batch`에 전달한다. 반환 순서는 얼굴 배열과 같다. `FD_OK`인 경우에도 각 `count`를 확인한다. 얼굴 신뢰도가 낮으면 0이 반환될 수 있다. 타임아웃, 미검출, 예측 상자, 상한 초과, 점 누락 시 예제는 필터에 결과를 넘기지 않는다. 동기 호출이 진행 중이면 10ms 시점에 강제로 멈출 수 없다.

## ADB로 Android 기기에서 속도 재현

ADB로 연결된 테스트 기기에서만 아래 명령을 실행한다. 압축 해제 후 `bin`과 `lib`가 있는 폴더에서 시작한다. 한 번에 인원별 18가지 조합을 실행한다. 4K 10명 시험은 별도로 실행한다. 모델 로드, 카메라 획득, 포맷 재배치, JNI, 필터와 화면 출력은 측정에서 제외된다.

```sh
adb shell mkdir -p /data/local/tmp/fdsdk106
adb push bin lib share input*.nv12 duo-*.nv12 bench-portrait.sh /data/local/tmp/fdsdk106/
adb shell 'cd /data/local/tmp/fdsdk106 && chmod 755 bin/fd_live_bench && sh bench-portrait.sh 600 30 80 1 nv12 1' > portrait-lite.jsonl
adb shell 'cd /data/local/tmp/fdsdk106 && sh bench-portrait.sh 600 30 80 1 nv12 2' > duo-lite.jsonl
adb shell 'cd /data/local/tmp/fdsdk106 && sh bench-portrait.sh 600 30 80 1 rgba 1' > portrait-rgba.jsonl
adb shell 'cd /data/local/tmp/fdsdk106 && sh bench-portrait.sh 600 30 80 1 rgba 2' > duo-rgba.jsonl
adb shell 'cd /data/local/tmp/fdsdk106 && sh bench-portrait.sh 600 30 wsp 1 nv12 1' > portrait-wsp.jsonl
adb shell 'cd /data/local/tmp/fdsdk106 && sh bench-portrait.sh 600 30 192 1 nv12' > portrait-192.jsonl
adb shell 'cd /data/local/tmp/fdsdk106 && sh bench-portrait.sh 600 30 256 1 nv12' > portrait-256.jsonl
```

스크립트의 기본 인자는 `600 30 80 1 nv12 1`로 프레임 수, 목표 fps, 모델(`80`, `112`, `wsp`, `192`, `256`), 스레드 수(`1`, `2`), 입력 형식(`nv12`, `rgba`), 예상 인원(`1`, `2`) 순이다. 최대 속도는 두 번째 인자를 0으로 지정한다. 출력 JSON의 `landmark_model`, `input_format`, `workers`, `backend`를 확인한다. 같은 빌드에서 모델을 바꿔도 검출 코드는 최신 버전이다. 720p 1명과 1080p 2명을 각각 한 조건씩 실행하려면 다음 명령을 사용한다.

```sh
adb shell 'cd /data/local/tmp/fdsdk106 && LD_LIBRARY_PATH=$PWD/lib ./bin/fd_live_bench share/fdsdk/yunet.fd share/fdsdk/mesh-80.fd input-720.nv12 720 1280 0 96 600 30 10 1 1 every rgba'
adb shell 'cd /data/local/tmp/fdsdk106 && LD_LIBRARY_PATH=$PWD/lib ./bin/fd_live_bench share/fdsdk/yunet.fd share/fdsdk/mesh-80.fd duo-1080.nv12 1080 1920 0 96 600 30 10 1 2 every nv12'
```

마지막 인자들은 차례로 폭, 높이, 모드 번호, 검출 입력 긴 변, 예정 프레임 수, 초당 입력 수, 106점을 구할 최대 얼굴 수, 스레드 수, 시험에서 요구할 얼굴 수, 밀린 입력도 전부 처리하는 `every` 옵션, 추론에 넣을 픽셀 형식이다. 입력 긴 변을 480으로 바꾸면 세로 입력은 288×480, 가로 입력은 480×288이 된다. 스레드 수는 코어 고정을 의미하지 않는다.

JSON의 `wall_ms`는 SDK 호출 구간, `arrival_ms`는 입력 예정 시각부터 결과 확인까지다. 배열은 평균, P50, P95, P99, 최댓값 순이다. `all_106_within_10ms`가 `slots`와 같고 `failed_slots`가 0이어야 이 시험의 모든 예정 프레임이 통과한다. 별도 기록인 `first_call_ms`도 10ms 이내여야 한다. 실패한 시험도 수집을 위해 JSON을 출력하므로 프로세스 종료 코드만으로 판정하지 않는다. 짧은 시험 뒤 실제 카메라와 필터를 연결하고, 온도가 오른 상태에서 장시간 다시 측정한다.

기본값에서 추론은 동시에 한 코어만 사용한다. OS가 프레임 사이에 스레드를 다른 코어에 배치할 수 있다. `cpu_one_core_pct`는 재생 구간의 프로세스 CPU 시간을 경과 시간으로 나눈 백분율이며 한 코어를 계속 쓰면 100%다. `process_cpu_ms_per_frame`은 프레임당 프로세스 CPU 시간이다. APK에서는 같은 프로세스의 UI 작업이 포함되고 실제 앱의 카메라·필터 부하는 포함되지 않는다. `every` 모드에서는 처리량이 부족하면 `arrival_ms`에 대기 지연이 누적된다. 예정 프레임 수를 3600으로 바꿔 장시간 시험을 할 수 있다. 모델과 스레드 초기화는 `setup_ms`로 구분한다.

BytePlus 검출 호출과 비교할 때는 `wall_ms[0]`(평균), `wall_ms[2]`(P95)를 사용한다. 재검출을 수행한 프레임 수는 `extra_pass_frames`다. 위치는 `detect_ms`, 전원 106점은 `landmarks_ms`로 나뉜다. `expected_faces`가 1 또는 2이고 `all_106_frames == slots`이며 `mesh_ok == slots × expected_faces`인지 확인한다. `skipped`, `predicted_frames`는 모두 0이어야 한다. S10 비교표의 5.4ms와 6.4ms 안에 전원 106점을 반환한 호출 수는 각각 `all_106_wall_within_5400us`, `all_106_wall_within_6400us`다. `wall_over_5ms`는 호출만, `all_106_within_5ms`는 예정 시각부터 대기까지 포함해 집계한다. 앱의 화면 읽기 시간은 포함하지 않는다.

## 전원 106점 3ms와 메모리 4MB 확인

- `landmarks_3ms_and_memory_pass=true`는 첫 실행과 예열 뒤 모든 예정 프레임에서 요청 인원 전원이 106점을 받았고, **한 프레임에서 전원을 처리한 시간**이 매번 3ms 이하이며, 합산 SDK 메모리가 4,000,000바이트 이내라는 뜻이다. 두 사람의 합산 시간을 인원수로 나누지 않는다.
- `all_landmarks_within_3ms`는 성공한 프레임 수이며 `slots`와 비교한다. 검출 누락, 예측, 인원 불일치, 점 부족과 유효하지 않은 좌표는 통과로 세지 않는다. `landmarks_over_3ms`는 시간 초과 횟수만 집계한다. 첫 실행은 `first_complete`와 `first_landmarks_ms`로 따로 기록한다. 세부 기준은 `landmark_budget_ms`에 기록한다.
- 검출까지 포함하는 시간은 `wall_ms`에 있다. 3ms는 106점 처리 목표다. 동기 호출은 마감 시각에 강제로 중단되지 않는다.

- `fd_mesh_create_for_engine(detector, mesh_path, 1, &mesh)`로 생성한 쌍은 검출과 랜드마크가 같은 작업 공간을 번갈아 쓴다. 같은 쌍의 호출은 순서대로 실행한다. 한 쪽을 먼저 해제해도 다른 쪽은 유효하다. 독립 생성 함수는 작업 공간을 공유하지 않는다.
- `paired_workspace=true`를 확인한다. `sdk_bytes`는 `fd_memory_bytes(detector) + fd_mesh_memory_bytes(mesh)`다. 두 모델, 검출기 상태, 스레드별 작업 공간, 실행기 객체를 포함하며 공유 영역은 한 번만 더한다. 앱 전체 메모리, 운영체제 스레드 스택, 할당기 부가 비용, 라이브러리 코드, 호출자가 보유한 입력과 출력은 별도다. 이 시험은 재생용 4K 원본 네 장만으로도 49,766,400바이트를 사용한다. 앱의 실제 증가량도 기기 프로파일러에서 확인한다.
- `landmarks_ms`는 검출이 끝난 뒤 얼굴 선별, 회전 보정과 색 변환, 전원 106점 계산, 작업 스레드 합류, 좌표 유효성 확인까지다. 첫 호출은 `first_landmarks_ms`에 따로 기록한다. 배열은 평균, P50, P95, P99, 최대 순이다.
- 이전 버전과의 비교를 위해 유지한 `landmarks_and_memory_pass=true`는 첫 호출과 측정 대상 전체 프레임에서 요청한 인원이 모두 106점을 받았고, 각 랜드마크 처리 시간이 10ms 이하이며, 합산 SDK 메모리가 4,000,000바이트 이내라는 뜻이다. `all_landmarks_within_10ms`는 예열을 제외한 통과 프레임 수다. 검출과 대기까지 포함한 목표는 `all_106_within_10ms`와 `first_call_ms`로 따로 확인한다.
- 시험 대상은 16대9 또는 9대16 입력의 96·128·160·224·320·480 검출, 1·2스레드다. 다른 종횡비나 더 큰 검출 크기에서는 공유 버퍼가 커져 4MB를 넘을 수 있다. 버퍼는 해당 쌍에서 사용한 최대 크기로 유지된다.

## 소스에서 다시 빌드하기

Linux x86-64에서 Git 저장소 루트를 기준으로 실행한다. CMake, C++17 컴파일러, JDK 11, Python 3.11, zip, unzip, FFmpeg, OpenSSL, Android SDK Platform 35, Build Tools 35.0.0, NDK r28c를 사용했다. NDK를 다른 경로에 설치했다면 아래 경로를 조정한다.

```sh
export ANDROID_HOME="$HOME/Android/Sdk"
export ANDROID_NDK_HOME="$ANDROID_HOME/ndk/28.2.13676358"
python3 -m venv .venv
.venv/bin/python -m pip install numpy==1.26.4 opencv-python-headless==4.11.0.86
export PYTHON="$PWD/.venv/bin/python"
tools/package-galaxy.sh
tools/test-galaxy.sh
(cd dist && sha256sum -c SHA256SUMS.txt)
```

ARM64에서 FP16 산술을 지원하면 합성곱에 NEON FP16을 사용한다. 지원하지 않는 기기는 NEON FP32로 실행한다. 검출 상자 디코딩과 106점의 마지막 회귀 연산은 FP32다. FP16에서는 임계값 부근의 검출, 정렬과 좌표가 달라질 수 있다. 비교용 FP32 전용 패키지는 `FD_ANDROID_FP16=OFF tools/package-galaxy.sh`로 빌드한다. 기존 `dist/` 파일이 교체된다.

빌드 스크립트가 `dist/`에 APK, AAR, 네이티브 ZIP과 체크섬을 만든다. 서명은 기본적으로 `.cache/galaxy/signing/`에 로컬 테스트 키를 생성해 사용한다. 개인 키와 비밀번호는 배포하지 않는다. 별도 키를 쓰려면 `FD_KEYSTORE`, `FD_KEY_ALIAS`, `FD_STORE_PASS`와 필요한 경우 `FD_KEY_PASS`를 환경 변수로 설정한다. 기존 앱을 덮어쓰려면 같은 서명 키가 필요하다.

빌드 시 APK 서명, 네이티브 라이브러리의 ELF 정렬과 APK 내 [16KB 페이지 정렬](https://developer.android.com/guide/practices/page-sizes)을 검사한다. 테스트 스크립트는 APK와 AAR의 모델·바이너리 일치, 네이티브 ZIP의 입력 일치, Linux JVM에서 같은 JNI 소스의 NV12·NV21·RGBA 및 오류 처리, 세로 영상의 3개 해상도와 6개 검출 크기별 1명·2명 시험, 4K 반복 재생을 확인한다. 실기기 성능은 위 APK 또는 ADB 절차로 측정한다.
