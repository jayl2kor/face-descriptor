# Android ARM64에서 얼굴별 106점 확인하기

이 패키지는 `arm64-v8a`, 최소 API 24용 네이티브 개발 및 성능 시험본이다. **검출과 전원 106점을 매 프레임 10ms에 처리한다는 보장은 없다.** 모델 로드와 스레드 생성은 영상 처리 전에 한 번만 한다.

## 앱 연동

- `lib/libfdsdk.so`와 `include/fdsdk.h`를 C/C++ 프로젝트에 연결한다. C ABI 2에서 `fd_mesh_create_for_engine`과 `fd_landmarks_batch`를 지원한다. Java나 Kotlin에서는 앱 쪽 JNI 연결이 필요하다. AAR, 카메라 어댑터와 APK는 포함하지 않는다.
- `share/fdsdk/yunet.fd`와 `share/fdsdk/mesh.fd`를 앱에서 읽을 수 있는 일반 파일로 준비한다. 모델 로더에는 실제 파일 경로를 넘긴다. 해당 디렉터리에 좌표 순서를 정의한 CSV와 모델 고지가 있다.
- `fd_defaults(FD_FAST, &opts)`로 시작하고 `fd_create`로 스트림별 검출기를 만든다. `fd_mesh_create_for_engine(detector, mesh_path, 2, &mesh)`로 연결한다. 호출 스레드와 추가 스레드 하나가 가중치를 공유한다.
- `fd_process`에 원본 센서 좌표계의 영상과 단조 증가하는 마이크로초 시각을 넣는다. NV12, NV21, I420 입력은 각 평면의 행 간격을 바이트로 지정한다. 카메라 평면의 픽셀 간격과 메모리 배열이 이 형식과 맞는지 먼저 확인한다. 어댑터에서 복사가 필요하면 그 비용까지 앱 예산에 포함한다.
- `examples/filter106.cpp`를 참고해 검출된 얼굴을 한 번에 `fd_landmarks_batch`에 전달한다. 반환 순서는 얼굴 배열과 같다. `FD_OK`인 경우에도 각 `count`를 확인한다. 얼굴 신뢰도가 낮으면 0이 반환될 수 있다. 타임아웃, 미검출, 예측 상자, 상한 초과, 점 누락 시 예제는 필터에 결과를 넘기지 않는다. 동기 호출이 진행 중이면 10ms 시점에 강제로 멈출 수 없다.

## Android 기기에서 속도 재현

ADB로 연결된 테스트 기기에서만 아래 명령을 실행한다. 압축 해제 후 `bin`과 `lib`가 있는 폴더에서 시작한다. 입력은 같은 NASA 얼굴을 열 곳에 놓고 수평 이동한 4K NV12 네 프레임이다. 모델 로드, 카메라 획득, 포맷 재배치, JNI, 필터와 화면 출력은 측정에서 제외된다.

```sh
adb shell mkdir -p /data/local/tmp/fdsdk106
adb push bin lib share input.nv12 /data/local/tmp/fdsdk106/
adb shell 'cd /data/local/tmp/fdsdk106 && chmod 755 bin/fd_live_bench && LD_LIBRARY_PATH=$PWD/lib ./bin/fd_live_bench share/fdsdk/yunet.fd share/fdsdk/mesh.fd input.nv12 3840 2160 0 320 300 30 10 2 10 every'
```

마지막 인자들은 차례로 폭, 높이, 모드 번호, 검출 입력 긴 변, 예정 프레임 수, 초당 입력 수, 106점을 구할 최대 얼굴 수, 스레드 수, 시험에서 요구할 얼굴 수, 밀린 입력도 전부 처리하는 every 옵션이다. 입력 긴 변을 480으로 바꾸면 검출기 입력이 480×288이 된다. 스레드 수는 코어 고정을 의미하지 않는다.

JSON의 `wall_ms`는 SDK 호출 구간, `arrival_ms`는 입력 예정 시각부터 결과 확인까지다. 배열은 평균, P50, P95, P99, 최댓값 순이다. `all_106_within_10ms`가 300이고 `failed_slots`가 0이어야 이 시험의 모든 예정 프레임이 통과한다. 별도 기록인 `first_call_ms`도 10ms 이내여야 한다. 실패한 시험도 수집을 위해 JSON을 출력하므로 프로세스 종료 코드만으로 판정하지 않는다. 짧은 시험 뒤 실제 카메라와 필터를 연결하고, 온도가 오른 상태에서 장시간 다시 측정한다.

CPU 측정 경로는 호출 스레드와 추가 스레드 하나만 사용한다. 실제 기기에서 사용할 수 있는 두 코어만 골라 고정하려면 기기의 허용 CPU 목록을 먼저 확인하고 그에 맞게 프로세스 선호도를 지정한다. 이 예시는 특정 코어를 강제로 선택하지 않는다. `every` 모드에서는 처리량이 부족하면 `arrival_ms`에 대기 지연이 누적된다. 300을 3600으로 바꿔 장시간 시험을 할 수 있다. 모델과 스레드 초기화는 `setup_ms`로 구분한다.

## 랜드마크 10ms와 메모리 4MB 확인

- `fd_mesh_create_for_engine(detector, mesh_path, 2, &mesh)`로 생성한 쌍은 검출과 랜드마크가 같은 작업 공간을 번갈아 쓴다. 같은 쌍의 호출은 순서대로 실행한다. 한 쪽을 먼저 해제해도 다른 쪽은 유효하다. 독립 생성 함수는 작업 공간을 공유하지 않는다.
- `paired_workspace=true`를 확인한다. `sdk_bytes`는 `fd_memory_bytes(detector) + fd_mesh_memory_bytes(mesh)`다. 두 모델, 검출기 상태, 스레드별 작업 공간, 실행기 객체를 포함하며 공유 영역은 한 번만 더한다. 앱 전체 메모리, 운영체제 스레드 스택, 할당기 부가 비용, 라이브러리 코드, 호출자가 보유한 입력과 출력은 별도다. 이 시험은 재생용 4K 원본 네 장만으로도 49,766,400바이트를 사용한다. 앱의 실제 증가량도 기기 프로파일러에서 확인한다.
- `landmarks_ms`는 검출이 끝난 뒤 얼굴 선별, 회전 보정과 색 변환, 전원 106점 계산, 작업 스레드 합류, 좌표 유효성 확인까지다. 첫 호출은 `first_landmarks_ms`에 따로 기록한다. 배열은 평균, P50, P95, P99, 최대 순이다.
- `landmarks_and_memory_pass=true`는 첫 호출과 측정 대상 전체 프레임에서 요청한 인원이 모두 106점을 받았고, 각 랜드마크 처리 시간이 10ms 이하이며, 합산 SDK 메모리가 4,000,000바이트 이내라는 뜻이다. `all_landmarks_within_10ms`는 예열을 제외한 통과 프레임 수다. 검출과 대기까지 포함한 목표는 `all_106_within_10ms`와 `first_call_ms`로 따로 확인한다.
- 시험 대상은 16대9 입력의 320×192와 480×288 검출, 2스레드다. 다른 종횡비나 더 큰 검출 크기에서는 공유 버퍼가 커져 4MB를 넘을 수 있다. 버퍼는 해당 쌍에서 사용한 최대 크기로 유지된다.
