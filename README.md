# cpp-inference-demo

C++ 영상 AI 추론 모듈(DLL)과 이를 호출하는 C++·C# 응용프로그램 데모입니다.

> **개인 학습 프로젝트**입니다. 회사나 고객의 코드·이미지는 사용하지 않았습니다. 모델과 샘플 이미지는 공개 라이선스 자료만 사용합니다.

## 목적

이 저장소는 의료영상 AI 소프트웨어 개발 업무의 기본 흐름을 작은 규모로 구현합니다.

- C++ 기반 AI 모듈을 DLL로 만들고 C ABI로 공개합니다.
- C++ 응용프로그램과 C# 응용프로그램이 같은 DLL을 호출합니다. C#은 P/Invoke를 사용합니다.
- OpenCV로 영상을 전처리하고, 추론 결과를 후처리(박스 복원, NMS)합니다.
- 단위 테스트를 작성하고, 반복 실행 시 처리시간과 메모리 추이를 측정합니다.

## 구조

```mermaid
flowchart LR
    subgraph Apps["응용프로그램"]
        CLI["ic_cli.exe<br/>C++ 콘솔"]
        WPF["InferenceDemo.exe<br/>C# WPF (MVVM)"]
        TEST["ic_tests.exe<br/>단위 테스트"]
    end
    subgraph DLL["InferenceCore.dll (C ABI)"]
        CAPI["capi.cpp<br/>ic_create / ic_detect_bgr / ic_draw_detections"]
        ENG["Engine<br/>모델·버퍼 보유"]
        PRE["Preprocessor<br/>letterbox, HWC→NCHW"]
        NET["OpenCV DNN<br/>YOLOX-S (ONNX)"]
        POST["YoloxDecoder + NMS"]
    end
    CLI -->|"inference_core.h"| CAPI
    WPF -->|"P/Invoke"| CAPI
    TEST --> CAPI
    TEST -.->|"내부 함수 직접 테스트"| PRE
    TEST -.-> POST
    CAPI --> ENG
    ENG --> PRE --> NET --> POST
```

```text
include/inference_core.h     C ABI 헤더 (C++/C# 공용 계약)
src/core/                    DLL 구현
  preprocess.*               letterbox 리사이즈, 채널 순서 변경, 정규화, NCHW 변환
  postprocess.*              YOLOX 출력 디코딩, 좌표 복원, IoU, NMS
  engine.*                   모델과 모든 작업 버퍼를 멤버로 보유하는 추론 엔진
  capi.cpp                   C ABI 래퍼 (예외를 경계 밖으로 내보내지 않음)
apps/cpp_cli/                C++ 콘솔 클라이언트 (이미지/폴더 처리, --bench 측정)
apps/csharp_wpf/             C# WPF 클라이언트 (MVVM, P/Invoke)
tests/                       단위 테스트 (CTest)
scripts/setup_deps.ps1       OpenCV, 모델, 샘플 이미지 다운로드
bench/                       1,000회 반복 측정 로그와 메모리 CSV
docs/images/                 결과 이미지와 실행 화면
```

## 모델 선택과 이유

| 항목 | 내용 |
|---|---|
| 모델 | YOLOX-S, [OpenCV Zoo `object_detection_yolox_2022nov.onnx`](https://github.com/opencv/opencv_zoo/tree/main/models/object_detection_yolox) |
| 라이선스 | Apache 2.0 |
| 학습 데이터 | COCO 2017 (80개 클래스) |
| 입력 | 1×3×640×640, RGB, 0~255 값 그대로 (평균·표준편차 정규화 없음) |
| 출력 | 1×8400×85 (stride 8/16/32 격자, 박스 4 + objectness 1 + 클래스 80) |
| 런타임 | OpenCV 4.12.0 DNN 모듈 (CPU) |

의료영상 모델 대신 일반 물체 검출 모델을 사용했습니다. 이유는 다음과 같습니다.

- 흉부 X-ray 공개 데이터(NIH ChestX-ray14, Montgomery 등)는 사용할 수 있지만, 바로 쓸 수 있는 ONNX 가중치 중 라이선스가 명확한 것을 찾기 어려웠습니다.
- 가중치를 직접 학습하면 이 데모의 범위(3~4일)를 넘습니다.
- 이 데모의 목적은 모델 성능이 아니라 **DLL 구조, 전처리·후처리, 응용프로그램 연동, 측정**입니다. 이 부분은 모델 종류와 관계없이 같습니다.

모델을 바꾸려면 `Preprocessor`의 옵션(입력 크기, 정규화 값, 채널 순서)과 디코더만 교체하면 됩니다. 예를 들어 폐 영역 분할 모델로 바꾸면 `YoloxDecoder` 대신 마스크 후처리(임계값, 최대 연결 요소, 원본 크기 복원)를 넣습니다.

## 빌드 방법

### 준비물

- Windows 10/11 x64
- Visual Studio 2022 (C++ 데스크톱 개발 워크로드)
- CMake 3.20 이상
- .NET SDK 9 (WPF 클라이언트용)

### 순서

1. 의존성을 내려받으세요. OpenCV 4.12.0(약 200MB 압축 해제), YOLOX-S 모델(36MB), 샘플 이미지 3장을 받습니다.

   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts\setup_deps.ps1
   ```

2. C++ 프로젝트를 빌드하세요.

   ```powershell
   cmake -S . -B build -G "Visual Studio 17 2022" -A x64
   cmake --build build --config Release
   ```

   `build\bin\Release\`에 `InferenceCore.dll`, `ic_cli.exe`, `ic_tests.exe`, `opencv_world4120.dll`이 생성됩니다.

3. 단위 테스트를 실행하세요.

   ```powershell
   ctest --test-dir build -C Release --output-on-failure
   ```

4. C# WPF 클라이언트를 빌드하세요. 2단계의 DLL이 출력 폴더로 복사됩니다.

   ```powershell
   dotnet build apps\csharp_wpf -c Release
   ```

## 실행 방법

### C++ 콘솔 클라이언트

```powershell
# 폴더 안의 모든 이미지를 처리하고 out\*_result.jpg로 저장
build\bin\Release\ic_cli.exe models\yolox_s.onnx samples\images --out out

# 같은 이미지로 1,000회 반복하고 메모리 추이를 CSV로 저장
build\bin\Release\ic_cli.exe models\yolox_s.onnx samples\images\bicycle_race.jpg --bench 1000 --csv bench\memory_1000.csv
```

출력 예시:

```text
traffic.jpg (1280x853): 2 objects | pre 0.7 ms, infer 219.1 ms, post 0.05 ms, total 219.9 ms
    car            0.94  [273, 391, 792, 290]
    person         0.90  [757, 336, 120, 358]
    saved: out\traffic_result.jpg
```

### C# WPF 클라이언트

```powershell
# UI 실행. 저장소의 models\yolox_s.onnx를 자동으로 찾습니다.
apps\csharp_wpf\bin\Release\net9.0-windows\InferenceDemo.exe

# 시작할 때 모델을 로드하고 이미지 1장을 바로 추론
apps\csharp_wpf\bin\Release\net9.0-windows\InferenceDemo.exe --model models\yolox_s.onnx --image samples\images\bicycle_parade.jpg

# 화면 없이 실행: 결과 이미지 저장 + 20회 반복 측정
apps\csharp_wpf\bin\Release\net9.0-windows\InferenceDemo.exe --selftest models\yolox_s.onnx samples\images\traffic.jpg out\traffic_wpf.jpg 20
```

UI에서는 [모델 로드] → [이미지 열기] 순서로 누르세요. 이미지 위에 검출 박스가 표시되고, 오른쪽 표에 클래스·점수·좌표가, 상태 표시줄에 단계별 처리시간이 표시됩니다. [반복 100회]를 누르면 평균 처리시간과 메모리 변화를 표시합니다.

![WPF 실행 화면](docs/images/wpf_screenshot.jpg)

## 파이프라인

### 1. 전처리 (`src/core/preprocess.cpp`)

1. 원본 비율을 유지하면서 긴 변이 640이 되도록 배율을 계산합니다. `scale = min(640 / W, 640 / H)`
2. 640×640 버퍼를 회색(114)으로 채우고, 축소한 이미지를 왼쪽 위에 놓습니다(letterbox).
3. BGR을 RGB로 바꾸고 `(x - mean) × scale_factor`를 적용합니다. YOLOX-S는 mean 0, scale 1을 사용합니다.
4. HWC(uint8)를 NCHW(float32) blob으로 변환합니다. 채널 평면마다 blob 메모리를 직접 가리키는 `cv::Mat` 헤더를 만들어 `convertTo`로 바로 씁니다. 중간 복사가 없습니다.

### 2. 추론 (`src/core/engine.cpp`)

OpenCV DNN의 `readNetFromONNX`로 모델을 한 번만 로드합니다. 백엔드는 OpenCV, 대상은 CPU입니다.

### 3. 후처리 (`src/core/postprocess.cpp`)

1. 8400개 anchor마다 `score = objectness × 최고 클래스 확률`을 계산하고, 임계값(0.35) 미만은 버립니다.
2. 격자 좌표와 stride로 박스 중심·크기를 복원합니다. `cx = (px + gx) × stride`, `w = exp(pw) × stride`
3. letterbox 배율로 나누어 원본 이미지 좌표로 되돌리고, 이미지 경계로 자릅니다.
4. 클래스별 greedy NMS(IoU 0.45)로 겹친 박스를 제거합니다. 결과는 점수 내림차순입니다.

### 4. C ABI (`include/inference_core.h`)

- 모든 함수는 `extern "C"`, `__cdecl`이고 C 기본 자료형과 POD 구조체만 사용합니다.
- 메모리는 호출자가 소유합니다. 이미지 버퍼와 결과 배열을 호출자가 넘기고, DLL은 메모리를 반환하지 않습니다. 그래서 C#에서 해제 규칙을 따로 맞출 필요가 없습니다.
- C++ 예외는 DLL 경계를 넘지 않습니다. 오류는 반환 코드(`ic_status`)와 `ic_last_error()`로 전달합니다.
- `ic_abi_version()`으로 헤더와 DLL의 버전 불일치를 확인합니다.
- 핸들 하나는 스레드 하나에서만 사용해야 합니다. 여러 스레드에서 사용하려면 스레드마다 핸들을 만드세요.

### 5. 메모리 재사용 설계

| 버퍼 | 위치 | 재사용 방법 |
|---|---|---|
| 모델(네트워크) | `Engine::net_` | `ic_create`에서 한 번 로드 |
| letterbox 이미지 640×640×3 | `Preprocessor::letterbox_` | 생성자에서 할당, 이후 `create()`가 크기가 같으면 재할당하지 않음 |
| 입력 blob 1×3×640×640 | `Engine::blob_` | 같은 이유로 첫 호출 이후 재할당 없음 (단위 테스트로 포인터 동일 확인) |
| 채널 분리 버퍼 | `Preprocessor::channels_` | 멤버로 보관 |
| 네트워크 출력 | `Engine::outputs_` | 멤버 벡터, OpenCV DNN이 내부 blob 재사용 |
| 검출 결과 벡터 | `Engine::detections_` | `reserve(256)`, `clear()`/`resize()`는 용량을 줄이지 않음 |
| C# 결과 배열 | `InferenceEngine._buffer` | 300개짜리 배열 하나를 매 호출 재사용 |

## 테스트

`tests/test_main.cpp`에 외부 프레임워크 없이 작성한 테스트 10개(검사 49개)가 있습니다.

| 테스트 | 확인 내용 |
|---|---|
| `preprocess_shape_and_letterbox` | blob 모양 1×3×640×640, 1280×720 입력의 배율 0.5, RGB 순서, 패딩 값 114 |
| `preprocess_portrait_pads_right` | 세로 이미지의 오른쪽 패딩 |
| `preprocess_normalization_mean_scale` | `(x - mean) × scale` 정규화 값 |
| `preprocess_reuses_buffers` | 입력 크기가 달라도 blob 메모리 주소가 바뀌지 않음 |
| `iou_values` | IoU 계산 (일치, 분리, 부분 겹침) |
| `nms_suppresses_same_class_overlap` | 같은 클래스 겹침 제거, 다른 클래스 유지, 점수 정렬 |
| `nms_threshold_boundary` | IoU 0.333에서 임계값 0.4/0.3에 따른 유지·제거 |
| `yolox_decode_maps_back_to_source` | 합성 출력 텐서의 격자 디코딩과 원본 좌표 복원 |
| `capi_rejects_bad_input` | 잘못된 경로·크기·NULL 인자에 대한 오류 반환 |
| `capi_end_to_end_with_model` | 실제 모델로 샘플 이미지에서 person 검출, capacity 제한 동작 (모델이 없으면 건너뜀) |

## 측정 결과

### 측정 조건

| 항목 | 값 |
|---|---|
| 측정일 | 2026-12-06 |
| CPU | Intel Core Ultra 7 155H (16코어/22스레드, 노트북) |
| 메모리 | 32GB |
| OS | Windows 11 Home, 전원 연결, 전원 구성표 "균형 조정" |
| 컴파일러 | Visual Studio 2022 (17.13), Release(x64) |
| 런타임 | OpenCV 4.12.0 DNN, CPU 백엔드, 스레드 수 기본값(OpenCV 자동) |
| 모델 | YOLOX-S, 입력 640×640, FP32 |
| 입력 | `samples/images/bicycle_race.jpg` (1280×960), 같은 이미지를 1,000회 반복 |
| 측정 방법 | `ic_cli.exe --bench 1000`. 단계별 시간은 DLL 안에서 `std::chrono::steady_clock`으로 측정. 메모리는 `GetProcessMemoryInfo`(PrivateUsage, WorkingSetSize)를 50회마다 기록 |

원본 로그: [`bench/bench_1000.log`](bench/bench_1000.log), 메모리 CSV: [`bench/memory_1000.csv`](bench/memory_1000.csv)

### 처리시간 (1,000회)

| 단계 | 평균(ms) | p50(ms) | p95(ms) |
|---|---:|---:|---:|
| 전처리 | 1.15 | 1.03 | 1.93 |
| 추론 | 365.72 | 351.47 | 451.28 |
| 후처리 | 0.11 | 0.08 | 0.23 |
| 합계 | 366.98 | 352.71 | 452.75 |

- 전체 시간의 99% 이상이 추론입니다. 전처리(letterbox, NCHW 변환)는 약 1ms, 후처리(디코딩, NMS)는 약 0.1ms입니다.
- 첫 호출은 296.65ms, 2~1,000회 평균은 367.05ms입니다.
- 같은 PC에서 측정 시점에 따라 결과가 크게 달랐습니다. 같은 조건의 직전 1,000회 측정(빌드 작업과 일부 겹침)은 평균 267.15ms, p50 242.88ms였습니다. 노트북 CPU의 클럭·코어 배정 변동 때문으로 보며, 원인은 따로 확인하지 않았습니다.

### 메모리 추이 (1,000회)

| 시점 | Private bytes(MB) | Working set(MB) |
|---|---:|---:|
| 모델 로드 전 | 4.2 | - |
| 모델 로드 후 | 41.7 | - |
| 이미지 로드 후, 첫 추론 전 | 45.2 | 53.8 |
| 1회 추론 후 | 264.4 | 273.0 |
| 100회 후 | 265.2 | 274.1 |
| 500회 후 | 265.1 | 274.1 |
| 1,000회 후 | 265.2 | 274.3 |

- 첫 추론에서 약 219MB가 늘어납니다. OpenCV DNN이 첫 `forward()`에서 레이어별 내부 버퍼를 할당하기 때문입니다.
- 50~1,000회 구간의 private bytes는 265.15~265.25MB(폭 0.1MB), working set은 274.05~274.25MB(폭 0.2MB) 안에 머뭅니다. 1회 이후 1,000회까지 증가량은 private bytes +0.78MB, working set +1.29MB입니다. 대부분 2~50회 사이에 생겼고, 이후에는 늘지 않습니다. 반복 추론에서 메모리가 계속 늘어나는 현상(누수)은 관찰되지 않았습니다.

### 참고: OpenCV 스레드 수에 따른 차이 (각 100회)

`--threads N`으로 `cv::setNumThreads`를 바꿔 측정했습니다([`bench/threads_100.log`](bench/threads_100.log)).

| 스레드 수 | 합계 평균(ms) | p50(ms) | p95(ms) |
|---|---:|---:|---:|
| 기본값 | 416.68 | 411.15 | 495.84 |
| 4 | 378.41 | 371.23 | 433.12 |
| 8 | 296.58 | 287.04 | 360.62 |
| 16 | 325.01 | 321.80 | 379.44 |

이 PC에서는 8스레드가 가장 빨랐습니다. 다만 측정마다 편차가 크므로 경향만 참고하세요.

### C# WPF 클라이언트 경유 측정

`InferenceDemo.exe --selftest ... 20` (traffic.jpg, 1280×853, 20회): 평균 합계 312.87ms, private memory 288.8MB → 288.6MB. C++ 클라이언트와 같은 검출 결과(car 0.94, person 0.90)가 나왔습니다.

## 결과 이미지

`ic_cli.exe`가 저장한 결과입니다. 원본은 CC0 이미지입니다([출처](samples/SOURCES.md)).

| | |
|---|---|
| ![bicycle_parade](docs/images/bicycle_parade_result.jpg) | ![traffic](docs/images/traffic_result.jpg) |
| ![bicycle_race](docs/images/bicycle_race_result.jpg) | |

## 한계

- **의료영상 모델이 아닙니다.** COCO 일반 물체 검출 모델이므로 X-ray 등 의료영상에서는 의미 있는 결과가 나오지 않습니다. 의료 데이터 특유의 처리(DICOM 읽기, 12/16비트 window level, 픽셀 간격 보정)도 구현하지 않았습니다.
- **CPU 전용입니다.** OpenCV DNN의 CPU 백엔드만 사용합니다. GPU(CUDA), ONNX Runtime, TensorRT, OpenVINO 비교는 하지 않았습니다.
- **처리시간 편차가 큽니다.** 노트북 CPU(하이브리드 P/E 코어, 전원 관리)에서 측정했기 때문에 같은 입력에서도 처리시간이 크게 달라집니다. 측정값은 이 PC의 참고값입니다.
- **배치·비동기 처리가 없습니다.** 한 번에 이미지 1장을 동기 방식으로 처리합니다.
- **메모리 측정 범위.** 프로세스 전체의 working set과 private bytes만 측정했습니다. 힙 할당 횟수를 직접 세지는 않았습니다.
- **정확도 평가가 없습니다.** COCO val 등으로 mAP를 측정하지 않았습니다. 이 데모는 공개된 학습 가중치를 그대로 사용합니다.

## 라이선스와 출처

- 이 저장소의 코드: 개인 학습용
- OpenCV 4.12.0: Apache 2.0
- YOLOX-S ONNX (OpenCV Zoo): Apache 2.0
- 샘플 이미지: CC0, [samples/SOURCES.md](samples/SOURCES.md)
