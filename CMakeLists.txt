cmake_minimum_required(VERSION 3.20)
project(cpp_inference_demo LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

if(NOT OpenCV_DIR AND EXISTS ${CMAKE_SOURCE_DIR}/third_party/opencv/build)
  set(OpenCV_DIR ${CMAKE_SOURCE_DIR}/third_party/opencv/build)
endif()
find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs dnn)
message(STATUS "OpenCV ${OpenCV_VERSION} from ${OpenCV_DIR}")

if(MSVC)
  add_compile_options(/W4 /utf-8 /permissive-)
endif()

# --- core pipeline (static, shared by the DLL and the unit tests) -----------
add_library(inference_core_impl STATIC
  src/core/preprocess.cpp
  src/core/postprocess.cpp
  src/core/engine.cpp)
target_include_directories(inference_core_impl PUBLIC src/core include)
target_link_libraries(inference_core_impl PUBLIC ${OpenCV_LIBS})
set_target_properties(inference_core_impl PROPERTIES POSITION_INDEPENDENT_CODE ON)

# --- InferenceCore.dll (C ABI) ----------------------------------------------
add_library(InferenceCore SHARED src/core/capi.cpp)
target_compile_definitions(InferenceCore PRIVATE INFERENCE_CORE_EXPORTS)
target_include_directories(InferenceCore PUBLIC include)
target_link_libraries(InferenceCore PRIVATE inference_core_impl)

# --- C++ console client -------------------------------------------------------
add_executable(ic_cli apps/cpp_cli/main.cpp)
target_link_libraries(ic_cli PRIVATE InferenceCore ${OpenCV_LIBS} psapi)
target_compile_definitions(ic_cli PRIVATE _CRT_SECURE_NO_WARNINGS)

# --- unit tests -----------------------------------------------------------------
enable_testing()
add_executable(ic_tests tests/test_main.cpp)
target_link_libraries(ic_tests PRIVATE InferenceCore inference_core_impl)
target_compile_definitions(ic_tests PRIVATE
  IC_TEST_MODEL="${CMAKE_SOURCE_DIR}/models/yolox_s.onnx"
  IC_TEST_IMAGE="${CMAKE_SOURCE_DIR}/samples/images/bicycle_race.jpg")
add_test(NAME ic_tests COMMAND ic_tests)

# copy the OpenCV runtime next to the executables
if(WIN32)
  list(GET OpenCV_LIBS 0 _ocv_target) # opencv_world for the prebuilt package
  get_target_property(_ocv_dll_rel ${_ocv_target} IMPORTED_LOCATION_RELEASE)
  get_target_property(_ocv_dll_dbg ${_ocv_target} IMPORTED_LOCATION_DEBUG)
  add_custom_command(TARGET InferenceCore POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
      "$<IF:$<CONFIG:Debug>,${_ocv_dll_dbg},${_ocv_dll_rel}>" "$<TARGET_FILE_DIR:InferenceCore>")
endif()
