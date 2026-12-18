cmake_minimum_required(VERSION 3.18)
project(lab1_yolo LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Библиотеки OpenCV 4.x для vc16 совместимы с новыми версиями MSVC
if(MSVC AND NOT DEFINED OpenCV_RUNTIME AND EXISTS "${OpenCV_DIR}/x64/vc16/lib/OpenCVConfig.cmake")
    set(OpenCV_RUNTIME vc16)
endif()
find_package(OpenCV REQUIRED COMPONENTS core imgproc videoio dnn)
set(ONNXRUNTIME_DIR "" CACHE PATH "Extracted ONNX Runtime SDK")
find_path(ORT_INCLUDE_DIR onnxruntime_cxx_api.h HINTS "${ONNXRUNTIME_DIR}/include" REQUIRED)
find_library(ORT_LIBRARY onnxruntime HINTS "${ONNXRUNTIME_DIR}/lib" REQUIRED)

add_executable(yolo_video main.cpp)
target_include_directories(yolo_video PRIVATE ${OpenCV_INCLUDE_DIRS} ${ORT_INCLUDE_DIR})
target_link_libraries(yolo_video PRIVATE ${OpenCV_LIBS} ${ORT_LIBRARY})

if(WIN32)
    file(GLOB ORT_DLLS "${ONNXRUNTIME_DIR}/lib/*.dll")
    foreach(dll IN LISTS ORT_DLLS)
        add_custom_command(TARGET yolo_video POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different "${dll}" "$<TARGET_FILE_DIR:yolo_video>")
    endforeach()
    if(TARGET opencv_world)
        add_custom_command(TARGET yolo_video POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different "$<TARGET_FILE:opencv_world>" "$<TARGET_FILE_DIR:yolo_video>")
    endif()
    # Модуль FFmpeg для чтения и записи видео поставляется отдельной DLL
    get_filename_component(OPENCV_ROOT "${OpenCV_DIR}" ABSOLUTE)
    file(GLOB_RECURSE OPENCV_VIDEO_DLLS "${OPENCV_ROOT}/*opencv_videoio_ffmpeg*.dll")
    foreach(dll IN LISTS OPENCV_VIDEO_DLLS)
        add_custom_command(TARGET yolo_video POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different "${dll}" "$<TARGET_FILE_DIR:yolo_video>")
    endforeach()
endif()
