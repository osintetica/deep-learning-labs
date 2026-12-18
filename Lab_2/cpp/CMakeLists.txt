cmake_minimum_required(VERSION 3.18)
project(wine_quality LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Torch REQUIRED)
add_executable(wine_cv main.cpp)
target_link_libraries(wine_cv PRIVATE ${TORCH_LIBRARIES})
separate_arguments(TORCH_FLAGS NATIVE_COMMAND "${TORCH_CXX_FLAGS}")
target_compile_options(wine_cv PRIVATE ${TORCH_FLAGS})

if(MSVC)
    target_compile_options(wine_cv PRIVATE /utf-8 /bigobj)
    file(GLOB TORCH_DLLS "${TORCH_INSTALL_PREFIX}/lib/*.dll")
    add_custom_command(TARGET wine_cv POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
        ${TORCH_DLLS} "$<TARGET_FILE_DIR:wine_cv>")
endif()
