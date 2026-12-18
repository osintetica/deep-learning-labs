cmake_minimum_required(VERSION 3.18)
project(vae_codec LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
find_package(Torch REQUIRED)
add_executable(vae_codec main.cpp)
target_link_libraries(vae_codec PRIVATE ${TORCH_LIBRARIES})
separate_arguments(TORCH_FLAGS NATIVE_COMMAND "${TORCH_CXX_FLAGS}")
target_compile_options(vae_codec PRIVATE ${TORCH_FLAGS})

if(MSVC)
    target_compile_options(vae_codec PRIVATE /utf-8 /bigobj)
    file(GLOB TORCH_DLLS "${TORCH_INSTALL_PREFIX}/lib/*.dll")
    add_custom_command(TARGET vae_codec POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
        ${TORCH_DLLS} "$<TARGET_FILE_DIR:vae_codec>")
endif()
