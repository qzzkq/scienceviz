cmake_minimum_required(VERSION 3.16)
project(scienceviz LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(MSVC)
    add_compile_options(/W4)
else()
    add_compile_options(-Wall -Wextra -Wpedantic)
endif()

add_library(scienceviz_lib
    src/volume.cpp
    src/synthetic.cpp
    src/npy.cpp
    src/render.cpp
)
target_include_directories(scienceviz_lib PUBLIC src)
target_include_directories(scienceviz_lib SYSTEM PUBLIC third_party)
find_package(OpenMP QUIET COMPONENTS CXX)
if(OpenMP_CXX_FOUND)
    target_link_libraries(scienceviz_lib PRIVATE OpenMP::OpenMP_CXX)
endif()

# Ядро симуляции: сетка, газодинамика, конфиг, снимки. От рендера не зависит.
add_library(svcore
    src/core/grid.cpp
    src/core/sim1d.cpp
    src/core/hydro3d.cpp
)
target_include_directories(svcore PUBLIC src)

add_library(grid_volume src/grid_volume.cpp)
target_link_libraries(grid_volume PUBLIC scienceviz_lib svcore)

add_executable(scienceviz src/main.cpp)
target_link_libraries(scienceviz PRIVATE grid_volume)

add_executable(scienceviz_sim1d src/sim1d_main.cpp)
target_link_libraries(scienceviz_sim1d PRIVATE svcore)

add_executable(scienceviz_tests tests/test_all.cpp)
target_link_libraries(scienceviz_tests PRIVATE scienceviz_lib)

add_executable(svcore_tests tests/test_core.cpp)
target_link_libraries(svcore_tests PRIVATE svcore)

add_executable(grid_volume_tests tests/test_grid_volume.cpp)
target_link_libraries(grid_volume_tests PRIVATE grid_volume)

add_executable(hydro3d_tests tests/test_hydro3d.cpp)
target_link_libraries(hydro3d_tests PRIVATE svcore)

option(SCIENCEVIZ_BUILD_SIM3D "Build the FFTW-based cosmological solver" OFF)
if(SCIENCEVIZ_BUILD_SIM3D)
    find_path(FFTW3_INCLUDE_DIR fftw3.h)
    find_library(FFTW3_LIBRARY NAMES fftw3 libfftw3-3)
    if(NOT FFTW3_INCLUDE_DIR OR NOT FFTW3_LIBRARY)
        message(FATAL_ERROR "SCIENCEVIZ_BUILD_SIM3D needs the FFTW3 double-precision library and headers")
    endif()

    add_library(svcosmo
        src/core/cosmology.cpp
        src/core/poisson3d.cpp
        src/core/sim3d.cpp
    )
    target_link_libraries(svcosmo PUBLIC svcore PRIVATE ${FFTW3_LIBRARY})
    target_include_directories(svcosmo SYSTEM PRIVATE ${FFTW3_INCLUDE_DIR})

    add_executable(scienceviz_sim3d src/sim3d_main.cpp)
    target_link_libraries(scienceviz_sim3d PRIVATE svcosmo grid_volume)

    add_executable(sim3d_tests tests/test_sim3d.cpp)
    target_link_libraries(sim3d_tests PRIVATE svcosmo)
endif()

enable_testing()
add_test(NAME scienceviz_tests COMMAND scienceviz_tests)
add_test(NAME svcore_tests COMMAND svcore_tests)
add_test(NAME grid_volume_tests COMMAND grid_volume_tests)
add_test(NAME hydro3d_tests COMMAND hydro3d_tests)
if(SCIENCEVIZ_BUILD_SIM3D)
    add_test(NAME sim3d_tests COMMAND sim3d_tests)
endif()

find_package(Python3 COMPONENTS Interpreter QUIET)
if(Python3_Interpreter_FOUND)
    execute_process(COMMAND ${Python3_EXECUTABLE} -c "import numpy"
        RESULT_VARIABLE NUMPY_RESULT OUTPUT_QUIET ERROR_QUIET)
    if(NUMPY_RESULT EQUAL 0)
        add_test(NAME snapshot_pipeline
            COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/test_pipeline.py $<TARGET_FILE:scienceviz>)
        add_test(NAME video_interpolation
            COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/test_video_interpolation.py)
        add_test(NAME sim1d_reference
            COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/test_sim1d.py $<TARGET_FILE:scienceviz_sim1d>)
        execute_process(COMMAND ${Python3_EXECUTABLE} -c "import scipy.fft"
            RESULT_VARIABLE SCIPY_RESULT OUTPUT_QUIET ERROR_QUIET)
        if(SCIPY_RESULT EQUAL 0)
            add_test(NAME hydro3d_reference
                COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/test_hydro3d.py $<TARGET_FILE:hydro3d_tests>)
        endif()
    endif()
endif()
