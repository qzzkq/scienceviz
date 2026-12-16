cmake_minimum_required(VERSION 3.16)
project(scienceviz LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(MSVC)
    add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/W4>)
else()
    add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>")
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

option(SV_DOUBLE_GRID "Store 3D fields in double precision" OFF)
if(SV_DOUBLE_GRID)
    target_compile_definitions(svcore PUBLIC SV_DOUBLE_GRID)
endif()

option(SV_HYDRO_OPENMP "Parallelize CPU gas dynamics with OpenMP" OFF)
if(SV_HYDRO_OPENMP)
    find_package(OpenMP REQUIRED COMPONENTS CXX)
    target_link_libraries(svcore PRIVATE OpenMP::OpenMP_CXX)
endif()
option(SV_CUDA_GAS "Build CUDA gas fluxes" OFF)
if(SV_CUDA_GAS)
    enable_language(CUDA)
    target_sources(svcore PRIVATE src/core/hydro_cuda.cu)
    target_compile_definitions(svcore PRIVATE SV_CUDA_GAS)
    set_target_properties(svcore PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED YES)
    target_compile_options(svcore PRIVATE "$<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr;--fmad=false>")
endif()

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

option(SV_CUFFT "Enable --cufft for single-node gravity" OFF)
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

    if(SV_CUFFT)
        enable_language(CUDA)
        find_package(CUDAToolkit REQUIRED)
        target_sources(svcosmo PRIVATE src/core/cufft_solver.cu)
        target_compile_definitions(svcosmo PRIVATE SV_CUFFT)
        target_link_libraries(svcosmo PRIVATE CUDA::cufft)
        set_target_properties(svcosmo PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED YES)
    endif()

    add_executable(scienceviz_sim3d src/sim3d_main.cpp)
    target_link_libraries(scienceviz_sim3d PRIVATE svcosmo grid_volume)

    add_executable(resolution_study tests/resolution_study.cpp)
    target_link_libraries(resolution_study PRIVATE svcosmo)

    add_executable(ch1_dust_growth tests/ch1_dust_growth.cpp)
    target_link_libraries(ch1_dust_growth PRIVATE svcosmo)

    add_executable(sim3d_tests tests/test_sim3d.cpp)
    target_link_libraries(sim3d_tests PRIVATE svcosmo)
    if(SV_CUFFT)
        target_compile_definitions(sim3d_tests PRIVATE SV_CUFFT)
    endif()
endif()

enable_testing()
add_test(NAME scienceviz_tests COMMAND scienceviz_tests)
add_test(NAME svcore_tests COMMAND svcore_tests)
add_test(NAME grid_volume_tests COMMAND grid_volume_tests)
add_test(NAME hydro3d_tests COMMAND hydro3d_tests)
if(SV_CUDA_GAS)
    add_test(NAME hydro_cuda_step COMMAND hydro3d_tests --compare-cuda)
    set_tests_properties(hydro_cuda_step PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=2")
endif()
if(SCIENCEVIZ_BUILD_SIM3D)
    add_test(NAME sim3d_tests COMMAND sim3d_tests)
endif()

option(SV_MPI_HDF5 "Enable collective HDF5 output in the MPI cosmological solver" OFF)
option(SV_ENABLE_MPI "Build distributed grid tools and MPI tests" OFF)
if(SV_ENABLE_MPI)
    find_package(MPI REQUIRED COMPONENTS CXX)
    add_library(svmpi src/mpi/halo.cpp src/mpi/gas_exchange.cpp)
    target_include_directories(svmpi PUBLIC src)
    target_link_libraries(svmpi PUBLIC svcore MPI::MPI_CXX)

    if(SCIENCEVIZ_BUILD_SIM3D)
        add_library(svmpi_cosmo src/mpi/cosmology.cpp src/mpi/iterative_poisson.cpp src/mpi/multigrid.cpp)
        target_link_libraries(svmpi_cosmo PUBLIC svmpi svcosmo)
        add_executable(svmpi_cosmo_tests tests/test_mpi_cosmology.cpp)
        target_link_libraries(svmpi_cosmo_tests PRIVATE svmpi_cosmo)
        add_executable(scienceviz_mpi_sim3d src/sim3d_main.cpp)
        target_compile_definitions(scienceviz_mpi_sim3d PRIVATE SCIENCEVIZ_MPI_SIM3D)
        target_link_libraries(scienceviz_mpi_sim3d PRIVATE svmpi_cosmo grid_volume)
        if(SV_MPI_HDF5)
            enable_language(C)
            set(HDF5_PREFER_PARALLEL TRUE)
            find_package(HDF5 REQUIRED COMPONENTS C)
            if(NOT HDF5_IS_PARALLEL)
                message(FATAL_ERROR "SV_MPI_HDF5 requires parallel HDF5 for the selected MPI")
            endif()
            target_sources(scienceviz_mpi_sim3d PRIVATE src/mpi/hdf_snapshot.cpp)
            target_compile_definitions(scienceviz_mpi_sim3d PRIVATE SV_MPI_HDF5)
            target_link_libraries(scienceviz_mpi_sim3d PRIVATE HDF5::HDF5)
        endif()

    endif()

    add_executable(svmpi_tests tests/test_mpi.cpp)
    target_link_libraries(svmpi_tests PRIVATE svmpi)
    add_executable(mpi_hello examples/mpi_hello.cpp)
    target_link_libraries(mpi_hello PRIVATE MPI::MPI_CXX)
    add_executable(mpi_pingpong examples/mpi_pingpong.cpp)
    target_link_libraries(mpi_pingpong PRIVATE MPI::MPI_CXX)
    add_executable(mpi_diffusion examples/mpi_diffusion.cpp)
    target_link_libraries(mpi_diffusion PRIVATE svmpi)

    add_executable(ch1_mpi_gas_wave tests/ch1_mpi_gas_wave.cpp)
    target_link_libraries(ch1_mpi_gas_wave PRIVATE svmpi)

    foreach(ranks 1 2 3)
        if(SCIENCEVIZ_BUILD_SIM3D)
            add_test(NAME mpi_cosmology_${ranks} COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${ranks}
                ${MPIEXEC_PREFLAGS} $<TARGET_FILE:svmpi_cosmo_tests> ${MPIEXEC_POSTFLAGS})
            set_tests_properties(mpi_cosmology_${ranks} PROPERTIES TIMEOUT 60 PROCESSORS ${ranks})
        endif()
        add_test(NAME gas_wave_${ranks} COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${ranks}
            ${MPIEXEC_PREFLAGS} $<TARGET_FILE:ch1_mpi_gas_wave> ${MPIEXEC_POSTFLAGS})
        set_tests_properties(gas_wave_${ranks} PROPERTIES TIMEOUT 45 PROCESSORS ${ranks})
        add_test(NAME svmpi_${ranks}
            COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${ranks}
                ${MPIEXEC_PREFLAGS} $<TARGET_FILE:svmpi_tests> ${MPIEXEC_POSTFLAGS})
        set_tests_properties(svmpi_${ranks} PROPERTIES TIMEOUT 45 PROCESSORS ${ranks})
        foreach(halo 1 2)
            add_test(NAME diffusion_${ranks}_halo${halo}
                COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${ranks}
                    ${MPIEXEC_PREFLAGS} $<TARGET_FILE:mpi_diffusion> ${MPIEXEC_POSTFLAGS}
                    --nx 17 --ny 13 --nz 19 --halo ${halo} --steps 20)
            set_tests_properties(diffusion_${ranks}_halo${halo}
                PROPERTIES TIMEOUT 60 PROCESSORS ${ranks})
        endforeach()
    endforeach()
endif()

find_package(Python3 COMPONENTS Interpreter QUIET)
if(Python3_Interpreter_FOUND)
    add_test(NAME hydro_balance COMMAND ${Python3_EXECUTABLE} -B
        ${CMAKE_SOURCE_DIR}/tests/test_hydro_balance.py)
    add_test(NAME mpi_parameters COMMAND ${Python3_EXECUTABLE} -B
        ${CMAKE_SOURCE_DIR}/tests/test_mpi_parameters.py)
    if(TARGET scienceviz_mpi_sim3d)
        add_test(NAME mpi_restart_3 COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_SOURCE_DIR}/tests/test_mpi_restart.py
            ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 3 ${MPIEXEC_PREFLAGS}
            $<TARGET_FILE:scienceviz_mpi_sim3d> ${MPIEXEC_POSTFLAGS})
        set_tests_properties(mpi_restart_3 PROPERTIES PROCESSORS 3 TIMEOUT 90)
    endif()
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
