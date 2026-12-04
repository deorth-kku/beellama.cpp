message(STATUS "Using RPC backend")

ggml_add_backend_library(ggml-rpc
                         ggml-rpc.cpp
                         log.cpp
                         transport.cpp
                        )

# The RPC target is compiled without arch flags (unlike ggml-cpu); follow
# GGML_AVX2 on x86 so the AVX2 mask-scan path in ggml-rpc-mask.h is used.
if (GGML_SYSTEM_ARCH STREQUAL "x86" AND GGML_AVX2)
    if (CMAKE_CXX_COMPILER_ID MATCHES "MSVC")
        target_compile_options(ggml-rpc PRIVATE /arch:AVX2)
    else()
        target_compile_options(ggml-rpc PRIVATE -mavx2)
    endif()
endif()

# AVX-512BW is not implied by the AVX2 flags above, so the faster mask-scan
# and bit-pack paths in ggml-rpc-mask.h (guarded by __AVX512BW__) need their
# own flag. The binary then requires a CPU with AVX-512BW. MSVC has no
# /arch:AVX512BW, /arch:AVX512 defines __AVX2__ and __AVX512BW__ together.
if (GGML_SYSTEM_ARCH STREQUAL "x86" AND GGML_AVX512_BW)
    if (CMAKE_CXX_COMPILER_ID MATCHES "MSVC")
        target_compile_options(ggml-rpc PRIVATE /arch:AVX512)
    else()
        target_compile_options(ggml-rpc PRIVATE -mavx2 -mavx512bw)
    endif()
endif()

# BMI2 pext shortens the AVX2 mask bit repack in ggml-rpc-mask.h (guarded by
# __BMI2__). MSVC does not define __BMI2__ under /arch:AVX2 even though it
# accepts the instructions, so define it manually (same as ggml-cpu).
if (GGML_SYSTEM_ARCH STREQUAL "x86" AND GGML_BMI2)
    if (CMAKE_CXX_COMPILER_ID MATCHES "MSVC")
        target_compile_definitions(ggml-rpc PRIVATE __BMI2__)
    else()
        target_compile_options(ggml-rpc PRIVATE -mbmi2)
    endif()
endif()

if (WIN32)
    target_link_libraries(ggml-rpc PRIVATE ws2_32)
endif()

# RDMA auto-detection: Linux RoCE/IB via libibverbs, Apple RDMA-over-Thunderbolt via librdma
if (APPLE)
    set(RDMA_LIB_NAME rdma)
    set(RDMA_DESC "Apple RDMA-over-Thunderbolt, UC")
elseif (NOT WIN32)
    set(RDMA_LIB_NAME ibverbs)
    set(RDMA_DESC "auto-detected")
endif()

if (RDMA_LIB_NAME)
    find_library(RDMA_LIB ${RDMA_LIB_NAME})
    if (RDMA_LIB)
        option(GGML_RPC_RDMA "ggml: enable RDMA transport for RPC" ON)
    else()
        option(GGML_RPC_RDMA "ggml: enable RDMA transport for RPC" OFF)
    endif()
else()
    set(GGML_RPC_RDMA OFF CACHE BOOL "RDMA not available on this platform" FORCE)
endif()

if (GGML_RPC_RDMA)
    if (NOT RDMA_LIB)
        find_library(RDMA_LIB ${RDMA_LIB_NAME} REQUIRED)
    endif()
    target_compile_definitions(ggml-rpc PRIVATE GGML_RPC_RDMA)
    if (APPLE)
        # librdma.dylib only exists on macOS 26.2 and later. Link it weakly so a build made
        # where it exists still loads where it does not; checked at runtime before use
        # but with BUILD_SHARED_LIBS=OFF ggml-rpc is a static archive and never links
        # so the librdma symbols used by transport-apple.cpp stay undefined.
        target_link_options(ggml-rpc PUBLIC "LINKER:-weak_library,${RDMA_LIB}")
        target_compile_definitions(ggml-rpc PRIVATE GGML_RPC_RDMA_APPLE)
        target_sources(ggml-rpc PRIVATE transport-apple.cpp)
    else()
        target_link_libraries(ggml-rpc PRIVATE ${RDMA_LIB})
    endif()
    message(STATUS "  RDMA transport enabled (${RDMA_DESC})")
else()
    message(STATUS "  RDMA transport disabled")
endif()
