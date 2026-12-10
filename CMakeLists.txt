cmake_minimum_required(VERSION 3.31)

# Claimed before project(), not after: CMake's Darwin module reads the
# deployment target while it is probing the compiler, so a set() further down is
# silently ignored. 14.0 rather than eacp's 11.0 floor: MLX, which the Magenta
# backend is built on, needs macOS 14, and magenta-realtime builds against it.
if (APPLE AND NOT CMAKE_OSX_DEPLOYMENT_TARGET)
    if (CMAKE_SYSTEM_NAME STREQUAL "iOS")
        set(CMAKE_OSX_DEPLOYMENT_TARGET "15.0" CACHE STRING
                "Minimum iOS version MagnetaRT targets")
    else ()
        set(CMAKE_OSX_DEPLOYMENT_TARGET "14.0" CACHE STRING
                "Minimum macOS version MagnetaRT targets")
    endif ()
endif ()

project(MagnetaRT VERSION 0.1.0 LANGUAGES C CXX)

if (CMAKE_SIZEOF_VOID_P EQUAL 4)
    message(FATAL_ERROR
            "MagnetaRT requires a 64-bit toolchain (x64 or ARM64), but the "
            "selected compiler targets 32-bit "
            "(CMAKE_SIZEOF_VOID_P=${CMAKE_SIZEOF_VOID_P}, "
            "arch='${CMAKE_SYSTEM_PROCESSOR}').")
endif ()

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# eacp links its static libraries into runtime-loaded plugins and webview
# helpers, so every static lib in the tree — ours and the CPM-fetched ones — has
# to be position-independent or the shared-object link fails on Linux. Set here
# as well as there so it reaches the dependencies configured below.
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if (APPLE)
    # Objective-C as well as Objective-C++, and first. With only OBJCXX enabled
    # CMake hands every .m file to it, and the fetched trees have some.
    enable_language(OBJC)
    enable_language(OBJCXX)

    # CMake already puts -lobjc on the link line of everything that pulls in
    # Objective-C. Xcode adds -fobjc-link-runtime on top for any target with its
    # own .mm sources, and ld warns about the duplicate.
    set(CMAKE_XCODE_ATTRIBUTE_CLANG_LINK_OBJC_RUNTIME NO)
endif ()

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/CMake")

option(MAGNETA_RT_UNITY_BUILD
        "Compile MagnetaRT libraries as CMake unity builds" OFF)
option(MAGNETA_RT_CI_BUILD "Mirror the exact flag set used by CI builds" OFF)

if (MAGNETA_RT_CI_BUILD)
    set(MAGNETA_RT_UNITY_BUILD ON CACHE BOOL
            "Compile MagnetaRT libraries as CMake unity builds" FORCE)
    set(EACP_UNITY_BUILD ON CACHE BOOL
            "Compile eacp libraries as CMake unity builds" FORCE)
    set(MAKEASOUND_UNITY_BUILD ON CACHE BOOL
            "Enable unity (jumbo) build for the MakeASound library" FORCE)
    set(MIRO_UNITY_BUILD ON CACHE BOOL
            "Enable CMake unity build for the Miro library" FORCE)
endif ()

include(MagnetaTargetSetup)

if (PROJECT_IS_TOP_LEVEL)
    magneta_default_setup()
endif ()

set(CMAKE_CXX_STANDARD 20)

# eacp first: it brings Miro and ea_data_structures along, which MakeASound then
# finds already populated instead of fetching a second copy at a different tag.
find_package(eacp REQUIRED)
find_package(MakeASound REQUIRED)

set(EACP_COMPANY_NAME "eacp")

# The Magenta backend: Google's magentart::core, which is MLX on Metal and runs
# on Apple Silicon Macs only. Everywhere else the library builds without it —
# the engine interface, the audio player and the null engine — and the player
# app is skipped. Cross-platform inference is a later stage, with the models
# rewritten in eacp's GPU DSL as another backend behind the same interface.
if (APPLE AND NOT IOS AND CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64")
    set(magneta_can_build_magenta ON)
else ()
    set(magneta_can_build_magenta OFF)
endif ()

option(MAGNETA_RT_ENABLE_MAGENTA
        "Fetch magenta-realtime (MLX, TFLite, SentencePiece) and build the Magenta backend"
        ${magneta_can_build_magenta})

if (MAGNETA_RT_ENABLE_MAGENTA AND NOT magneta_can_build_magenta)
    message(FATAL_ERROR
            "MAGNETA_RT_ENABLE_MAGENTA is ON, but magenta-realtime's C++ library "
            "(magentart::core) runs on Apple Silicon macOS only: it is MLX on Metal "
            "plus Apple frameworks (system '${CMAKE_SYSTEM_NAME}', processor "
            "'${CMAKE_SYSTEM_PROCESSOR}'). Configure with "
            "-DMAGNETA_RT_ENABLE_MAGENTA=OFF to build the platform-independent "
            "parts only.")
endif ()

if (MAGNETA_RT_ENABLE_MAGENTA)
    find_package(MagentaRT REQUIRED)
else ()
    message(STATUS
            "MagnetaRT: the Magenta backend is macOS/Apple Silicon only and is "
            "not built here; building the engine interface, the audio player and "
            "the null engine. The MagnetaPlayer app needs a model backend and is "
            "skipped.")
endif ()

add_subdirectory(Lib)

option(MAGNETA_RT_ENABLE_APPS "Build the MagnetaRT apps" ${PROJECT_IS_TOP_LEVEL})

if (MAGNETA_RT_ENABLE_APPS)
    add_subdirectory(Apps)
endif ()

if (PROJECT_IS_TOP_LEVEL AND NOT IOS)
    set(magneta_tests_by_default ON)
else ()
    set(magneta_tests_by_default OFF)
endif ()

option(MAGNETA_RT_ENABLE_TESTS "Enable tests for MagnetaRT"
        ${magneta_tests_by_default})

if (MAGNETA_RT_ENABLE_TESTS)
    enable_testing()
    add_subdirectory(Tests)
endif ()
