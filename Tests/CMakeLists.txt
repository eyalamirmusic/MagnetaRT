set(CMAKE_FOLDER Tests)

find_package(NanoTest REQUIRED)

# nano_add_executable with eacp's AppInfo stamped in, as every executable of
# the tree has it (magneta_embed_app_info). The embedding is a custom command,
# which reaches only targets of the directory that adds it, so it happens where
# each test executable is defined rather than once from here.
function(magneta_add_test_executable target)
    nano_add_executable(${target} ${ARGN})
    magneta_embed_app_info(${target})
endfunction()

# The entry point a GPU-touching test executable links instead of NanoTest's
# own — see Support/GpuTestMain.cpp. Named here so each such module lists it in
# SOURCES beside NO_MAIN rather than keeping a copy of its own.
set(MAGNETA_GPU_TEST_MAIN "${CMAKE_CURRENT_LIST_DIR}/Support/GpuTestMain.cpp")

add_subdirectory(Core)
add_subdirectory(Engine)
add_subdirectory(EDSL)

# MagnetaPlayer's window-free logic, where the app is built.
if (TARGET magneta-player-model)
    add_subdirectory(Player)
endif ()
