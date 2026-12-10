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

add_subdirectory(Core)
add_subdirectory(Engine)
