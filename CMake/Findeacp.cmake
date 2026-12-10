include(CPM)

# WebView off: it is the one eacp module whose build shells out to npm/Vite, and
# the player draws its window with eacp's own widget tier. Graphics stays on —
# eacp-ui, the window and the widgets live behind EACP_BUILD_GRAPHICS, and the
# GPU stack behind it is where the models move once they are rewritten in
# eacp's shader DSL.
#
# eacp's own tests and examples default to off already, since it only enables
# them when it is the top-level project and here it never is.
CPMAddPackage(
        NAME eacp
        GITHUB_REPOSITORY eyalamirmusic/eacp
        GIT_TAG develop
        OPTIONS
        "EACP_BUILD_WEBVIEW OFF")

# eacp appends its own CMake/ to CMAKE_MODULE_PATH inside its directory scope,
# which a parent project never inherits. Re-append it here so eacp's helper
# modules stay reachable by name from this project's CMakeLists.
list(APPEND CMAKE_MODULE_PATH "${eacp_SOURCE_DIR}/CMake")

# develop rather than main, as in the other eacp apps: main trails it. The fetch
# is the default and the configuration every ordinary build uses — nothing here
# points at a checkout on the machine.
#
# A local checkout is for changing eacp itself alongside a change here that
# needs it, as a deliberate override for that session:
#
#   cmake -B build -DCPM_eacp_SOURCE=$HOME/Code/eacp
#
# Use $HOME, not ~ — CMake does not expand a tilde, and the shell will not
# expand one inside quotes, so the path silently resolves to nothing. A local
# tree also brings whatever is uncommitted in it into this build.
