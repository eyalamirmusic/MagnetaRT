include(CPM)

# Fetched after eacp, which brings Miro and ea_data_structures along — CPM keys
# on the package name, so MakeASound finds both already populated rather than
# adding a second copy of either under a different tag.
#
# Overridden with a local checkout the same way as eacp:
#
#   cmake -B build -DCPM_MakeASound_SOURCE=$HOME/Code/MakeASound
CPMAddPackage(
        NAME MakeASound
        GITHUB_REPOSITORY eyalamirmusic/makeasound
        GIT_TAG develop)
