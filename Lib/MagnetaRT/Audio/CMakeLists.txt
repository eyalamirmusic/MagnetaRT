add_library(magneta-audio STATIC)

# MakeASound is PUBLIC: Player hands out its DeviceManager and notifications,
# so MakeASound's types are in our signatures.
target_link_libraries(magneta-audio PUBLIC magneta-engine MakeASound)

target_sources(magneta-audio PRIVATE
        LevelMeter.cpp
        Player.cpp)

magneta_set_default_target_setting(magneta-audio)
magneta_enable_unity_build(magneta-audio)
magneta_add_ide_sources(magneta-audio)
