magneta_add_test_executable(EngineTests
        SOURCES
        ContextFilesTests.cpp
        LevelMeterTests.cpp
        MagentaEngineTests.cpp
        ModelFilesTests.cpp
        NullEngineTests.cpp
        ParametersTests.cpp
        TARGETS magneta-engine magneta-backends magneta-audio)
