add_executable(cynkp-tests-vulkan
    main.cpp
    test_vk_parity.cpp
    test_vk_quality_modes.cpp
)

target_link_libraries(cynkp-tests-vulkan PRIVATE cynkp::train cynkp::vk doctest::doctest)
cynkp_configure_target(cynkp-tests-vulkan)
add_test(NAME cynkp-tests-vulkan COMMAND cynkp-tests-vulkan)
