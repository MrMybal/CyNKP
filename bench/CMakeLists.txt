add_executable(cynkp-bench
    bench_main.cpp
)

target_link_libraries(cynkp-bench PRIVATE cynkp::train cynkp::vk)
cynkp_configure_target(cynkp-bench)
