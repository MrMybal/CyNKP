# ---------------------------------------------------------------------------
# cynkp_vk: Vulkan 1.3 + Slang runtime of CyNKP
#
# Shaders are compiled with CyNNL's public cynnl_add_slang_shader() (CyNNL >= 0.3): it resolves
# slangc, adds CyNNL's public Slang modules (import cynnl; / cynnl_coopvec;) to the include path
# and tracks every imported module through slangc -depfile, so no hand-written DEPENDS list.
# ---------------------------------------------------------------------------
if(NOT COMMAND cynnl_add_slang_shader)
    message(FATAL_ERROR "CyNKP: cynnl_add_slang_shader() is not available. CyNKP requires CyNNL >= 0.3 "
                        "(add_subdirectory or find_package(CyNNL 0.3)).")
endif()

set(CYNKP_SHADER_GEN_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated_shaders")

add_library(cynkp_vk STATIC
    session_vk.cpp
    trainer_vk.cpp
    vk_common.cpp
    vk_common.hpp
)
add_library(cynkp::vk ALIAS cynkp_vk)

# cynkp_vk_shader(<name> <source.slang> <entry> <profile> [capabilities...])
#   -> ${CYNKP_SHADER_GEN_DIR}/<name>_spv.hpp, symbol cynkp::vk::shaders::get<Name>Spv()
function(cynkp_vk_shader name source entry profile)
    cynnl_add_slang_shader(
        NAME         ${name}
        SOURCE       "${PROJECT_SOURCE_DIR}/shaders/kernels/${source}"
        ENTRY        ${entry}
        STAGE        compute
        PROFILE      ${profile}
        CAPABILITIES ${ARGN}
        NAMESPACE    "cynkp::vk::shaders"
        INCLUDE_DIRS "${PROJECT_SOURCE_DIR}/shaders/public" "${PROJECT_SOURCE_DIR}/shaders/kernels"
        OUTPUT_DIR   "${CYNKP_SHADER_GEN_DIR}"
        TARGET       cynkp_vk
    )
endfunction()

cynkp_vk_shader(dilate_mv            dilate_mv.slang                  mainDilateMv               spirv_1_5)
cynkp_vk_shader(pyr_convert          feature_pyramid.slang            mainPyramidConvert         spirv_1_5)
cynkp_vk_shader(pyr_level0           feature_pyramid.slang            mainPyramidLevel0Stats     spirv_1_5)
cynkp_vk_shader(pyr_down2x           feature_pyramid.slang            mainPyramidDownsample2x    spirv_1_5)
cynkp_vk_shader(temporal_reproject   temporal_reproject.slang         mainTemporalReproject      spirv_1_5)
cynkp_vk_shader(kpn_analytical       kpn_predict_filter.slang         mainKpnAnalytical          spirv_1_5)
cynkp_vk_shader(kpn_fused_fp16       kpn_predict_filter.slang         mainKpnFusedFp16           spirv_1_5)
cynkp_vk_shader(kpn_fused_dp4a       kpn_predict_filter.slang         mainKpnFusedDp4a           spirv_1_6 sm_6_4)
cynkp_vk_shader(kpn_extract_features kpn_predict_filter.slang         mainExtractFeatures        spirv_1_5)
cynkp_vk_shader(kpn_apply_logits     kpn_predict_filter.slang         mainApplyKpnLogits         spirv_1_5)
cynkp_vk_shader(kpn_fused_coopvec    kpn_predict_filter_coopvec.slang mainKpnFusedCoopVec        spirv_1_6 spvCooperativeVectorNV)
cynkp_vk_shader(atrous_step          atrous_spatial.slang             mainATrousStep             spirv_1_5)
cynkp_vk_shader(remodulate_output    remodulate_output.slang          mainRemodulateAndOutput    spirv_1_5)
cynkp_vk_shader(kpn_train_fwd        kpn_train_grads.slang            mainKpnTrainForward        spirv_1_5)
cynkp_vk_shader(kpn_train_grads      kpn_train_grads.slang            mainKpnTrainOutputGrads    spirv_1_5)

target_include_directories(cynkp_vk
    PUBLIC
        $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)

target_link_libraries(cynkp_vk
    PUBLIC
        cynkp::core
        cynnl::vk
)

set_target_properties(cynkp_vk PROPERTIES
    CYNKP_PUBLIC_SLANG_DIR "${PROJECT_SOURCE_DIR}/shaders/public"
)

cynkp_configure_target(cynkp_vk)
