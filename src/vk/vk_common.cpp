// Copyright (c) 2026 CyNKP Contributors
// SPDX-License-Identifier: MIT

#include "vk_common.hpp"

#include "dilate_mv_spv.hpp"
#include "kpn_extract_features_spv.hpp"
#include "pyr_convert_spv.hpp"
#include "pyr_down2x_spv.hpp"
#include "pyr_level0_spv.hpp"
#include "temporal_reproject_spv.hpp"

namespace cynkp::vk::detail {

Status createFrontKernels(const cynnl::vk::VkContext& ctx, FrontKernels& out) {
    struct Item {
        ComputeKernel* dst;
        std::span<const uint32_t> spv;
        const char* entry;
        uint32_t buffers;
        uint32_t pcBytes;
    };
    const std::array<Item, 6> items = {{
        {&out.dilateMv,        shaders::getDilateMvSpv(),          "mainDilateMv",            4u,  sizeof(DilateMvPC)},
        {&out.pyrConvert,      shaders::getPyrConvertSpv(),        "mainPyramidConvert",      3u,  sizeof(PyramidPC)},
        {&out.pyrLevel0,       shaders::getPyrLevel0Spv(),         "mainPyramidLevel0Stats",  3u,  sizeof(PyramidPC)},
        {&out.pyrDown2x,       shaders::getPyrDown2xSpv(),         "mainPyramidDownsample2x", 3u,  sizeof(PyramidPC)},
        {&out.reproject,       shaders::getTemporalReprojectSpv(), "mainTemporalReproject",   14u, sizeof(ReprojectPC)},
        {&out.extractFeatures, shaders::getKpnExtractFeaturesSpv(), "mainExtractFeatures",    17u, sizeof(KpnFilterPC)},
    }};
    for (const Item& it : items) {
        auto res = makeKernel(ctx, it.spv, it.entry, it.buffers, it.pcBytes);
        if (!res.ok()) return res.status();
        *it.dst = std::move(res.value());
    }
    return Status::success();
}

void recordPyramids(Recorder& rec, FrontKernels& k, const PyramidDims& d,
                    std::span<const PyramidChannel> channels, BufferSlice dummy) {
    // `tmp` holds the converted Karis YCoCg so that level 0 never reads the buffer it writes.
    for (const PyramidChannel& c : channels) {
        rec.dispatch(k.pyrConvert, std::array<BufferSlice, 3>{c.input, c.tmp, dummy},
                     PyramidPC{d.inW, d.inH, d.inW, d.inH}, divUp(d.inW, 8u), divUp(d.inH, 8u));
    }
    rec.barrier();
    for (const PyramidChannel& c : channels) {
        rec.dispatch(k.pyrLevel0, std::array<BufferSlice, 3>{c.tmp, c.lvl0Center, c.lvl0Stats},
                     PyramidPC{d.inW, d.inH, d.inW, d.inH}, divUp(d.inW, 8u), divUp(d.inH, 8u));
    }
    rec.barrier();
    for (const PyramidChannel& c : channels) {
        rec.dispatch(k.pyrDown2x, std::array<BufferSlice, 3>{c.lvl0Stats, c.lvl1Stats, dummy},
                     PyramidPC{d.inW, d.inH, d.pyr1W, d.pyr1H}, divUp(d.pyr1W, 8u), divUp(d.pyr1H, 8u));
    }
    rec.barrier();
    for (const PyramidChannel& c : channels) {
        rec.dispatch(k.pyrDown2x, std::array<BufferSlice, 3>{c.lvl1Stats, c.lvl2Stats, dummy},
                     PyramidPC{d.pyr1W, d.pyr1H, d.pyr2W, d.pyr2H}, divUp(d.pyr2W, 8u), divUp(d.pyr2H, 8u));
    }
}

void recordPyramid(Recorder& rec, FrontKernels& k, const PyramidDims& d,
                   BufferSlice input, BufferSlice tmp,
                   BufferSlice lvl0Center, BufferSlice lvl0Stats,
                   BufferSlice lvl1Stats, BufferSlice lvl2Stats,
                   BufferSlice dummy) {
    const PyramidChannel c{input, tmp, lvl0Center, lvl0Stats, lvl1Stats, lvl2Stats};
    recordPyramids(rec, k, d, std::span<const PyramidChannel>(&c, 1u), dummy);
}

} // namespace cynkp::vk::detail
