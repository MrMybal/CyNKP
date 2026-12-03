// Copyright (c) 2026 CyNKP Contributors
// SPDX-License-Identifier: MIT

#include "cynkp/core/synthetic_scene.hpp"
#include "cynkp/core/math.hpp"

#include <algorithm>
#include <cmath>

namespace cynkp {

FrameInputs SyntheticFrame::asFrameInputs(bool resetHistory) const noexcept {
    FrameInputs fi{};
    fi.inputWidth = inputWidth;
    fi.inputHeight = inputHeight;
    fi.frameIndex = frameIndex;
    fi.jitterPixels = jitterPixels;
    fi.resetHistory = resetHistory;
    fi.colorHdr = colorHdr;
    fi.diffuseDemod = diffuseDemod;
    fi.specularDemod = specularDemod;
    fi.depth = depth;
    fi.normalRough = normalRough;
    fi.motionVectors = motionVectors;
    fi.reactiveMask = reactiveMask;
    fi.diffuseAlbedoOut = diffuseAlbedoOut;
    fi.specularAlbedoOut = specularAlbedoOut;
    fi.emissiveOut = emissiveOut;
    fi.camera = camera;
    fi.prevCamera = prevCamera;
    fi.hasCameraMatrices = true;
    return fi;
}

namespace {

constexpr float kPi = 3.14159265358979323846f;

struct SceneState {
    Vec3 camEye;
    Vec3 camTarget;
    Vec3 moverCenter; // Moving foreground sphere creating true disocclusions
    Vec3 mirrorCenter;
    Vec3 matteCenter;
};

SceneState evalSceneState(uint32_t frameIdx) noexcept {
    const float t = static_cast<float>(frameIdx) * 0.14f;
    SceneState s{};
    // Smooth camera pan + subtle vertical drift
    s.camEye    = {0.42f * std::sin(t * 0.65f), 0.18f + 0.08f * std::cos(t * 0.5f), 3.65f - 0.12f * std::sin(t * 0.4f)};
    s.camTarget = {0.0f, -0.05f, -0.4f};
    // Moving foreground occluder sweeping across checkerboard wall & behind-spheres
    s.moverCenter  = {-0.85f + 1.70f * (0.5f + 0.5f * std::sin(t * 1.15f - 0.8f)), -0.10f + 0.18f * std::cos(t * 1.15f), 0.65f};
    // Glossy/mirror sphere on the right
    s.mirrorCenter = {0.82f, -0.18f, -0.35f};
    // Matte sphere on the left
    s.matteCenter  = {-0.80f, -0.22f, -0.45f};
    return s;
}

CameraInfo makeCameraFromState(const SceneState& st, float aspect) noexcept {
    CameraInfo cam{};
    cam.position = st.camEye;
    cam.fovYRad  = 0.78539816f; // 45 deg
    cam.aspect   = aspect;
    cam.nearZ    = 0.1f;
    cam.farZ     = 100.0f;
    cam.forward  = normalize(st.camTarget - st.camEye);
    cam.right    = normalize(cross(cam.forward, Vec3{0.0f, 1.0f, 0.0f}));
    cam.up       = cross(cam.right, cam.forward);
    cam.viewProj = makeLookAtViewProj(cam.position, st.camTarget, Vec3{0.0f, 1.0f, 0.0f},
                                      cam.fovYRad, cam.aspect, cam.nearZ, cam.farZ);
    return cam;
}

struct HitInfo {
    bool hit = false;
    float t = 1e30f;
    Vec3 pos{};
    Vec3 normal{0.0f, 0.0f, 1.0f};
    Vec3 diffuseAlbedo{0.5f};
    Vec3 specularAlbedo{0.04f};
    Vec3 emissive{0.0f};
    float roughness = 0.8f;
    int32_t objId = -1; // 0=floor, 1=backwall, 2=leftwall, 3=rightwall, 4=ceiling, 5=light, 6=mover, 7=mirror, 8=matte
};

bool intersectSphere(Vec3 ro, Vec3 rd, Vec3 center, float radius, float& tOut) noexcept {
    const Vec3 oc = ro - center;
    const float b = dot(oc, rd);
    const float c = dot(oc, oc) - radius * radius;
    const float disc = b * b - c;
    if (disc < 0.0f) return false;
    const float sq = std::sqrt(disc);
    float t = -b - sq;
    if (t < 1e-4f) t = -b + sq;
    if (t < 1e-4f) return false;
    tOut = t;
    return true;
}

HitInfo traceScene(Vec3 ro, Vec3 rd, const SceneState& st) noexcept {
    HitInfo h{};

    // 1. Floor y = -0.80 (high-frequency warm/cool tile checkerboard)
    if (std::fabs(rd.y) > 1e-6f) {
        const float t = (-0.80f - ro.y) / rd.y;
        if (t > 1e-4f && t < h.t) {
            const Vec3 p = ro + rd * t;
            if (std::fabs(p.x) <= 2.6f && p.z >= -2.5f && p.z <= 4.5f) {
                h.hit = true;
                h.t = t;
                h.pos = p;
                h.normal = {0.0f, 1.0f, 0.0f};
                const int cx = static_cast<int>(std::floor(p.x * 4.5f));
                const int cz = static_cast<int>(std::floor(p.z * 4.5f));
                const bool chk = ((cx + cz) & 1) != 0;
                h.diffuseAlbedo = chk ? Vec3{0.78f, 0.75f, 0.70f} : Vec3{0.18f, 0.21f, 0.26f};
                h.specularAlbedo = {0.06f, 0.06f, 0.06f};
                h.emissive = {0.0f, 0.0f, 0.0f};
                h.roughness = 0.55f;
                h.objId = 0;
            }
        }
    }

    // 2. Back wall z = -1.95 (high-frequency crisp checkerboard for albedo demodulation test!)
    if (std::fabs(rd.z) > 1e-6f) {
        const float t = (-1.95f - ro.z) / rd.z;
        if (t > 1e-4f && t < h.t) {
            const Vec3 p = ro + rd * t;
            if (std::fabs(p.x) <= 2.6f && p.y >= -0.80f && p.y <= 1.85f) {
                h.hit = true;
                h.t = t;
                h.pos = p;
                h.normal = {0.0f, 0.0f, 1.0f};
                const int cx = static_cast<int>(std::floor(p.x * 7.0f));
                const int cy = static_cast<int>(std::floor(p.y * 7.0f));
                const bool chk = ((cx + cy) & 1) != 0;
                h.diffuseAlbedo = chk ? Vec3{0.88f, 0.86f, 0.82f} : Vec3{0.10f, 0.14f, 0.22f};
                h.specularAlbedo = {0.04f, 0.04f, 0.04f};
                h.emissive = {0.0f, 0.0f, 0.0f};
                h.roughness = 0.80f;
                h.objId = 1;
            }
        }
    }

    // 3. Left wall x = -2.25 (warm coral)
    if (std::fabs(rd.x) > 1e-6f) {
        const float t = (-2.25f - ro.x) / rd.x;
        if (t > 1e-4f && t < h.t) {
            const Vec3 p = ro + rd * t;
            if (p.z >= -1.95f && p.z <= 4.5f && p.y >= -0.80f && p.y <= 1.85f) {
                h.hit = true;
                h.t = t;
                h.pos = p;
                h.normal = {1.0f, 0.0f, 0.0f};
                h.diffuseAlbedo = {0.78f, 0.22f, 0.18f};
                h.specularAlbedo = {0.04f, 0.04f, 0.04f};
                h.emissive = {0.0f, 0.0f, 0.0f};
                h.roughness = 0.85f;
                h.objId = 2;
            }
        }
    }

    // 4. Right wall x = +2.25 (cool teal)
    if (std::fabs(rd.x) > 1e-6f) {
        const float t = (2.25f - ro.x) / rd.x;
        if (t > 1e-4f && t < h.t) {
            const Vec3 p = ro + rd * t;
            if (p.z >= -1.95f && p.z <= 4.5f && p.y >= -0.80f && p.y <= 1.85f) {
                h.hit = true;
                h.t = t;
                h.pos = p;
                h.normal = {-1.0f, 0.0f, 0.0f};
                h.diffuseAlbedo = {0.16f, 0.62f, 0.72f};
                h.specularAlbedo = {0.04f, 0.04f, 0.04f};
                h.emissive = {0.0f, 0.0f, 0.0f};
                h.roughness = 0.85f;
                h.objId = 3;
            }
        }
    }

    // 5. Ceiling y = 1.65 + rectangular emissive area light
    if (std::fabs(rd.y) > 1e-6f) {
        const float t = (1.65f - ro.y) / rd.y;
        if (t > 1e-4f && t < h.t) {
            const Vec3 p = ro + rd * t;
            if (std::fabs(p.x) <= 2.25f && p.z >= -1.95f && p.z <= 4.5f) {
                h.hit = true;
                h.t = t;
                h.pos = p;
                h.normal = {0.0f, -1.0f, 0.0f};
                const bool onLight = (std::fabs(p.x) <= 0.75f && p.z >= -0.95f && p.z <= 0.45f);
                h.diffuseAlbedo = onLight ? Vec3{0.05f} : Vec3{0.68f, 0.68f, 0.70f};
                h.specularAlbedo = {0.03f, 0.03f, 0.03f};
                h.emissive = onLight ? Vec3{5.5f, 5.1f, 4.4f} : Vec3{0.0f};
                h.roughness = 0.90f;
                h.objId = onLight ? 5 : 4;
            }
        }
    }

    // 6. Moving foreground occluder sphere (amber-orange satin)
    {
        float ts = 0.0f;
        if (intersectSphere(ro, rd, st.moverCenter, 0.36f, ts) && ts < h.t) {
            h.hit = true;
            h.t = ts;
            h.pos = ro + rd * ts;
            h.normal = normalize(h.pos - st.moverCenter);
            const float stripe = (std::sin((h.pos.y - st.moverCenter.y) * 28.0f) > 0.0f) ? 1.0f : 0.45f;
            h.diffuseAlbedo = Vec3{0.85f, 0.42f, 0.14f} * stripe;
            h.specularAlbedo = {0.14f, 0.14f, 0.14f};
            h.emissive = {0.0f};
            h.roughness = 0.35f;
            h.objId = 6;
        }
    }

    // 7. Glossy / mirror sphere (low roughness, sharp reflections + hit distance!)
    {
        float ts = 0.0f;
        if (intersectSphere(ro, rd, st.mirrorCenter, 0.52f, ts) && ts < h.t) {
            h.hit = true;
            h.t = ts;
            h.pos = ro + rd * ts;
            h.normal = normalize(h.pos - st.mirrorCenter);
            h.diffuseAlbedo = {0.08f, 0.09f, 0.11f};
            h.specularAlbedo = {0.90f, 0.92f, 0.95f};
            h.emissive = {0.0f};
            h.roughness = 0.07f;
            h.objId = 7;
        }
    }

    // 8. Matte textured sphere on the left
    {
        float ts = 0.0f;
        if (intersectSphere(ro, rd, st.matteCenter, 0.48f, ts) && ts < h.t) {
            h.hit = true;
            h.t = ts;
            h.pos = ro + rd * ts;
            h.normal = normalize(h.pos - st.matteCenter);
            const float u = std::atan2(h.normal.z, h.normal.x);
            const float v = std::acos(std::clamp(h.normal.y, -1.0f, 1.0f));
            const bool pat = ((static_cast<int>(std::floor(u * 6.0f)) + static_cast<int>(std::floor(v * 6.0f))) & 1) != 0;
            h.diffuseAlbedo = pat ? Vec3{0.25f, 0.68f, 0.38f} : Vec3{0.12f, 0.35f, 0.22f};
            h.specularAlbedo = {0.08f, 0.08f, 0.08f};
            h.emissive = {0.0f};
            h.roughness = 0.72f;
            h.objId = 8;
        }
    }

    return h;
}

Vec3 skyColor(Vec3 rd) noexcept {
    const float t = std::clamp(0.5f * (rd.y + 1.0f), 0.0f, 1.0f);
    return lerp(Vec3{0.10f, 0.12f, 0.18f}, Vec3{0.35f, 0.55f, 0.85f}, t);
}

void buildOrthonormalBasis(Vec3 n, Vec3& t, Vec3& b) noexcept {
    const Vec3 up = (std::fabs(n.y) < 0.95f) ? Vec3{0.0f, 1.0f, 0.0f} : Vec3{1.0f, 0.0f, 0.0f};
    t = normalize(cross(up, n));
    b = cross(n, t);
}

Vec3 sampleCosineHemisphere(Vec3 n, float u1, float u2) noexcept {
    const float r = std::sqrt(std::max(0.0f, u1));
    const float phi = 2.0f * kPi * u2;
    const float x = r * std::cos(phi);
    const float y = r * std::sin(phi);
    const float z = std::sqrt(std::max(0.0f, 1.0f - u1));
    Vec3 t, b;
    buildOrthonormalBasis(n, t, b);
    return normalize(t * x + b * y + n * z);
}

Vec3 sampleGlossyCone(Vec3 refl, float roughness, float u1, float u2) noexcept {
    const float alpha = std::max(0.01f, roughness * roughness);
    const float cosTheta = std::pow(std::max(1e-5f, 1.0f - u1), 1.0f / (1.0f / (alpha * alpha + 1e-4f) + 1.0f));
    const float sinTheta = std::sqrt(std::max(0.0f, 1.0f - cosTheta * cosTheta));
    const float phi = 2.0f * kPi * u2;
    Vec3 t, b;
    buildOrthonormalBasis(refl, t, b);
    return normalize(t * (sinTheta * std::cos(phi)) + b * (sinTheta * std::sin(phi)) + refl * cosTheta);
}

// Evaluate direct light + 1-bounce indirect for a primary hit point (returns demodulated diffuse & specular)
void shadeHitMonteCarlo(const HitInfo& hit, Vec3 viewDir, const SceneState& st,
                        uint32_t spp, cynnl::Rng& rng,
                        Vec3& outDiffDemod, Vec3& outSpecDemod, float& outHitDist) noexcept {
    if (!hit.hit) {
        outDiffDemod = skyColor(viewDir * -1.0f);
        outSpecDemod = {0.0f};
        outHitDist = 0.0f;
        return;
    }

    const Vec3 lightMin{-0.75f, 1.63f, -0.95f};
    const Vec3 lightMax{ 0.75f, 1.63f,  0.45f};
    const Vec3 lightEmission{5.5f, 5.1f, 4.4f};
    const float lightArea = (lightMax.x - lightMin.x) * (lightMax.z - lightMin.z);

    Vec3 sumDiff{0.0f};
    Vec3 sumSpec{0.0f};
    float sumHitDist = 0.0f;

    const Vec3 reflPerfect = normalize(viewDir * -1.0f - hit.normal * (2.0f * dot(viewDir * -1.0f, hit.normal)));

    for (uint32_t s = 0u; s < spp; ++s) {
        // 1. Direct area light sampling (soft shadows!)
        const float lu = rng.nextUniform01();
        const float lv = rng.nextUniform01();
        const Vec3 lp{
            lightMin.x + lu * (lightMax.x - lightMin.x),
            lightMin.y,
            lightMin.z + lv * (lightMax.z - lightMin.z)
        };
        const Vec3 toL = lp - hit.pos;
        const float dist2 = std::max(dot(toL, toL), 1e-4f);
        const float dist = std::sqrt(dist2);
        const Vec3 lDir = toL / dist;

        const float ndotl = std::max(0.0f, dot(hit.normal, lDir));
        const float lcos  = std::max(0.0f, -lDir.y); // Light normal is (0, -1, 0)

        Vec3 directDiff{0.0f};
        Vec3 directSpec{0.0f};

        if (ndotl > 0.0f && lcos > 0.0f && hit.objId != 5) {
            const HitInfo sh = traceScene(hit.pos + hit.normal * 2e-3f, lDir, st);
            const bool unoccluded = (!sh.hit || sh.objId == 5 || sh.t >= dist - 2e-2f);
            if (unoccluded) {
                const float geom = (ndotl * lcos * lightArea) / (dist2 * kPi);
                directDiff = lightEmission * geom;

                // GGX-like Blinn-Phong specular highlight from area light
                const Vec3 halfV = normalize(lDir + viewDir);
                const float ndoth = std::max(0.0f, dot(hit.normal, halfV));
                const float rough2 = std::max(0.015f, hit.roughness * hit.roughness);
                const float shininess = std::clamp(2.0f / (rough2 * rough2) - 2.0f, 4.0f, 512.0f);
                const float specNorm = (shininess + 2.0f) / (8.0f * kPi);
                const float specVal = specNorm * std::pow(ndoth, shininess);
                directSpec = lightEmission * (std::min(specVal, 12.0f) * lcos * lightArea / dist2);
            }
        }

        // 2. 1-bounce Monte Carlo diffuse GI (cosine-weighted hemisphere -> creates genuine 1 SPP PT noise!)
        const Vec3 bounceDir = sampleCosineHemisphere(hit.normal, rng.nextUniform01(), rng.nextUniform01());
        const HitInfo giHit = traceScene(hit.pos + hit.normal * 2e-3f, bounceDir, st);
        Vec3 indirectDiff{0.0f};
        if (giHit.hit) {
            indirectDiff = giHit.emissive * 0.45f;
            // Fast secondary bounce approximation from area light center for realistic color bleeding
            const Vec3 lc{0.0f, 1.62f, -0.25f};
            const Vec3 gl = lc - giHit.pos;
            const float gd2 = std::max(dot(gl, gl), 0.25f);
            const Vec3 gld = gl / std::sqrt(gd2);
            const float gndotl = std::max(0.0f, dot(giHit.normal, gld));
            const Vec3 giIrr = lightEmission * (gndotl * std::max(0.0f, -gld.y) * lightArea / (gd2 * kPi)) + Vec3{0.12f, 0.13f, 0.16f};
            indirectDiff += giHit.diffuseAlbedo * giIrr * 0.85f;
        } else {
            indirectDiff = skyColor(bounceDir) * 0.45f;
        }

        // 3. 1-bounce Monte Carlo glossy reflection (with exact specular hit distance!)
        const Vec3 specDir = sampleGlossyCone(reflPerfect, hit.roughness, rng.nextUniform01(), rng.nextUniform01());
        Vec3 indirectSpec{0.0f};
        float hitDistSample = 0.0f;
        if (dot(specDir, hit.normal) > 0.0f) {
            const HitInfo spHit = traceScene(hit.pos + hit.normal * 2e-3f, specDir, st);
            if (spHit.hit) {
                hitDistSample = spHit.t;
                const Vec3 lc{0.0f, 1.62f, -0.25f};
                const Vec3 sl = lc - spHit.pos;
                const float sd2 = std::max(dot(sl, sl), 0.25f);
                const Vec3 sld = sl / std::sqrt(sd2);
                const float sndotl = std::max(0.0f, dot(spHit.normal, sld));
                const Vec3 spIrr = lightEmission * (sndotl * std::max(0.0f, -sld.y) * lightArea / (sd2 * kPi)) + Vec3{0.15f, 0.16f, 0.20f};
                indirectSpec = spHit.emissive + spHit.diffuseAlbedo * spIrr;
            } else {
                hitDistSample = 20.0f;
                indirectSpec = skyColor(specDir);
            }
        }

        sumDiff += directDiff + indirectDiff;
        sumSpec += directSpec * 0.45f + indirectSpec;
        sumHitDist += hitDistSample;
    }

    const float invSpp = 1.0f / static_cast<float>(std::max(1u, spp));
    outDiffDemod = sumDiff * invSpp;
    outSpecDemod = sumSpec * invSpp;
    outHitDist   = sumHitDist * invSpp;
}

// Fast clean deterministic shading for Mode 1 (UpscaleRaster)
Vec3 shadeHitRasterClean(const HitInfo& hit, Vec3 viewDir, const SceneState& st) noexcept {
    if (!hit.hit) {
        return skyColor(viewDir * -1.0f);
    }
    // 4-tap stratified area light + exact mirror reflection -> crisp raster-like reference
    const Vec3 lightMin{-0.75f, 1.63f, -0.95f};
    const Vec3 lightMax{ 0.75f, 1.63f,  0.45f};
    const Vec3 lightEmission{5.5f, 5.1f, 4.4f};
    const float lightArea = (lightMax.x - lightMin.x) * (lightMax.z - lightMin.z);

    Vec3 diffIrr{0.16f, 0.17f, 0.20f}; // ambient fill
    Vec3 specIrr{0.0f};

    for (int gy = 0; gy < 2; ++gy) {
        for (int gx = 0; gx < 2; ++gx) {
            const float lu = (static_cast<float>(gx) + 0.5f) * 0.5f;
            const float lv = (static_cast<float>(gy) + 0.5f) * 0.5f;
            const Vec3 lp{
                lightMin.x + lu * (lightMax.x - lightMin.x),
                lightMin.y,
                lightMin.z + lv * (lightMax.z - lightMin.z)
            };
            const Vec3 toL = lp - hit.pos;
            const float dist2 = std::max(dot(toL, toL), 1e-4f);
            const float dist = std::sqrt(dist2);
            const Vec3 lDir = toL / dist;
            const float ndotl = std::max(0.0f, dot(hit.normal, lDir));
            const float lcos  = std::max(0.0f, -lDir.y);

            if (ndotl > 0.0f && lcos > 0.0f && hit.objId != 5) {
                const HitInfo sh = traceScene(hit.pos + hit.normal * 2e-3f, lDir, st);
                if (!sh.hit || sh.objId == 5 || sh.t >= dist - 2e-2f) {
                    diffIrr += lightEmission * (0.25f * ndotl * lcos * lightArea / (dist2 * kPi));
                    const Vec3 halfV = normalize(lDir + viewDir);
                    const float ndoth = std::max(0.0f, dot(hit.normal, halfV));
                    const float rough2 = std::max(0.02f, hit.roughness * hit.roughness);
                    const float shin = std::clamp(2.0f / (rough2 * rough2) - 2.0f, 4.0f, 256.0f);
                    specIrr += lightEmission * (0.25f * std::min((shin + 2.0f) / (8.0f * kPi) * std::pow(ndoth, shin), 10.0f) * lcos * lightArea / dist2);
                }
            }
        }
    }

    // Crisp specular reflection on mirror/glossy surfaces
    if (hit.roughness < 0.45f) {
        const Vec3 refl = normalize(viewDir * -1.0f - hit.normal * (2.0f * dot(viewDir * -1.0f, hit.normal)));
        const HitInfo spHit = traceScene(hit.pos + hit.normal * 2e-3f, refl, st);
        if (spHit.hit) {
            const Vec3 lc{0.0f, 1.62f, -0.25f};
            const Vec3 sl = lc - spHit.pos;
            const float sd2 = std::max(dot(sl, sl), 0.25f);
            const Vec3 sld = sl / std::sqrt(sd2);
            const float sndotl = std::max(0.0f, dot(spHit.normal, sld));
            const Vec3 spIrr = lightEmission * (sndotl * std::max(0.0f, -sld.y) * lightArea / (sd2 * kPi)) + Vec3{0.16f, 0.17f, 0.20f};
            specIrr += spHit.emissive + spHit.diffuseAlbedo * spIrr;
        } else {
            specIrr += skyColor(refl);
        }
    }

    return hit.diffuseAlbedo * diffIrr + hit.specularAlbedo * specIrr + hit.emissive;
}

Vec3 computeRayDir(const CameraInfo& cam, Vec2 uv) noexcept {
    const float tanHalf = std::tan(0.5f * cam.fovYRad);
    const float ndcX = uv.x * 2.0f - 1.0f;
    const float ndcY = 1.0f - uv.y * 2.0f;
    return normalize(cam.forward + cam.right * (ndcX * tanHalf * cam.aspect) + cam.up * (ndcY * tanHalf));
}

Vec3 prevWorldPosForHit(const HitInfo& hit, const SceneState& curSt, const SceneState& prevSt) noexcept {
    if (hit.objId == 6) {
        // Translating foreground occluder sphere
        return hit.pos + (prevSt.moverCenter - curSt.moverCenter);
    }
    return hit.pos;
}

} // namespace

std::vector<SyntheticFrame> generateSyntheticSequence(Mode mode, const SyntheticSceneConfig& cfg) {
    std::vector<SyntheticFrame> seq(cfg.numFrames);
    const float aspect = static_cast<float>(cfg.outputWidth) / static_cast<float>(std::max(1u, cfg.outputHeight));
    const bool isPtMode = modeHasSeparateSpecular(mode);

    std::vector<int32_t> prevOutObjId;

    for (uint32_t f = 0u; f < cfg.numFrames; ++f) {
        SyntheticFrame& frame = seq[f];
        frame.inputWidth   = cfg.inputWidth;
        frame.inputHeight  = cfg.inputHeight;
        frame.outputWidth  = cfg.outputWidth;
        frame.outputHeight = cfg.outputHeight;
        frame.frameIndex   = f;
        const uint32_t anim = cfg.startFrame + f; // animation time of this frame
        frame.jitterPixels = haltonJitter2D(anim, cfg.haltonPeriod);

        const SceneState curSt  = evalSceneState(anim);
        const SceneState prevSt = evalSceneState(anim > 0u ? anim - 1u : 0u);
        frame.camera     = makeCameraFromState(curSt, aspect);
        frame.prevCamera = makeCameraFromState(prevSt, aspect);

        const size_t nIn  = static_cast<size_t>(cfg.inputWidth) * cfg.inputHeight;
        const size_t nOut = static_cast<size_t>(cfg.outputWidth) * cfg.outputHeight;

        frame.colorHdr.resize(nIn);
        frame.diffuseDemod.resize(nIn);
        frame.specularDemod.resize(nIn);
        frame.depth.resize(nIn);
        frame.normalRough.resize(nIn);
        frame.motionVectors.resize(nIn);
        frame.reactiveMask.assign(nIn, 0.0f);

        frame.diffuseAlbedoOut.resize(nOut);
        frame.specularAlbedoOut.resize(nOut);
        frame.emissiveOut.resize(nOut);
        if (cfg.generateGt) {
            frame.gtColorHdr.resize(nOut);
            frame.gtDiffuseDemod.resize(nOut);
            frame.gtSpecularDemod.resize(nOut);
        }
        frame.disocclusionMask.assign(nOut, 0.0f);

        // 1. Render input-resolution jittered frame (1 SPP MC for PT modes, clean raster for Mode 1)
        cynnl::parallelFor(cfg.inputHeight, [&](uint32_t yBegin, uint32_t yEnd, uint32_t) {
            for (uint32_t y = yBegin; y < yEnd; ++y) {
                for (uint32_t x = 0u; x < cfg.inputWidth; ++x) {
                    const size_t idx = static_cast<size_t>(y) * cfg.inputWidth + x;
                    const Vec2 uvCenter{
                        (static_cast<float>(x) + 0.5f) / static_cast<float>(cfg.inputWidth),
                        (static_cast<float>(y) + 0.5f) / static_cast<float>(cfg.inputHeight)
                    };
                    const Vec2 uvJit{
                        (static_cast<float>(x) + 0.5f + frame.jitterPixels.x) / static_cast<float>(cfg.inputWidth),
                        (static_cast<float>(y) + 0.5f + frame.jitterPixels.y) / static_cast<float>(cfg.inputHeight)
                    };
                    const Vec3 rd = computeRayDir(frame.camera, uvJit);
                    const HitInfo hit = traceScene(frame.camera.position, rd, curSt);

                    const float viewDepth = hit.hit ? std::max(0.05f, dot(hit.pos - frame.camera.position, frame.camera.forward)) : 100.0f;
                    frame.depth[idx] = viewDepth;
                    frame.normalRough[idx] = Vec4{hit.normal, hit.roughness};

                    // Motion vector (un-jittered UV -> previous un-jittered UV)
                    Vec2 mv{0.0f, 0.0f};
                    if (hit.hit && f > 0u) {
                        const Vec3 prevPos = prevWorldPosForHit(hit, curSt, prevSt);
                        bool validCur = false, validPrev = false;
                        const Vec2 curUnjitUv  = projectWorldToUv(frame.camera.viewProj, hit.pos, validCur);
                        const Vec2 prevUnjitUv = projectWorldToUv(frame.prevCamera.viewProj, prevPos, validPrev);
                        if (validCur && validPrev) {
                            mv = prevUnjitUv - curUnjitUv;
                        }
                    } else if (!hit.hit && f > 0u) {
                        const Vec3 farPos = frame.camera.position + rd * 50.0f;
                        bool validCur = false, validPrev = false;
                        const Vec2 curUv2 = projectWorldToUv(frame.camera.viewProj, farPos, validCur);
                        const Vec2 prvUv2 = projectWorldToUv(frame.prevCamera.viewProj, farPos, validPrev);
                        if (validCur && validPrev) mv = prvUv2 - curUv2;
                    }
                    (void)uvCenter;
                    frame.motionVectors[idx] = mv;
                    frame.reactiveMask[idx] = (hit.objId == 5 || hit.objId == 7) ? 0.35f : 0.0f;

                    if (isPtMode) {
                        const uint64_t pixSeed = cfg.seed ^ (static_cast<uint64_t>(f) * 0x9e3779b97f4a7c15ull) ^
                                                 (static_cast<uint64_t>(idx) * 0xbf58476d1ce4e5b9ull);
                        cynnl::Rng rng(pixSeed);
                        Vec3 diffDemod{}, specDemod{};
                        float hitDist = 0.0f;
                        shadeHitMonteCarlo(hit, rd * -1.0f, curSt, cfg.noisySpp, rng, diffDemod, specDemod, hitDist);
                        frame.diffuseDemod[idx]  = Vec4{diffDemod, 1.0f};
                        frame.specularDemod[idx] = Vec4{specDemod, hitDist};
                        const Vec3 comp = hit.hit
                            ? (hit.diffuseAlbedo * diffDemod + hit.specularAlbedo * specDemod + hit.emissive)
                            : diffDemod;
                        frame.colorHdr[idx] = Vec4{comp, 1.0f};
                    } else {
                        const Vec3 col = shadeHitRasterClean(hit, rd * -1.0f, curSt);
                        frame.colorHdr[idx] = Vec4{col, 1.0f};
                        frame.diffuseDemod[idx] = Vec4{col, 1.0f};
                        frame.specularDemod[idx] = Vec4{0.0f, 0.0f, 0.0f, 0.0f};
                    }
                }
            }
        }, 16u);

        // 2. Render output-resolution crisp Albedo/Emissive, disocclusion mask, and high-quality GT
        std::vector<int32_t> curOutObjId(nOut, -1);

        cynnl::parallelFor(cfg.outputHeight, [&](uint32_t yBegin, uint32_t yEnd, uint32_t) {
            for (uint32_t y = yBegin; y < yEnd; ++y) {
                for (uint32_t x = 0u; x < cfg.outputWidth; ++x) {
                    const size_t idx = static_cast<size_t>(y) * cfg.outputWidth + x;
                    const Vec2 uv{
                        (static_cast<float>(x) + 0.5f) / static_cast<float>(cfg.outputWidth),
                        (static_cast<float>(y) + 0.5f) / static_cast<float>(cfg.outputHeight)
                    };
                    const Vec3 rd = computeRayDir(frame.camera, uv);
                    const HitInfo hit = traceScene(frame.camera.position, rd, curSt);

                    curOutObjId[idx] = hit.objId;
                    frame.diffuseAlbedoOut[idx]  = Vec4{hit.hit ? hit.diffuseAlbedo : Vec3{1.0f}, 1.0f};
                    frame.specularAlbedoOut[idx] = Vec4{hit.hit ? hit.specularAlbedo : Vec3{0.0f}, 1.0f};
                    frame.emissiveOut[idx]       = Vec4{hit.hit ? hit.emissive : Vec3{0.0f}, 1.0f};

                    // Ground-truth disocclusion mask via previous frame object ID comparison
                    if (f > 0u && !prevOutObjId.empty() && hit.hit) {
                        const Vec3 prevPos = prevWorldPosForHit(hit, curSt, prevSt);
                        bool validPrev = false;
                        const Vec2 prevUv = projectWorldToUv(frame.prevCamera.viewProj, prevPos, validPrev);
                        if (!validPrev || prevUv.x < 0.0f || prevUv.x >= 1.0f || prevUv.y < 0.0f || prevUv.y >= 1.0f) {
                            frame.disocclusionMask[idx] = 1.0f;
                        } else {
                            const uint32_t px = std::min(cfg.outputWidth - 1u, static_cast<uint32_t>(prevUv.x * cfg.outputWidth));
                            const uint32_t py = std::min(cfg.outputHeight - 1u, static_cast<uint32_t>(prevUv.y * cfg.outputHeight));
                            if (prevOutObjId[static_cast<size_t>(py) * cfg.outputWidth + px] != hit.objId) {
                                frame.disocclusionMask[idx] = 1.0f;
                            }
                        }
                    }

                    if (!cfg.generateGt) {
                        continue;
                    }

                    if (isPtMode) {
                        const uint64_t gtSeed = (cfg.seed + 999983ull) ^ (static_cast<uint64_t>(f) * 0x517cc1b727220a95ull) ^
                                                (static_cast<uint64_t>(idx) * 0x94d049bb133111ebull);
                        cynnl::Rng rng(gtSeed);
                        Vec3 diffGt{}, specGt{};
                        float hitDistGt = 0.0f;
                        shadeHitMonteCarlo(hit, rd * -1.0f, curSt, cfg.gtSpp, rng, diffGt, specGt, hitDistGt);
                        frame.gtDiffuseDemod[idx]  = Vec4{diffGt, 1.0f};
                        frame.gtSpecularDemod[idx] = Vec4{specGt, hitDistGt};
                        const Vec3 compGt = hit.hit
                            ? (hit.diffuseAlbedo * diffGt + hit.specularAlbedo * specGt + hit.emissive)
                            : diffGt;
                        frame.gtColorHdr[idx] = Vec4{compGt, 1.0f};
                    } else {
                        // Mode 1: 4x4 supersampled anti-aliased Ground Truth at output resolution
                        Vec3 sumCol{0.0f};
                        for (int sy = 0; sy < 4; ++sy) {
                            for (int sx = 0; sx < 4; ++sx) {
                                const Vec2 suv{
                                    (static_cast<float>(x) + (static_cast<float>(sx) + 0.5f) * 0.25f) / static_cast<float>(cfg.outputWidth),
                                    (static_cast<float>(y) + (static_cast<float>(sy) + 0.5f) * 0.25f) / static_cast<float>(cfg.outputHeight)
                                };
                                const Vec3 srd = computeRayDir(frame.camera, suv);
                                const HitInfo sHit = traceScene(frame.camera.position, srd, curSt);
                                sumCol += shadeHitRasterClean(sHit, srd * -1.0f, curSt);
                            }
                        }
                        const Vec3 gtCol = sumCol * (1.0f / 16.0f);
                        frame.gtColorHdr[idx] = Vec4{gtCol, 1.0f};
                        frame.gtDiffuseDemod[idx] = Vec4{gtCol, 1.0f};
                        frame.gtSpecularDemod[idx] = Vec4{0.0f, 0.0f, 0.0f, 0.0f};
                    }
                }
            }
        }, 16u);

        prevOutObjId = std::move(curOutObjId);
    }

    return seq;
}

} // namespace cynkp
