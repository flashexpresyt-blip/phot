#include <metal_stdlib>
using namespace metal;

// Must match LensUniforms in LensRenderer.swift (20 floats).
struct LensUniforms {
    float outWidth;
    float outHeight;
    float workWidth;
    float workHeight;

    float focusDisparity;   // disparity (0...1) of the plane in focus
    float blurRadius;       // blur radius for background at infinity, fraction of width
    float maxBlurRadius;    // clamp, fraction of width
    float catEye;

    float vignette;
    float glow;
    float chromatic;
    float highlight;

    float colorLook;
    float tapCount;
    float depthValid;
    float pad0;

    float uvScaleX;
    float uvScaleY;
    float uvOffsetX;
    float uvOffsetY;
};

constexpr sampler linearClamp(coord::normalized, address::clamp_to_edge, filter::linear);

static inline float luma(float3 c) {
    return dot(c, float3(0.2126, 0.7152, 0.0722));
}

static inline float2 sourceUV(float2 uv, constant LensUniforms& u) {
    return float2(u.uvOffsetX, u.uvOffsetY) + uv * float2(u.uvScaleX, u.uvScaleY);
}

// Circle-of-confusion radius (fraction of image width) from relative disparity.
// Thin-lens model: CoC ∝ |1 - d / d_focus|, where d is inverse distance.
static inline float blurRadiusAt(texture2d<float, access::sample> depth, float2 suv, constant LensUniforms& u) {
    if (u.depthValid < 0.5) return 0.0;
    float d = depth.sample(linearClamp, suv).r;
    float ds = max(u.focusDisparity, 0.02);
    float k = abs(1.0 - d / ds);
    k = max(k - 0.05, 0.0);              // small dead zone keeps the subject crisp despite depth noise
    return min(u.blurRadius * k, u.maxBlurRadius);
}

static inline float interleavedNoise(float2 p) {
    return fract(52.9829189 * fract(dot(p, float2(0.06711056, 0.00583715))));
}

// "Phot" colour: warm balance, gentle S-curve, careful saturation on skin tones.
static inline float3 photLook(float3 c) {
    c = saturate(c);
    c *= float3(1.025, 1.0, 0.965);
    float3 s = c * c * (3.0 - 2.0 * c);
    c = mix(c, s, 0.22);
    float l = luma(c);
    float3 chroma = c - l;
    float skin = saturate((c.r - c.g) * 4.0) * saturate((c.g - c.b) * 4.0);
    float sat = mix(1.10, 1.02, skin);
    c = l + chroma * sat;
    c = c * 0.985 + 0.012;
    return saturate(c);
}

// Pass 1: downsample the source into the work texture, store CoC radius (work pixels) in alpha.
kernel void prepareKernel(texture2d<float, access::sample> src   [[texture(0)]],
                          texture2d<float, access::sample> depth [[texture(1)]],
                          texture2d<float, access::write>  work  [[texture(2)]],
                          constant LensUniforms& u [[buffer(0)]],
                          uint2 gid [[thread_position_in_grid]])
{
    uint w = work.get_width();
    uint h = work.get_height();
    if (gid.x >= w || gid.y >= h) return;

    float2 size = float2(w, h);
    float2 uv = (float2(gid) + 0.5) / size;
    float2 suv = sourceUV(uv, u);
    float2 q = float2(u.uvScaleX, u.uvScaleY) / size * 0.25;

    float3 c = src.sample(linearClamp, suv + float2(-q.x, -q.y)).rgb
             + src.sample(linearClamp, suv + float2( q.x, -q.y)).rgb
             + src.sample(linearClamp, suv + float2(-q.x,  q.y)).rgb
             + src.sample(linearClamp, suv + float2( q.x,  q.y)).rgb;
    c *= 0.25;

    float radius = blurRadiusAt(depth, suv, u) * size.x;
    work.write(float4(c, radius), gid);
}

// Pass 2: gather-based bokeh with cat's-eye clipping and highlight bloom.
kernel void bokehKernel(texture2d<float, access::sample> work [[texture(0)]],
                        texture2d<float, access::write>  dst  [[texture(1)]],
                        constant LensUniforms& u [[buffer(0)]],
                        uint2 gid [[thread_position_in_grid]])
{
    uint w = dst.get_width();
    uint h = dst.get_height();
    if (gid.x >= w || gid.y >= h) return;

    float2 size = float2(w, h);
    float2 uv = (float2(gid) + 0.5) / size;
    float4 center = work.sample(linearClamp, uv);
    float R = center.a;
    if (R < 0.75) {
        dst.write(float4(center.rgb, R), gid);
        return;
    }

    // Position relative to the frame centre, normalised by the half diagonal.
    float2 fromCenter = float2(gid) + 0.5 - size * 0.5;
    float2 p = fromCenter / length(size * 0.5);

    int taps = int(u.tapCount);
    float rot = interleavedNoise(float2(gid)) * 6.2831853;

    float3 acc = float3(0.0);
    float wsum = 0.0;
    for (int i = 0; i < taps; i++) {
        float fi = float(i) + 0.5;
        float r = sqrt(fi / float(taps));
        float a = fi * 2.39996323 + rot;
        float2 o = float2(cos(a), sin(a)) * r;
        // Mechanical vignetting: intersect the aperture disc with a shifted disc.
        if (length(o - p * u.catEye) > 1.0) continue;

        float2 suv = uv + (o * R) / size;
        float4 s = work.sample(linearClamp, suv);
        float dist = r * R;
        // A sample contributes only if its own blur disc reaches this pixel
        // (prevents sharp subjects from smearing into the background).
        float cover = saturate(s.a - dist + 1.0);
        float wgt = cover * (1.0 + u.highlight * smoothstep(0.72, 1.0, luma(s.rgb)));
        acc += s.rgb * wgt;
        wsum += wgt;
    }
    float3 col = wsum > 0.001 ? acc / wsum : center.rgb;
    dst.write(float4(col, R), gid);
}

// Pass 3: full-resolution composite with lens character and colour.
kernel void compositeKernel(texture2d<float, access::sample> src     [[texture(0)]],
                            texture2d<float, access::sample> depth   [[texture(1)]],
                            texture2d<float, access::sample> blurred [[texture(2)]],
                            texture2d<float, access::write>  dst     [[texture(3)]],
                            constant LensUniforms& u [[buffer(0)]],
                            uint2 gid [[thread_position_in_grid]])
{
    uint w = dst.get_width();
    uint h = dst.get_height();
    if (gid.x >= w || gid.y >= h) return;

    float2 size = float2(w, h);
    float2 uv = (float2(gid) + 0.5) / size;
    float2 fromC = uv - 0.5;

    // Lateral chromatic aberration: red slightly outward, blue slightly inward.
    float3 sharp;
    sharp.r = src.sample(linearClamp, sourceUV(uv + fromC * u.chromatic, u)).r;
    sharp.g = src.sample(linearClamp, sourceUV(uv, u)).g;
    sharp.b = src.sample(linearClamp, sourceUV(uv - fromC * u.chromatic, u)).b;

    float cocPx = blurRadiusAt(depth, sourceUV(uv, u), u) * size.x;
    float4 b = blurred.sample(linearClamp, uv);
    float t = smoothstep(0.6, 2.5, cocPx);
    float3 col = mix(sharp, b.rgb, t);

    // Wide-open glow (spherical aberration) around highlights.
    if (u.glow > 0.001) {
        float rr = 0.004;
        float aspect = size.x / size.y;
        float3 g = float3(0.0);
        for (int k = 0; k < 8; k++) {
            float ang = float(k) * 0.78539816;
            float2 off = float2(cos(ang), sin(ang) * aspect) * rr;
            g += src.sample(linearClamp, sourceUV(uv + off, u)).rgb;
        }
        g *= 0.125;
        float bright = smoothstep(0.55, 1.0, luma(g));
        col += u.glow * 0.6 * max(g - col, 0.0) * bright;
    }

    // Natural vignetting.
    float rad = length(fromC * size) / length(size * 0.5);
    col *= 1.0 - u.vignette * smoothstep(0.25, 1.15, rad) * rad;

    if (u.colorLook > 0.5) {
        col = photLook(col);
    }

    col += (interleavedNoise(float2(gid) + 17.0) - 0.5) / 255.0;
    dst.write(float4(saturate(col), 1.0), gid);
}
