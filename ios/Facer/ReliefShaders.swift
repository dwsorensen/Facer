extension ReliefRenderer {
    static let source = #"""
#include <metal_stdlib>
using namespace metal;

struct Uniforms {
    float4 ux, uy;
    float2 size; int2 grid;
    float near, far, limit, time;
    float dt, wave, scanning, pulse;
    float2 pulseOrigin; int from, to;
    float4 touch;
    float4 map;
    float contour, lift, pitch, row;
    int fresh, reset, cycles, pad;
};

constant float ORIGIN = 0.35f;
constant float3 INK = float3(0.075f, 0.094f, 0.110f);
constexpr sampler bilinear(filter::linear, address::clamp_to_edge);

// ------------------------------------------------------------------ depth frame -> clean depth

inline bool usable(float d, constant Uniforms& u) { return d > 0.05f && d < u.limit; }

/// Fills pinholes, averages neighbours on the same surface, and follows the last frame where the
/// surface hardly moved. Out: depth - ORIGIN, and how much of the neighbourhood had data.
kernel void relief_clean(texture2d<float, access::read> raw [[texture(0)]],
                         texture2d<float, access::read> last [[texture(1)]],
                         texture2d<float, access::write> out [[texture(2)]],
                         constant Uniforms& u [[buffer(0)]], uint2 g [[thread_position_in_grid]]) {
    int2 p = int2(g), top = int2(raw.get_width(), raw.get_height()) - 1;
    float z = raw.read(g).r;
    bool ok = usable(z, u);
    if (!ok) {
        float s = 0, n = 0;
        for (int j = -2; j <= 2; j++) for (int i = -2; i <= 2; i++) {
            float q = raw.read(uint2(clamp(p + int2(i, j), int2(0), top))).r;
            if (usable(q, u)) { s += q; n += 1; }
        }
        if (n >= 13) { z = s / n; ok = true; }
    }
    float sum = 0, weight = 0, have = 0, all = 0;
    for (int j = -3; j <= 3; j++) for (int i = -3; i <= 3; i++) {
        float q = raw.read(uint2(clamp(p + int2(i, j), int2(0), top))).r;
        float g2 = exp(-float(i * i + j * j) * 0.16f);
        all += g2;
        if (!usable(q, u)) continue;
        have += g2;
        if (!ok) continue;
        float e = (q - z) / 0.009f, k = g2 * exp(-e * e);
        sum += q * k; weight += k;
    }
    float v = ok ? sum / max(weight, 1e-4f) - ORIGIN : u.limit - ORIGIN, m = have / all;
    if (!u.fresh) {
        float2 b = last.read(g).xy;
        if (ok && b.y > 0.5f) v = mix(b.x, v, mix(0.35f, 1.0f, smoothstep(0.002f, 0.008f, abs(b.x - v))));
        m = mix(b.y, m, 0.6f);
    }
    out.write(float4(v, m, 0, 1), g);
}

/// Wider smoothing (the same 5 x 5 kernel, spread out) for the looks that draw depth as steps or
/// lines, where a millimetre of noise shows.
kernel void relief_soften(texture2d<float, access::read> in [[texture(0)]],
                          texture2d<float, access::write> out [[texture(1)]],
                          constant int& spread [[buffer(0)]], uint2 g [[thread_position_in_grid]]) {
    int2 p = int2(g), top = int2(in.get_width(), in.get_height()) - 1;
    float2 c = in.read(g).xy;
    float sum = 0, weight = 0, m = 0, all = 0;
    for (int j = -2; j <= 2; j++) for (int i = -2; i <= 2; i++) {
        float2 q = in.read(uint2(clamp(p + int2(i, j) * spread, int2(0), top))).xy;
        float k = exp(-float(i * i + j * j) * 0.32f), e = (q.x - c.x) / 0.007f;
        m += q.y * k; all += k;
        k *= q.y * exp(-e * e);
        sum += q.x * k; weight += k;
    }
    out.write(float4(weight > 1e-3f ? sum / weight : c.x, spread > 2 ? c.y : mix(c.y, m / all, 0.5f), 0, 1), g);
}

// ------------------------------------------------------------------ helpers

inline float2 place(float2 p, constant Uniforms& u) {        // screen point -> buffer 0...1
    float3 q = float3(p / u.size, 1.0f);
    return float2(dot(u.ux.xyz, q), dot(u.uy.xyz, q));
}
inline float2 depthAt(texture2d<float> D, float2 p, constant Uniforms& u) { return D.sample(bilinear, place(p, u)).xy; }
/// 0 = nothing there, 1 = as close as the scale goes. Between `far` and the depth limit it stays
/// low but visible: that depth is still scanned.
inline float height(float2 q, constant Uniforms& u) {
    float z = q.x + ORIGIN;
    float h = z < u.far ? 0.07f + 0.93f * clamp((u.far - z) / (u.far - u.near), 0.0f, 1.0f)
                        : 0.07f * clamp((u.limit - z) / (u.limit - u.far), 0.0f, 1.0f);
    return h * smoothstep(0.25f, 0.75f, q.y);
}
inline float3 normalAt(texture2d<float> D, float2 p, float e, constant Uniforms& u) {
    float dx = depthAt(D, p + float2(e, 0), u).x - depthAt(D, p - float2(e, 0), u).x;
    float dy = depthAt(D, p + float2(0, e), u).x - depthAt(D, p - float2(0, e), u).x;
    return normalize(float3(dx, -dy, 0.00083f * 2.0f * e));
}
inline float3 backdrop(float2 p, constant Uniforms& u) {
    float v = length((p - u.size * float2(0.5f, 0.39f)) / (u.size * float2(1.08f, 0.735f)));
    return mix(float3(0.50f, 0.555f, 0.595f), float3(0.355f, 0.405f, 0.445f), smoothstep(0.0f, 1.0f, v));
}
/// Has the change of look reached this height yet? It starts at the nose and runs backwards.
inline float swept(float h, float2 p, constant Uniforms& u) {
    return h + 0.12f * (1 - p.y / u.size.y) - (mix(1.25f, -0.25f, u.wave) + 0.05f * sin(p.x * 0.03f + u.time * 2));
}

// ------------------------------------------------------------------ pins

/// Per pin: height, light, shade, unused. Heights follow the depth like a damped spring, so the
/// picture runs at the display's rate between 30 Hz camera frames.
kernel void relief_spring(texture2d<float> D [[texture(0)]], constant Uniforms& u [[buffer(0)]],
                          device float4* pins [[buffer(1)]], uint2 g [[thread_position_in_grid]]) {
    int i = int(g.y) * u.grid.x + int(g.x);
    float2 b = float2((float(g.x) - 1 + 0.5f * float(g.y & 1)) * u.pitch, (float(g.y) - 0.5f) * u.row);
    float2 at = min(b, u.size - 12);            // pins below the edge stand up into view
    float h = height(depthAt(D, at, u), u);
    float light = 1;
    if (h > 0.02f) {
        float3 n = normalize(normalAt(D, at, 3, u) + normalAt(D, at, 6, u));
        light = mix(1.0f, 0.30f + max(dot(n, normalize(float3(-0.62f, 0.5f, 0.6f))), 0.0f), smoothstep(0.03f, 0.2f, h));
    }
    float shade = smoothstep(0.0f, 0.16f, height(depthAt(D, at + float2(-15, -13), u), u) - h) * 0.45f;
    if (u.touch.z > 0) {                       // a finger presses them in
        float r = length(b - u.touch.xy) / 52;
        h *= 1 - u.touch.z * exp(-r * r * r);
    }
    if (u.pulse >= 0) {                        // a ripple from the shutter when a scan starts
        float r = (length(b - u.pulseOrigin) - u.pulse * 1150) / 46;
        h += 0.34f * exp(-r * r) * exp(-u.pulse * 1.6f);
    }
    float4 to = float4(h, light, shade, 0);
    float4 k = 1 - exp(-u.dt * float4(20, 14, 14, 1));
    pins[i] = u.reset ? to : mix(pins[i], to, k);
}

struct PinOut {
    float4 position [[position]];
    float2 local;                              // from the pin's foot, points
    float2 rise [[flat]];
    float4 pin [[flat]];                       // height, light, shade, radius
};

vertex PinOut relief_pin_vertex(uint v [[vertex_id]], uint i [[instance_id]],
                                constant Uniforms& u [[buffer(0)]], device const float4* pins [[buffer(1)]]) {
    int y = int(i) / u.grid.x, x = int(i) - y * u.grid.x;
    float2 b = float2((float(x) - 1 + 0.5f * float(y & 1)) * u.pitch, (float(y) - 0.5f) * u.row);
    float4 s = pins[i];
    float h = clamp(s.x, 0.0f, 1.3f);
    PinOut o;
    o.rise = float2((b.x - u.size.x * 0.5f) * 0.06f * (u.lift / 46), -u.lift) * h * h;
    float r = 2.0f + 0.95f * min(h, 1.0f);
    o.pin = float4(h, s.y, s.z, r);
    bool there = u.wave >= 1 || (u.to == 0 ? swept(h, b, u) >= 0 : swept(h, b, u) < 0);
    float2 lo = min(float2(0), o.rise) - r - 1, hi = max(float2(0), o.rise) + r + 1;
    o.local = float2(v & 1 ? hi.x : lo.x, v & 2 ? hi.y : lo.y);
    float2 p = (b + o.local) / u.size * 2 - 1;
    o.position = there ? float4(p.x, -p.y, 0, 1) : float4(2, 2, 0, 1);
    return o;
}

inline float3 ground(float3 c, float2 p, constant Uniforms& u) {   // darker under the controls
    float g = smoothstep(u.size.y - 330, u.size.y, p.y);
    c = mix(c, INK * 1.6f, g * 0.72f);
    return mix(c, INK * 1.6f, 0.55f * u.scanning * (1 - smoothstep(0.0f, 170.0f, p.y)));
}

fragment float4 relief_pin_fragment(PinOut in [[stage_in]], constant Uniforms& u [[buffer(0)]]) {
    float h = min(in.pin.x, 1.0f), r = in.pin.w, px = fwidth(in.local.x);
    float2 d = in.local - in.rise;
    float l = length(d);
    float3 c; float a;
    if (l < r) {
        float3 n = float3(d.x, -d.y, sqrt(r * r - l * l)) / r;
        float k = max(dot(n, normalize(float3(-0.5f, 0.65f, 0.6f))), 0.0f);
        float3 metal = mix(float3(0.36f, 0.415f, 0.455f), float3(1.0f, 1.0f, 0.985f), smoothstep(0.0f, 0.7f, h)) * in.pin.y;
        c = metal * (0.50f + 0.66f * k) * (1 - in.pin.z) + pow(k, 24.0f) * 0.18f * h * in.pin.y;
        a = clamp((r - l) / px, 0.0f, 1.0f);
    } else {                                   // the rod
        float len = length(in.rise);
        if (len < 0.8f) discard_fragment();
        float t = clamp(dot(in.local, in.rise) / (len * len), 0.0f, 1.0f);
        float w = length(in.local - in.rise * t);
        a = t < 1 ? clamp((1.3f - w) / px + 0.5f, 0.0f, 1.0f) : 0;
        if (a <= 0) discard_fragment();
        c = mix(float3(0.13f, 0.16f, 0.19f), float3(0.36f, 0.40f, 0.43f), t * t) * (1 - 0.35f * w);
    }
    // while a scan runs, what isn't scanned yet stays in the background
    c = mix(c, c * float3(0.60f, 0.64f, 0.68f), u.scanning);
    return float4(ground(c, in.position.xy * px, u) * a, a);
}

// ------------------------------------------------------------------ full-screen looks

struct ScreenOut { float4 position [[position]]; float2 p; };
vertex ScreenOut relief_screen(uint v [[vertex_id]], constant Uniforms& u [[buffer(0)]]) {
    float2 q = float2((v << 1) & 2, v & 2);
    return { float4(q.x * 2 - 1, 1 - q.y * 2, 0, 1), q * u.size };
}

inline float3 plaster(texture2d<float> D, float2 p, constant Uniforms& u) {
    float3 b = backdrop(p, u);
    float2 q = depthAt(D, p, u);
    float m = smoothstep(0.42f, 0.6f, q.y);
    if (m <= 0) return b;
    float3 n = normalize(normalAt(D, p, 2.4f, u) + normalAt(D, p, 5, u));
    float k = max(dot(n, normalize(float3(-0.55f, 0.62f, 0.62f))), 0.0f), h = height(q, u);
    float hollow = 0;
    for (int i = 0; i < 8; i++) {
        float a = float(i) * 0.785f;
        hollow += clamp((height(depthAt(D, p + float2(cos(a), sin(a)) * 13, u), u) - h) * 7, 0.0f, 0.5f);
    }
    float3 c = float3(0.86f, 0.865f, 0.86f) * (0.17f + 0.95f * k + 0.18f * max(dot(n, normalize(float3(0.9f, 0.1f, 0.3f))), 0.0f)) * (1 - 1.1f * hollow / 8);
    return mix(b, mix(b, pow(max(c, 0.0f), float3(0.8f)), smoothstep(0.0f, 0.42f, h)), m);
}

inline float3 layers(texture2d<float> D, float2 p, constant Uniforms& u) {
    const float N = 34;
    float h = height(depthAt(D, p, u), u), q = h * h * N, L = floor(q), f = q - L, shade = 0;
    for (int i = 1; i <= 7; i++) {             // each sheet's shadow on the ones below, light from top left
        float o = height(depthAt(D, p + float2(-0.62f, -0.78f) * float(i) * 1.7f, u), u);
        shade += clamp(floor(o * o * N) - L, 0.0f, 2.0f) * (1 - float(i) / 8);
    }
    float3 c = L < 1 ? backdrop(p, u) : mix(float3(0.37f, 0.43f, 0.48f), float3(0.985f, 0.985f, 0.97f), smoothstep(-0.05f, 1.0f, L / N));
    float px = fwidth(q);
    if (L >= 1 && px <= 1.2f) c += (1 - smoothstep(0.0f, px * 1.3f, f)) * 0.10f;
    return c * (1 - 0.62f * (1 - exp(-shade * 0.42f)));
}

inline float3 chart(texture2d<float> D, texture2d<float> P, float2 p, constant Uniforms& u) {
    float2 q = depthAt(D, p, u);
    float z = q.x + ORIGIN, level = z * 1000 / u.contour, px = fwidth(level);
    float x = clamp((u.limit - z) / max(u.limit - 0.20f, 0.05f), 0.0f, 1.0f);
    float3 c = P.sample(bilinear, float2(x, 0.5f / 3)).rgb;
    if (u.map.w > 0 && px < 0.7f) {
        float n = round(level), line = 1 - smoothstep(0.5f, 1.5f, abs(level - n) / max(px, 1e-4f));
        bool major = fmod(n, 5.0f) < 0.5f;
        float at = u.cycles ? (fmod(n, 16.0f) + 0.5f) / 256 : x;
        c = mix(c, P.sample(bilinear, float2(at, major ? 2.5f / 3 : 1.5f / 3)).rgb, line);
    }
    return mix(u.map.rgb, c, smoothstep(0.42f, 0.6f, q.y));
}

inline float3 draw(int look, texture2d<float> D, texture2d<float> P, float2 p, constant Uniforms& u) {
    switch (look) {
        case 1: return layers(D, p, u);
        case 2: return plaster(D, p, u);
        case 3: return chart(D, P, p, u);
        default: return backdrop(p, u) * 0.62f;           // the board behind the pins
    }
}

fragment float4 relief_backdrop(ScreenOut in [[stage_in]], constant Uniforms& u [[buffer(0)]],
                                texture2d<float> D [[texture(0)]], texture2d<float> P [[texture(1)]]) {
    float2 p = in.p;
    float3 c;
    if (u.wave >= 1) {
        c = draw(u.to, D, P, p, u);
    } else {
        float k = swept(height(depthAt(D, p, u), u), p, u);
        float3 a = draw(u.from, D, P, p, u), b = draw(u.to, D, P, p, u);
        c = (k >= 0 ? b : a) + 0.45f * exp(-k * k * 484);  // a bright edge runs ahead of it
    }
    if (u.to != 0) c = mix(c, c * float3(0.50f, 0.54f, 0.58f), u.scanning);
    float r = fract(sin(dot(in.position.xy, float2(12.9898f, 78.233f))) * 43758.5453f);
    return float4(ground(c, p, u) + (r - 0.5f) / 255, 1);
}

// ------------------------------------------------------------------ the model so far

inline float3 linearise(float3 c) { return pow(c, float3(2.2f)); }

/// The fusion's preview pixels (FusionShaders.shade: clay, blue where seen only a few times) ->
/// brightness, how well seen, and where there is a surface.
kernel void relief_bake(device const uint* in [[buffer(1)]], texture2d<float, access::write> out [[texture(0)]],
                        uint2 g [[thread_position_in_grid]]) {
    uint v = in[g.y * out.get_width() + g.x];
    if ((v & 0xFFFFFFu) == 0) { out.write(float4(0), g); return; }
    float3 c = linearise(float3(v & 255u, (v >> 8) & 255u, (v >> 16) & 255u) / 255.0f);
    float q = c.r / max(c.b, 1e-4f);
    float seen = clamp((q - 0.25f) / (0.55f + 0.25f * q), 0.0f, 1.0f);
    float light = clamp(c.r / (0.25f + 0.55f * seen), 0.0f, 1.0f);
    out.write(float4(light, seen, 1, 1), g);
}

/// Smooth (cubic B-spline) upsampling: the preview has half the depth's resolution.
inline float4 cubic(texture2d<float> T, float2 uv) {
    float2 size = float2(T.get_width(), T.get_height()), x = uv * size - 0.5f, f = fract(x);
    x -= f;
    float2 w0 = (1 - f) * (1 - f) * (1 - f) / 6, w1 = (4 - 6 * f * f + 3 * f * f * f) / 6, w3 = f * f * f / 6;
    float2 w2 = 1 - w0 - w1 - w3, s0 = w0 + w1, s1 = w2 + w3;
    float2 a = (x - 0.5f + w1 / s0) / size, b = (x + 1.5f + w3 / s1) / size;
    return (T.sample(bilinear, a) * s0.x + T.sample(bilinear, float2(b.x, a.y)) * s1.x) * s0.y
         + (T.sample(bilinear, float2(a.x, b.y)) * s0.x + T.sample(bilinear, b) * s1.x) * s1.y;
}

fragment float4 relief_clay(ScreenOut in [[stage_in]], constant Uniforms& u [[buffer(0)]], texture2d<float> M [[texture(0)]]) {
    float4 m = cubic(M, place(in.p, u));
    if (m.a < 0.3f) discard_fragment();
    float light = m.r / m.a, seen = m.g / m.a;
    float3 c = float3(0.93f, 0.925f, 0.905f) * (0.16f + 0.84f * pow(light, 0.72f));
    // seen only a few times: still see-through
    float a = smoothstep(0.42f, 0.62f, m.a) * mix(0.35f, 1.0f, smoothstep(0.0f, 0.6f, seen)) * u.scanning;
    return float4(ground(c, in.p, u) * a, a);
}
"""#
}
