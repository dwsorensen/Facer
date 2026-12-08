// Metal compute kernels for on-device fusion. Each one is a line-by-line port of a numba kernel
// in python/headscan (filters.py, tsdf.py, icp.py, mesh.py), which stays the reference: if you
// change one, change the other and re-run `FacerFuse` against reconstruct.py.
//
// The source is compiled at run time (MTLDevice.makeLibrary(source:)), so the same file serves
// the iOS app and the macOS command-line tool without a bundled .metallib.

enum FusionShaders {
    static let source = #"""
#include <metal_stdlib>
using namespace metal;

struct Intr { float fx; float fy; float cx; float cy; int w; int h; int p0; int p1; };
struct Pose { float4 r0; float4 r1; float4 r2; };           // rows of [R | t]
struct VolP { float4 origin_voxel; int4 dims; float4 trunc_maxw_wobs_wfree; };
struct PrepP { float zmin; float zmax; float rel_jump; int radius; };
struct IcpP { float dist_thr; float cos_thr; float huber; int n; float4 pivot; };

inline float3 xform(constant Pose& p, float3 v) {
    return float3(dot(p.r0.xyz, v) + p.r0.w, dot(p.r1.xyz, v) + p.r1.w, dot(p.r2.xyz, v) + p.r2.w);
}
inline float3 rot(constant Pose& p, float3 v) {
    return float3(dot(p.r0.xyz, v), dot(p.r1.xyz, v), dot(p.r2.xyz, v));
}

// ---------------------------------------------------------------- depth preparation (pipeline.prepare_depth)

kernel void undistort(device const float* raw [[buffer(0)]], device const int* remap [[buffer(1)]],
                      device float* out [[buffer(2)]], constant int& n [[buffer(3)]],
                      uint gid [[thread_position_in_grid]]) {
    if (gid >= (uint)n) return;
    int s = remap[gid];
    out[gid] = s >= 0 ? raw[s] : 0.0f;
}

inline float in_range(float d, constant PrepP& p) { return (d < p.zmin || d > p.zmax) ? 0.0f : d; }

kernel void edge_mask(device const float* raw [[buffer(0)]], device uchar* edge [[buffer(1)]],
                      constant PrepP& p [[buffer(2)]], constant int2& size [[buffer(3)]],
                      uint2 g [[thread_position_in_grid]]) {
    int w = size.x, h = size.y, u = g.x, v = g.y;
    if (u >= w || v >= h) return;
    float d = in_range(raw[v * w + u], p);
    uchar e = 0;
    if (d > 0.0f) {
        for (int dv = -1; dv <= 1; dv++) for (int du = -1; du <= 1; du++) {
            int vv = v + dv, uu = u + du;
            if (vv < 0 || vv >= h || uu < 0 || uu >= w) continue;
            float dn = in_range(raw[vv * w + uu], p);
            if (dn > 0.0f && fabs(dn - d) > p.rel_jump * d) e = 1;
        }
    }
    edge[v * w + u] = e;
}

// track: cleaned depth (0 = none). fuse: same, but returns beyond zmax become -zmax (free space).
kernel void invalidate(device const float* raw [[buffer(0)]], device const uchar* edge [[buffer(1)]],
                       device float* track [[buffer(2)]], device float* fuse [[buffer(3)]],
                       constant PrepP& p [[buffer(4)]], constant int2& size [[buffer(5)]],
                       uint2 g [[thread_position_in_grid]]) {
    int w = size.x, h = size.y, u = g.x, v = g.y;
    if (u >= w || v >= h) return;
    float r = raw[v * w + u];
    float d = in_range(r, p);
    if (d > 0.0f) {
        for (int dv = -p.radius; dv <= p.radius; dv++) for (int du = -p.radius; du <= p.radius; du++) {
            int vv = v + dv, uu = u + du;
            if (vv >= 0 && vv < h && uu >= 0 && uu < w && edge[vv * w + uu]) d = 0.0f;
        }
    }
    track[v * w + u] = d;
    fuse[v * w + u] = r > p.zmax ? -p.zmax : d;
}

// ---------------------------------------------------------------- tracking pyramid (filters.py)

kernel void bilateral(device const float* in [[buffer(0)]], device float* out [[buffer(1)]],
                      constant int2& size [[buffer(2)]], uint2 g [[thread_position_in_grid]]) {
    const int R = 2;
    const float inv_s2 = 1.0f / (2.0f * 1.5f * 1.5f);
    const float inv_r2 = 1.0f / (2.0f * 0.006f * 0.006f);
    int w = size.x, h = size.y, u = g.x, v = g.y;
    if (u >= w || v >= h) return;
    float d0 = in[v * w + u];
    if (d0 <= 0.0f) { out[v * w + u] = 0.0f; return; }
    float acc = 0.0f, wsum = 0.0f;
    for (int dv = -R; dv <= R; dv++) {
        int vv = v + dv;
        if (vv < 0 || vv >= h) continue;
        for (int du = -R; du <= R; du++) {
            int uu = u + du;
            if (uu < 0 || uu >= w) continue;
            float d = in[vv * w + uu];
            if (d <= 0.0f) continue;
            float dd = d - d0;
            float wt = exp(-float(du * du + dv * dv) * inv_s2 - dd * dd * inv_r2);
            acc += wt * d;
            wsum += wt;
        }
    }
    out[v * w + u] = acc / wsum;
}

kernel void downsample(device const float* in [[buffer(0)]], device float* out [[buffer(1)]],
                       constant int2& size_in [[buffer(2)]], constant float& max_jump [[buffer(3)]],
                       uint2 g [[thread_position_in_grid]]) {
    int w = size_in.x, w2 = size_in.x / 2, h2 = size_in.y / 2, u = g.x, v = g.y;
    if (u >= w2 || v >= h2) return;
    float ref = 0.0f, acc = 0.0f;
    int n = 0;
    for (int dv = 0; dv < 2; dv++) for (int du = 0; du < 2; du++) {
        float d = in[(2 * v + dv) * w + 2 * u + du];
        if (d <= 0.0f) continue;
        if (n == 0) ref = d;
        if (fabs(d - ref) < max_jump) { acc += d; n++; }
    }
    out[v * w2 + u] = n > 0 ? acc / float(n) : 0.0f;
}

inline float3 backproject(float d, int u, int v, constant Intr& k) {
    return float3((float(u) - k.cx) / k.fx * d, (float(v) - k.cy) / k.fy * d, d);
}

kernel void vertex_normal(device const float* D [[buffer(0)]], device float4* V [[buffer(1)]],
                          device float4* N [[buffer(2)]], constant Intr& k [[buffer(3)]],
                          constant float& max_jump [[buffer(4)]], uint2 g [[thread_position_in_grid]]) {
    int w = k.w, h = k.h, u = g.x, v = g.y;
    if (u >= w || v >= h) return;
    int i = v * w + u;
    float d = D[i];
    V[i] = d > 0.0f ? float4(backproject(d, u, v, k), 1.0f) : float4(0.0f);
    N[i] = float4(0.0f);
    if (d <= 0.0f || u < 1 || v < 1 || u >= w - 1 || v >= h - 1) return;
    float dl = D[i - 1], dr = D[i + 1], du = D[i - w], dd = D[i + w];
    if (dl <= 0.0f || dr <= 0.0f || du <= 0.0f || dd <= 0.0f) return;
    if (fabs(dl - d) > max_jump || fabs(dr - d) > max_jump || fabs(du - d) > max_jump || fabs(dd - d) > max_jump) return;
    float3 a = backproject(dr, u + 1, v, k) - backproject(dl, u - 1, v, k);
    float3 b = backproject(dd, u, v + 1, k) - backproject(du, u, v - 1, k);
    float3 n = cross(a, b);
    float nn = length(n);
    if (nn <= 0.0f) return;
    n /= nn;
    if (dot(n, backproject(d, u, v, k)) > 0.0f) n = -n;   // face the camera
    N[i] = float4(n, 0.0f);
}

// ---------------------------------------------------------------- TSDF volume (tsdf.py)
// Layout: index (i, j, k) -> (i * ny + j) * nz + k, i.e. numpy C order of tsdf[i, j, k].
// One thread per (k, j) column, looping over i, so neighbouring threads touch neighbouring memory.

kernel void integrate(device float* tsdf [[buffer(0)]], device float* wgt [[buffer(1)]],
                      device const float* depth [[buffer(2)]], constant Intr& k [[buffer(3)]],
                      constant Pose& cw [[buffer(4)]], constant VolP& vp [[buffer(5)]],
                      uint2 g [[thread_position_in_grid]]) {
    int nx = vp.dims.x, ny = vp.dims.y, nz = vp.dims.z;
    int kk = g.x, j = g.y;
    if (kk >= nz || j >= ny) return;
    float vs = vp.origin_voxel.w;
    float3 o = vp.origin_voxel.xyz;
    float trunc = vp.trunc_maxw_wobs_wfree.x, wmax = vp.trunc_maxw_wobs_wfree.y;
    float wobs = vp.trunc_maxw_wobs_wfree.z, wfree = vp.trunc_maxw_wobs_wfree.w;
    float py = o.y + (float(j) + 0.5f) * vs;
    float pz = o.z + (float(kk) + 0.5f) * vs;
    float3 base = float3(cw.r0.y * py + cw.r0.z * pz + cw.r0.w,
                         cw.r1.y * py + cw.r1.z * pz + cw.r1.w,
                         cw.r2.y * py + cw.r2.z * pz + cw.r2.w);
    float3 colx = float3(cw.r0.x, cw.r1.x, cw.r2.x);
    for (int i = 0; i < nx; i++) {
        float px = o.x + (float(i) + 0.5f) * vs;
        float3 c = base + colx * px;
        if (c.z <= 0.05f) continue;
        float uf = k.fx * c.x / c.z + k.cx;
        float vf = k.fy * c.y / c.z + k.cy;
        int u = int(uf + 0.5f);
        int v = int(vf + 0.5f);
        if (u < 0 || u >= k.w || v < 0 || v >= k.h) continue;
        float d = depth[v * k.w + u];
        if (d == 0.0f) continue;
        uint idx = (uint(i) * uint(ny) + uint(j)) * uint(nz) + uint(kk);
        if (d < 0.0f) {                       // free space out to -d
            if (c.z < -d) {
                float W = wgt[idx];
                tsdf[idx] = (tsdf[idx] * W + wfree) / (W + wfree);
                wgt[idx] = min(W + wfree, wmax);
            }
            continue;
        }
        float ax = (float(u) - k.cx) / k.fx, ay = (float(v) - k.cy) / k.fy;
        float lam = sqrt(1.0f + ax * ax + ay * ay);
        float sdf = (d - c.z) * lam;
        if (sdf < -trunc) continue;
        float val = sdf / trunc;
        float wt = wobs;
        if (val > 1.0f) { val = 1.0f; wt = wfree; }
        float W = wgt[idx];
        tsdf[idx] = (tsdf[idx] * W + val * wt) / (W + wt);
        wgt[idx] = min(W + wt, wmax);
    }
}

inline float vol_at(device const float* vol, int x, int y, int z, int ny, int nz) {
    return vol[(uint(x) * uint(ny) + uint(y)) * uint(nz) + uint(z)];
}

// Trilinear sample at continuous voxel coordinates (centres at integers); 1 outside.
inline float trilinear(device const float* vol, float3 gp, int3 dims) {
    if (gp.x < 0.0f || gp.y < 0.0f || gp.z < 0.0f ||
        gp.x >= float(dims.x - 1) || gp.y >= float(dims.y - 1) || gp.z >= float(dims.z - 1)) return 1.0f;
    int x0 = int(gp.x), y0 = int(gp.y), z0 = int(gp.z);
    float fx = gp.x - float(x0), fy = gp.y - float(y0), fz = gp.z - float(z0);
    int ny = dims.y, nz = dims.z;
    float c00 = vol_at(vol, x0, y0, z0, ny, nz) * (1 - fx) + vol_at(vol, x0 + 1, y0, z0, ny, nz) * fx;
    float c10 = vol_at(vol, x0, y0 + 1, z0, ny, nz) * (1 - fx) + vol_at(vol, x0 + 1, y0 + 1, z0, ny, nz) * fx;
    float c01 = vol_at(vol, x0, y0, z0 + 1, ny, nz) * (1 - fx) + vol_at(vol, x0 + 1, y0, z0 + 1, ny, nz) * fx;
    float c11 = vol_at(vol, x0, y0 + 1, z0 + 1, ny, nz) * (1 - fx) + vol_at(vol, x0 + 1, y0 + 1, z0 + 1, ny, nz) * fx;
    float c0 = c00 * (1 - fy) + c10 * fy;
    float c1 = c01 * (1 - fy) + c11 * fy;
    return c0 * (1 - fz) + c1 * fz;
}

kernel void raycast(device const float* tsdf [[buffer(0)]], device const float* wgt [[buffer(1)]],
                    device float4* V [[buffer(2)]], device float4* N [[buffer(3)]],
                    constant Intr& k [[buffer(4)]], constant Pose& wc [[buffer(5)]],
                    constant VolP& vp [[buffer(6)]], constant float2& zrange [[buffer(7)]],
                    uint2 g [[thread_position_in_grid]]) {
    int u = g.x, v = g.y;
    if (u >= k.w || v >= k.h) return;
    int3 dims = vp.dims.xyz;
    float vs = vp.origin_voxel.w;
    float3 o = vp.origin_voxel.xyz;
    float trunc = vp.trunc_maxw_wobs_wfree.x;
    float3 dir = rot(wc, float3((float(u) - k.cx) / k.fx, (float(v) - k.cy) / k.fy, 1.0f));
    float3 t = float3(wc.r0.w, wc.r1.w, wc.r2.w);
    float ray_len = length(dir);
    float zz = zrange.x, prev_f = 1.0f, prev_z = zz;
    float4 outV = float4(0.0f), outN = float4(0.0f);
    while (zz < zrange.y) {
        float3 gp = (t + dir * zz - o) / vs - 0.5f;
        float f = trilinear(tsdf, gp, dims);
        if (f < 0.0f && prev_f > 0.0f) {
            if (trilinear(wgt, gp, dims) <= 0.0f) break;
            float zs = prev_z - prev_f * (zz - prev_z) / (f - prev_f);
            float3 p = t + dir * zs;
            float3 q = (p - o) / vs - 0.5f;
            float3 ng = float3(trilinear(tsdf, q + float3(1, 0, 0), dims) - trilinear(tsdf, q - float3(1, 0, 0), dims),
                               trilinear(tsdf, q + float3(0, 1, 0), dims) - trilinear(tsdf, q - float3(0, 1, 0), dims),
                               trilinear(tsdf, q + float3(0, 0, 1), dims) - trilinear(tsdf, q - float3(0, 0, 1), dims));
            float nn = length(ng);
            if (nn > 0.0f) { outV = float4(p, 1.0f); outN = float4(ng / nn, 0.0f); }
            break;
        }
        if (f < 0.0f) break;          // started behind a surface: no front-facing hit
        prev_f = f;
        prev_z = zz;
        zz += max(f * trunc * 0.8f, vs * 0.5f) / ray_len;
    }
    V[v * k.w + u] = outV;
    N[v * k.w + u] = outN;
}

// ---------------------------------------------------------------- ICP sums (icp.py _accumulate)
// Per pixel: pair, weight, Jacobian; then a threadgroup tree reduction of 29 sums
// (21 upper-triangle of J J^T, 6 of J r, sum r^2, count). The CPU adds the partials in double.

#define TG 128
kernel void icp_accumulate(device const float4* Vc [[buffer(0)]], device const float4* Nc [[buffer(1)]],
                           device const float4* Vm [[buffer(2)]], device const float4* Nm [[buffer(3)]],
                           constant Pose& T [[buffer(4)]], constant Pose& model_cw [[buffer(5)]],
                           constant Intr& k [[buffer(6)]], constant IcpP& ip [[buffer(7)]],
                           device float* partial [[buffer(8)]],
                           uint gid [[thread_position_in_grid]], uint lid [[thread_position_in_threadgroup]],
                           uint tg [[threadgroup_position_in_grid]]) {
    threadgroup float sh[29 * TG];
    float vals[29];
    for (int c = 0; c < 29; c++) vals[c] = 0.0f;
    if (gid < uint(ip.n)) {
        float4 vc = Vc[gid], nc = Nc[gid];
        bool ok = vc.z > 0.0f && !(nc.x == 0.0f && nc.y == 0.0f && nc.z == 0.0f);
        float3 p = float3(0.0f), nw = float3(0.0f), mp = float3(0.0f), mn = float3(0.0f);
        if (ok) {
            p = xform(T, vc.xyz);
            nw = rot(T, nc.xyz);
            float3 c = xform(model_cw, p);
            ok = c.z > 0.05f;
            if (ok) {
                int uu = int(k.fx * c.x / c.z + k.cx + 0.5f);
                int vv = int(k.fy * c.y / c.z + k.cy + 0.5f);
                ok = uu >= 0 && uu < k.w && vv >= 0 && vv < k.h;
                if (ok) {
                    mp = Vm[vv * k.w + uu].xyz;
                    mn = Nm[vv * k.w + uu].xyz;
                    ok = !(mn.x == 0.0f && mn.y == 0.0f && mn.z == 0.0f);
                }
            }
        }
        if (ok) {
            float3 e = p - mp;
            ok = dot(e, e) <= ip.dist_thr * ip.dist_thr && dot(nw, mn) >= ip.cos_thr;
            if (ok) {
                float r = dot(e, mn);
                float ar = fabs(r);
                float wt = ar <= ip.huber ? 1.0f : ip.huber / ar;
                float3 a = p - ip.pivot.xyz;
                float J[6] = { a.y * mn.z - a.z * mn.y, a.z * mn.x - a.x * mn.z, a.x * mn.y - a.y * mn.x,
                               mn.x, mn.y, mn.z };
                int c = 0;
                for (int i = 0; i < 6; i++) for (int j = i; j < 6; j++) vals[c++] = wt * J[i] * J[j];
                for (int i = 0; i < 6; i++) vals[21 + i] = wt * J[i] * r;
                vals[27] = r * r;
                vals[28] = 1.0f;
            }
        }
    }
    for (int c = 0; c < 29; c++) sh[c * TG + lid] = vals[c];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = TG / 2; s > 0; s >>= 1) {
        if (lid < s) for (int c = 0; c < 29; c++) sh[c * TG + lid] += sh[c * TG + lid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lid == 0) for (int c = 0; c < 29; c++) partial[tg * 29 + c] = sh[c * TG];
}

// ---------------------------------------------------------------- closed field (mesh.closed_field)

kernel void closed_init(device const float* tsdf [[buffer(0)]], device const float* wgt [[buffer(1)]],
                        device float* F [[buffer(2)]], constant float& min_w [[buffer(3)]],
                        constant uint& n [[buffer(4)]], uint gid [[thread_position_in_grid]]) {
    if (gid >= n) return;
    F[gid] = wgt[gid] >= min_w ? tsdf[gid] : -1.0f;
}

// 1-D Gaussian along one axis with scipy's 'reflect' boundary (d c b a | a b c d | d c b a).
kernel void blur_axis(device const float* in [[buffer(0)]], device float* out [[buffer(1)]],
                      constant int4& dims_axis [[buffer(2)]], constant float* taps [[buffer(3)]],
                      constant int& radius [[buffer(4)]], uint3 g [[thread_position_in_grid]]) {
    int nx = dims_axis.x, ny = dims_axis.y, nz = dims_axis.z, axis = dims_axis.w;
    int z = g.x, y = g.y, x = g.z;
    if (x >= nx || y >= ny || z >= nz) return;
    int3 p = int3(x, y, z);
    int n = axis == 0 ? nx : (axis == 1 ? ny : nz);
    int c = p[axis];
    float acc = 0.0f;
    for (int t = -radius; t <= radius; t++) {
        int q = c + t;
        if (q < 0) q = -q - 1;
        if (q >= n) q = 2 * n - q - 1;
        int3 pp = p;
        pp[axis] = q;
        acc += taps[t + radius] * in[(uint(pp.x) * uint(ny) + uint(pp.y)) * uint(nz) + uint(pp.z)];
    }
    out[(uint(x) * uint(ny) + uint(y)) * uint(nz) + uint(z)] = acc;
}

kernel void blend_cut(device const float* F [[buffer(0)]], device const float* Fb [[buffer(1)]],
                      device const float* wgt [[buffer(2)]], device float* out [[buffer(3)]],
                      constant VolP& vp [[buffer(4)]], constant float4& up_cut [[buffer(5)]],
                      constant float& keep [[buffer(6)]], uint3 g [[thread_position_in_grid]]) {
    // keep = 1: blurred only where data is thin (mesh.py); keep = 0: blurred everywhere
    int nx = vp.dims.x, ny = vp.dims.y, nz = vp.dims.z;
    int z = g.x, y = g.y, x = g.z;
    if (x >= nx || y >= ny || z >= nz) return;
    uint i = (uint(x) * uint(ny) + uint(y)) * uint(nz) + uint(z);
    float conf = clamp(wgt[i] / 4.0f, 0.0f, 1.0f) * keep;
    float f = conf * F[i] + (1.0f - conf) * Fb[i];
    float3 ctr = vp.origin_voxel.xyz + (float3(x, y, z) + 0.5f) * vp.origin_voxel.w;
    float h = dot(ctr, up_cut.xyz);
    out[i] = max(f, (up_cut.w - h) / vp.trunc_maxw_wobs_wfree.x);
}

// ---------------------------------------------------------------- app extras

kernel void clear_volume(device float* tsdf [[buffer(0)]], device float* wgt [[buffer(1)]],
                         constant uint& n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    tsdf[i] = 1.0f;
    wgt[i] = 0.0f;
}

// Live preview: clay shading with a headlight, plus a soft blue tint where the surface has been
// seen only a few times (so the operator can see what still needs covering). Output sRGB RGBA.
kernel void shade(device const float4* V [[buffer(0)]], device const float4* N [[buffer(1)]],
                  device const float* wgt [[buffer(2)]], device uint* out [[buffer(3)]],
                  constant Intr& k [[buffer(4)]], constant VolP& vp [[buffer(5)]],
                  constant float4& cam [[buffer(6)]], uint2 g [[thread_position_in_grid]]) {
    int u = g.x, v = g.y;
    if (u >= k.w || v >= k.h) return;
    uint i = v * k.w + u;
    float4 p = V[i];
    if (p.w == 0.0f) { out[i] = 0xFF000000u; return; }
    float3 n = N[i].xyz;
    float3 d = normalize(p.xyz - cam.xyz);
    float lam = max(0.0f, -dot(n, d));
    float3 gp = (p.xyz - vp.origin_voxel.xyz) / vp.origin_voxel.w - 0.5f;
    float w = trilinear(wgt, gp, vp.dims.xyz);
    float seen = clamp((w - 1.0f) / 10.0f, 0.0f, 1.0f);
    float3 clay = float3(0.80f, 0.78f, 0.75f);
    float3 fresh = float3(0.25f, 0.55f, 1.00f);
    float3 base = mix(fresh, clay, seen);
    float3 c = base * (0.10f + 0.90f * lam) + 0.18f * pow(lam, 30.0f);
    c = pow(clamp(c, 0.0f, 1.0f), float3(1.0f / 2.2f));
    uint r = uint(c.x * 255.0f + 0.5f), gg = uint(c.y * 255.0f + 0.5f), b = uint(c.z * 255.0f + 0.5f);
    out[i] = r | (gg << 8) | (b << 16) | 0xFF000000u;
}
"""#
}
