// Metal compute kernels for on-device fusion. Each one is a line-by-line port of a numba kernel
// in python/headscan (filters.py, tsdf.py, icp.py, mesh.py), which stays the reference: if you
// change one, change the other and re-run `FacerFuse` against reconstruct.py.
//
// The source is compiled at run time (MTLDevice.makeLibrary(source:)), so the same file serves
// the iOS app and the macOS command-line tool without a bundled .metallib.

enum FusionShaders {
    // Both renderers provide the view-normal cosine (lam) and coverage (seen).
    // SceneKit converts linear RGB to display colour, the compute kernel does it explicitly.
    static let liveShading = """
    float3 clay = float3(0.80f, 0.78f, 0.75f);
    float3 fresh = float3(0.25f, 0.55f, 1.00f);
    float3 base = mix(fresh, clay, seen);
    float3 liveColor = base * (0.10f + 0.90f * lam) + 0.18f * pow(lam, 30.0f);
    """

    static let source = #"""
#include <metal_stdlib>
using namespace metal;

struct Intr { float fx; float fy; float cx; float cy; int w; int h; int p0; int p1; };
struct Pose { float4 r0; float4 r1; float4 r2; };           // rows of [R | t]
struct VolP { float4 origin_voxel; int4 dims; float4 trunc_maxw_wobs_wfree; };
struct PrepP { float zmin; float zmax; float rel_jump; int radius; };
struct IcpP { float dist_thr; float cos_thr; float huber; int n; float4 pivot; float4 roi; };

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

// Later passes around the head can be offset by several millimetres. Protect a
// well-supported surface from inconsistent samples, including free-space carving.
// Leave empty space and newly observed regions free to accumulate normally.
inline float agreement(float field, float weight, float sample) {
    float stable = smoothstep(20.0f, 44.0f, weight) * (1.0f - smoothstep(0.55f, 0.95f, abs(field)));
    float residual = (sample - field) / 0.22f;
    return mix(1.0f, 1.0f / (1.0f + residual * residual), stable);
}

// Do not let a grazing view or a small pose error erase a previously
// supported surface. Keep empty voxels and newly observed regions responsive.
inline float robustAgreement(float field, float weight, float sample) {
    float stable = smoothstep(6.0f, 18.0f, weight) * (1.0f - smoothstep(0.45f, 0.95f, abs(field)));
    float residual = (sample - field) / 0.32f;
    return mix(1.0f, 1.0f / (1.0f + residual * residual), stable);
}

// Narrow [lo, hi] to where a + b * i >= 0.
inline void clip_range(float a, float b, thread float& lo, thread float& hi) {
    if (fabs(b) < 1e-9f) { if (a < 0.0f) hi = -1.0f; return; }
    float r = -a / b;
    if (b > 0.0f) lo = max(lo, r); else hi = min(hi, r);
}

// One more look at empty space. An empty voxel stays exactly 1, so only its weight changes,
// and once that is full there is nothing to write.
inline void integrate_free(device float* tsdf, device float* wgt, uint idx, float wfree, float wmax, int mode) {
    float W = wgt[idx], t = tsdf[idx];
    if (t == 1.0f) {
        if (W < wmax) wgt[idx] = min(W + wfree, wmax);
        return;
    }
    float wt = wfree;
    if (mode == 2) wt *= robustAgreement(t, W, 1.0f);
    else if (mode) wt *= agreement(t, W, 1.0f);
    tsdf[idx] = (t * W + wt) / (W + wt);
    wgt[idx] = min(W + wt, wmax);
}

// Same result as tsdf.py _integrate, voxel for voxel. For speed it walks only the part of the
// column the camera can see, drops voxels hidden behind the surface after one depth read, and
// works out the incidence angle only within the truncation band.
kernel void integrate(device float* tsdf [[buffer(0)]], device float* wgt [[buffer(1)]],
                      device const float* depth [[buffer(2)]], constant Intr& k [[buffer(3)]],
                      constant Pose& cw [[buffer(4)]], constant VolP& vp [[buffer(5)]],
                      constant float4& fopt [[buffer(6)]], constant float& zfar [[buffer(7)]],
                      uint2 g [[thread_position_in_grid]]) {
    // zfar: no depth sample can touch a voxel beyond this camera z
    // fopt: subpixel (0/1), edge jump (m), angle weighting (0/1), z_ref (m); see tsdf.py _integrate
    int nx = vp.dims.x, ny = vp.dims.y, nz = vp.dims.z;
    bool subpix = fopt.x > 0.5f, anglew = fopt.z > 0.5f;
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
    // camera position of voxel i is c0 + dc * i; one pixel and one voxel of slack, the exact
    // tests below decide
    float3 c0 = base + colx * (o.x + 0.5f * vs), dc = colx * vs;
    float lo = 0.0f, hi = float(nx - 1);
    clip_range(c0.z - 0.049f, dc.z, lo, hi);
    clip_range(zfar + 0.001f - c0.z, -dc.z, lo, hi);
    clip_range(k.fx * c0.x + (k.cx + 2.5f) * c0.z, k.fx * dc.x + (k.cx + 2.5f) * dc.z, lo, hi);
    clip_range(k.fy * c0.y + (k.cy + 2.5f) * c0.z, k.fy * dc.y + (k.cy + 2.5f) * dc.z, lo, hi);
    float mu = float(k.w) + 0.5f - k.cx, mv = float(k.h) + 0.5f - k.cy;
    clip_range(mu * c0.z - k.fx * c0.x, mu * dc.z - k.fx * dc.x, lo, hi);
    clip_range(mv * c0.z - k.fy * c0.y, mv * dc.z - k.fy * dc.y, lo, hi);
    if (hi < lo - 2.0f) return;
    // start on a multiple of 16 so neighbouring threads stay in step (shared cache lines)
    int i0 = max(0, int(min(lo, float(nx))) - 1) & ~15;
    int i1 = min(nx, int(max(hi, -2.0f)) + 3);
    for (int i = i0; i < i1; i++) {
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
            if (c.z < -d) integrate_free(tsdf, wgt, idx, wfree, wmax, vp.dims.w);
            continue;
        }
        // Hidden: interpolating moves d by at most the edge jump, so sdf < -trunc for certain.
        if (c.z > d + fopt.y + trunc) continue;
        float ax = (float(u) - k.cx) / k.fx, ay = (float(v) - k.cy) / k.fy;
        float dzu = 0.0f, dzv = 0.0f;
        bool slope = false;
        if (subpix || anglew) {
            int u0 = int(floor(uf)), v0 = int(floor(vf));
            if (u0 >= 0 && v0 >= 0 && u0 + 1 < k.w && v0 + 1 < k.h) {
                float d00 = depth[v0 * k.w + u0], d10 = depth[v0 * k.w + u0 + 1];
                float d01 = depth[(v0 + 1) * k.w + u0], d11 = depth[(v0 + 1) * k.w + u0 + 1];
                float dlo = min(min(d00, d10), min(d01, d11)), dhi = max(max(d00, d10), max(d01, d11));
                if (dlo > 0.0f) {
                    if (dhi - dlo > fopt.y) continue;   // depth edge: which surface this voxel sees is ambiguous
                    if (subpix) {
                        float fu = uf - float(u0), fv = vf - float(v0);
                        d = (d00 * (1 - fu) + d10 * fu) * (1 - fv) + (d01 * (1 - fu) + d11 * fu) * fv;
                        ax = (uf - k.cx) / k.fx; ay = (vf - k.cy) / k.fy;
                    }
                    slope = anglew;
                    dzu = 0.5f * ((d10 - d00) + (d11 - d01));
                    dzv = 0.5f * ((d01 - d00) + (d11 - d10));
                }
            }
        }
        float lam = sqrt(1.0f + ax * ax + ay * ay);
        float sdf = (d - c.z) * lam;
        if (sdf < -trunc) continue;
        float val = sdf / trunc;
        if (val > 1.0f) { integrate_free(tsdf, wgt, idx, wfree, wmax, vp.dims.w); continue; }
        float wfac = 1.0f;
        if (slope) {
            float3 tu = float3(dzu * ax + d / k.fx, dzu * ay, dzu);
            float3 tv = float3(dzv * ax, dzv * ay + d / k.fy, dzv);
            float3 nn = cross(tu, tv);
            float ln = length(nn);
            if (ln > 0.0f) {
                float cosi = abs(dot(nn, float3(ax, ay, 1.0f))) / (ln * lam);
                wfac = max(cosi, 0.1f);
                if (vp.dims.w == 2) wfac *= max(0.15f, cosi);
            }
            wfac *= clamp((fopt.w / d) * (fopt.w / d), 0.25f, 2.0f);
        }
        float wt = wobs * wfac;
        float W = wgt[idx];
        if (vp.dims.w == 2) wt *= robustAgreement(tsdf[idx], W, val);
        else if (vp.dims.w) wt *= agreement(tsdf[idx], W, val);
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

// Rays march only inside the volume (it reads as empty outside), and cross empty space on one
// voxel read per step instead of the eight a trilinear sample takes.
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
    // where the ray enters and leaves the volume, in voxel coordinates g0 + gd * z
    float3 g0 = (t - o) / vs - 0.5f, gd = dir / vs;
    gd = select(gd, float3(1e-6f), fabs(gd) < 1e-6f);
    float3 za = -g0 / gd, zb = (float3(dims - 1) - g0) / gd;
    float3 zn = min(za, zb), zx = max(za, zb);
    float enter = max(max(zn.x, zn.y), zn.z), leave = min(min(zx.x, zx.y), zx.z) + 1e-4f;
    float zend = enter < leave ? min(zrange.y, leave) : zz;
    // whole empty-space steps up to the volume: the same sample points as without the shortcut
    float big = trunc * 0.8f / ray_len;
    if (enter > zz) { zz += floor((enter - zz) / big) * big; prev_z = zz; }
    bool coarse = false;              // prev_f came from the nearest voxel only
    while (zz < zend) {
        float3 gp = (t + dir * zz - o) / vs - 0.5f;
        float f = 1.0f;
        bool near = false;
        if (gp.x >= 0.0f && gp.y >= 0.0f && gp.z >= 0.0f &&
            gp.x < float(dims.x - 1) && gp.y < float(dims.y - 1) && gp.z < float(dims.z - 1)) {
            int3 q = int3(gp + 0.5f);
            near = vol_at(tsdf, q.x, q.y, q.z, dims.y, dims.z) < 1.0f;
            if (near) f = trilinear(tsdf, gp, dims);
        }
        if (f < 0.0f && prev_f > 0.0f) {
            if (trilinear(wgt, gp, dims) <= 0.0f) break;
            if (coarse) prev_f = max(trilinear(tsdf, (t + dir * prev_z - o) / vs - 0.5f, dims), 1e-6f);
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
        coarse = !near;
        zz += max(f * trunc * 0.8f, vs * 0.5f) / ray_len;
    }
    V[v * k.w + u] = outV;
    N[v * k.w + u] = outN;
}

// ---------------------------------------------------------------- ICP sums (icp.py _accumulate)
// Per pixel: pair, weight, Jacobian; then a threadgroup tree reduction of 29 sums
// (21 upper-triangle of J J^T, 6 of J r, sum r^2, count, weight, valid, weighted r^2). The CPU adds the partials in double.

#define TG 128
inline void icp_pixel(uint gid, device const float4* Vc, device const float4* Nc,
                      device const float4* Vm, device const float4* Nm,
                      constant Pose& T, constant Pose& model_cw,
                      constant Intr& k, constant IcpP& ip,
                      thread float* vals) {
    for (int c = 0; c < 32; c++) vals[c] = 0.0f;
    if (gid < uint(ip.n)) {
        float4 vc = Vc[gid], nc = Nc[gid];
        bool ok = vc.z > 0.0f && !(nc.x == 0.0f && nc.y == 0.0f && nc.z == 0.0f);
        float3 p = float3(0.0f), nw = float3(0.0f), mp = float3(0.0f), mn = float3(0.0f);
        if (ok) {
            p = xform(T, vc.xyz);
            vals[30] = 1.0f;
            nw = rot(T, nc.xyz);
            float3 c = xform(model_cw, p);
            ok = c.z > 0.05f;
            if (ip.roi.w > 0.0f) { float3 dd = p - ip.roi.xyz; ok = ok && dot(dd, dd) <= ip.roi.w * ip.roi.w; }   // head only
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
                // Negative radius selects soft head weighting. Keep some torso
                // support in sparse hair views, with limited rotational leverage.
                if (ip.roi.w < 0.0f) {
                    float distance = length(a);
                    wt *= mix(1.0f, 0.06f, smoothstep(-ip.roi.w, 0.21f, distance));
                }
                vals[29] = wt;
                vals[31] = wt * r * r;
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
}

kernel void icp_accumulate(device const float4* Vc [[buffer(0)]], device const float4* Nc [[buffer(1)]],
                           device const float4* Vm [[buffer(2)]], device const float4* Nm [[buffer(3)]],
                           constant Pose& T [[buffer(4)]], constant Pose& model_cw [[buffer(5)]],
                           constant Intr& k [[buffer(6)]], constant IcpP& ip [[buffer(7)]],
                           device float* partial [[buffer(8)]],
                           uint gid [[thread_position_in_grid]], uint lid [[thread_position_in_threadgroup]],
                           uint tg [[threadgroup_position_in_grid]]) {
    threadgroup float sh[32 * TG];
    float vals[32];
    icp_pixel(gid, Vc, Nc, Vm, Nm, T, model_cw, k, ip, vals);
    for (int c = 0; c < 32; c++) sh[c * TG + lid] = vals[c];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = TG / 2; s > 0; s >>= 1) {
        if (lid < s) for (int c = 0; c < 32; c++) sh[c * TG + lid] += sh[c * TG + lid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lid == 0) for (int c = 0; c < 32; c++) partial[tg * 32 + c] = sh[c * TG];
}

// The same sums with the GPU's own SIMD-group adder, one barrier instead of eight. Needs an
// Apple7 GPU (A14 / M1) or later; FusionEngine falls back to icp_accumulate elsewhere.
kernel void icp_accumulate_simd(device const float4* Vc [[buffer(0)]], device const float4* Nc [[buffer(1)]],
                                device const float4* Vm [[buffer(2)]], device const float4* Nm [[buffer(3)]],
                                constant Pose& T [[buffer(4)]], constant Pose& model_cw [[buffer(5)]],
                                constant Intr& k [[buffer(6)]], constant IcpP& ip [[buffer(7)]],
                                device float* partial [[buffer(8)]],
                                uint gid [[thread_position_in_grid]], uint lid [[thread_position_in_threadgroup]],
                                uint tg [[threadgroup_position_in_grid]],
                                uint sg [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]]) {
    threadgroup float sh[32 * 32];
    float vals[32];
    icp_pixel(gid, Vc, Nc, Vm, Nm, T, model_cw, k, ip, vals);
    for (int c = 0; c < 32; c++) {
        float s = simd_sum(vals[c]);
        if (simd_is_first()) sh[sg * 32 + c] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0) for (int c = 0; c < 32; c++) {
        float s = 0.0f;
        for (uint q = 0; q < nsg; q++) s += sh[q * 32 + c];
        partial[tg * 32 + c] = s;
    }
}

// ---------------------------------------------------------------- closed field (mesh.closed_field)

// Which unobserved space is inside the head (python/headscan/closing.py). A voxel is observed if
// its weight >= min_w, and for empty space (tsdf >= 0.99) also >= free_w. Cells of f^3 voxels:
// 0 unseen, 1 free (confidently empty), 2 hit (surface or inside); index (a*cy + b)*cz + c.

inline bool observed(float t, float w, float min_w, float free_w) {
    return w >= min_w && (t < 0.99f || w >= free_w);
}

kernel void classify_cells(device const float* tsdf [[buffer(0)]], device const float* wgt [[buffer(1)]],
                           device uchar* C [[buffer(2)]], constant int4& dims_f [[buffer(3)]],
                           constant float2& mw_fw [[buffer(4)]], uint3 g [[thread_position_in_grid]]) {
    int nx = dims_f.x, ny = dims_f.y, nz = dims_f.z, f = dims_f.w;
    int cx = (nx + f - 1) / f, cy = (ny + f - 1) / f, cz = (nz + f - 1) / f;
    int c = g.x, b = g.y, a = g.z;
    if (a >= cx || b >= cy || c >= cz) return;
    uchar state = 0;
    for (int i = a * f; i < min(a * f + f, nx); i++)
        for (int j = b * f; j < min(b * f + f, ny); j++)
            for (int k = c * f; k < min(c * f + f, nz); k++) {
                uint idx = (uint(i) * uint(ny) + uint(j)) * uint(nz) + uint(k);
                float w = wgt[idx];
                if (w >= mw_fw.x) {
                    float t = tsdf[idx];
                    if (t < 0.5f) state = 2;
                    else if (t >= 0.99f && w >= mw_fw.y && state == 0) state = 1;
                }
            }
    C[(uint(a) * uint(cy) + uint(b)) * uint(cz) + uint(c)] = state;
}

// Fraction of the 26 grid directions along which an unseen cell reaches a hit cell before a free
// cell, the volume edge or max_steps cells. Hit cells 1, free cells 0.
kernel void enclosed_cells(device const uchar* C [[buffer(0)]], device float* H [[buffer(1)]],
                           constant int4& cdims_steps [[buffer(2)]], uint3 g [[thread_position_in_grid]]) {
    int cx = cdims_steps.x, cy = cdims_steps.y, cz = cdims_steps.z, steps = cdims_steps.w;
    int c = g.x, b = g.y, a = g.z;
    if (a >= cx || b >= cy || c >= cz) return;
    uint ci = (uint(a) * uint(cy) + uint(b)) * uint(cz) + uint(c);
    uchar own = C[ci];
    if (own != 0) { H[ci] = own == 2 ? 1.0f : 0.0f; return; }
    int hits = 0;
    for (int dx = -1; dx <= 1; dx++)
        for (int dy = -1; dy <= 1; dy++)
            for (int dz = -1; dz <= 1; dz++) {
                if (dx == 0 && dy == 0 && dz == 0) continue;
                float3 d = normalize(float3(dx, dy, dz));
                for (int s = 1; s <= steps; s++) {
                    int qa = int(floor(float(a) + float(s) * d.x + 0.5f));
                    int qb = int(floor(float(b) + float(s) * d.y + 0.5f));
                    int qc = int(floor(float(c) + float(s) * d.z + 0.5f));
                    if (qa < 0 || qa >= cx || qb < 0 || qb >= cy || qc < 0 || qc >= cz) break;
                    uchar st = C[(uint(qa) * uint(cy) + uint(qb)) * uint(cz) + uint(qc)];
                    if (st == 2) { hits++; break; }
                    if (st == 1) break;
                }
            }
    H[ci] = float(hits) / 26.0f;
}

// Observed voxels keep their distance; unobserved ones get the hit fraction, interpolated
// trilinearly from cell centres, mapped to -1 (enclosed) .. +1 with zero at `frac`.
kernel void closed_init(device const float* tsdf [[buffer(0)]], device const float* wgt [[buffer(1)]],
                        device float* F [[buffer(2)]], device const float* H [[buffer(3)]],
                        constant int4& dims_f [[buffer(4)]], constant float4& mw_fw_frac [[buffer(5)]],
                        uint3 g [[thread_position_in_grid]]) {
    int nx = dims_f.x, ny = dims_f.y, nz = dims_f.z, f = dims_f.w;
    int z = g.x, y = g.y, x = g.z;
    if (x >= nx || y >= ny || z >= nz) return;
    uint i = (uint(x) * uint(ny) + uint(y)) * uint(nz) + uint(z);
    float t = tsdf[i];
    if (observed(t, wgt[i], mw_fw_frac.x, mw_fw_frac.y)) { F[i] = t; return; }
    int cx = (nx + f - 1) / f, cy = (ny + f - 1) / f, cz = (nz + f - 1) / f;
    float3 p = (float3(x, y, z) + 0.5f) / float(f) - 0.5f;
    int3 p0 = clamp(int3(floor(p)), int3(0), int3(cx, cy, cz) - 1);
    int3 p1 = min(p0 + 1, int3(cx, cy, cz) - 1);
    float3 tt = clamp(p - float3(p0), 0.0f, 1.0f);
    #define HC(A, B, Cc) H[(uint(A) * uint(cy) + uint(B)) * uint(cz) + uint(Cc)]
    float h = ((HC(p0.x, p0.y, p0.z) * (1 - tt.z) + HC(p0.x, p0.y, p1.z) * tt.z) * (1 - tt.y)
             + (HC(p0.x, p1.y, p0.z) * (1 - tt.z) + HC(p0.x, p1.y, p1.z) * tt.z) * tt.y) * (1 - tt.x)
            + ((HC(p1.x, p0.y, p0.z) * (1 - tt.z) + HC(p1.x, p0.y, p1.z) * tt.z) * (1 - tt.y)
             + (HC(p1.x, p1.y, p0.z) * (1 - tt.z) + HC(p1.x, p1.y, p1.z) * tt.z) * tt.y) * tt.x;
    #undef HC
    F[i] = clamp((mw_fw_frac.z - h) / 0.15f, -1.0f, 1.0f);
}

// 1-D Gaussian along one axis with scipy's 'reflect' boundary (d c b a | a b c d | d c b a).
// ---------------------------------------------------------------- shape prior (prior.py)
// P = (radius around the head axis - r(height, angle)) / scale, clamped; unobserved voxels of F
// start from P, observed ones keep their distance. Then prior_relax: screened diffusion.

struct PriorP { float4 c_h0; float4 e1_dh; float4 up_scale; float4 e3_alpha; int4 dims_nh; float4 mw_fw_nt; float4 origin_voxel; };

inline float prior_template(constant PriorP& pp, device const float* R, int x, int y, int z) {
    int nh = pp.dims_nh.w, nt = int(pp.mw_fw_nt.z);
    float3 p = pp.origin_voxel.xyz + (float3(x, y, z) + 0.5f) * pp.origin_voxel.w - pp.c_h0.xyz;
    float lx = dot(pp.e1_dh.xyz, p), ly = dot(pp.up_scale.xyz, p), lz = dot(pp.e3_alpha.xyz, p);
    float fh = (ly - pp.c_h0.w) / pp.e1_dh.w - 0.5f;
    if (fh > float(nh - 1)) return 1.0f;
    fh = max(fh, 0.0f);
    float ft = (atan2(lx, lz) + M_PI_F) / (2.0f * M_PI_F) * float(nt) - 0.5f;
    int i0 = int(floor(fh)), i1 = min(i0 + 1, nh - 1);
    float th = fh - float(i0);
    float j0f = floor(ft);
    float tt = ft - j0f;
    int j0 = ((int(j0f) % nt) + nt) % nt, j1 = (j0 + 1) % nt;
    float r = (R[i0 * nt + j0] * (1 - tt) + R[i0 * nt + j1] * tt) * (1 - th)
            + (R[i1 * nt + j0] * (1 - tt) + R[i1 * nt + j1] * tt) * th;
    return clamp((sqrt(lx * lx + lz * lz) - r) / pp.up_scale.w, -1.0f, 1.0f);
}

kernel void prior_field(device const float* tsdf [[buffer(0)]], device const float* wgt [[buffer(1)]],
                        device const float* R [[buffer(2)]], device float* F [[buffer(3)]], device float* P [[buffer(4)]],
                        constant PriorP& pp [[buffer(5)]], uint3 g [[thread_position_in_grid]]) {
    int nx = pp.dims_nh.x, ny = pp.dims_nh.y, nz = pp.dims_nh.z;
    int z = g.x, y = g.y, x = g.z;
    if (x >= nx || y >= ny || z >= nz) return;
    uint i = (uint(x) * uint(ny) + uint(y)) * uint(nz) + uint(z);
    float v = prior_template(pp, R, x, y, z);
    P[i] = v;
    float t = tsdf[i];
    F[i] = observed(t, wgt[i], pp.mw_fw_nt.x, pp.mw_fw_nt.y) ? t : v;
}

kernel void prior_template_grid(device const float* R [[buffer(2)]], device float* F [[buffer(3)]], device float* P [[buffer(4)]],
                                constant PriorP& pp [[buffer(5)]], uint3 g [[thread_position_in_grid]]) {
    int nx = pp.dims_nh.x, ny = pp.dims_nh.y, nz = pp.dims_nh.z;
    int z = g.x, y = g.y, x = g.z;
    if (x >= nx || y >= ny || z >= nz) return;
    uint i = (uint(x) * uint(ny) + uint(y)) * uint(nz) + uint(z);
    float v = prior_template(pp, R, x, y, z);
    P[i] = v;
    F[i] = v;
}

// On grids finer than prior.RELAX_VOXEL (prior.fill_prior): template on cells of f^3 voxels
// (prior_field with the cell grid's PriorP writes it to P and F), cells most of whose voxels
// were observed fixed at their mean (prior_down), relax_masked on the cells, interpolate back
// into the unobserved voxels (prior_up), then a few full-resolution steps (prior_relax_tpl).
kernel void prior_down(device const float* tsdf [[buffer(0)]], device const float* wgt [[buffer(1)]],
                       device float* Fc [[buffer(2)]], device uchar* M [[buffer(3)]],
                       constant int4& dims_f [[buffer(4)]], constant int4& cdims [[buffer(5)]],
                       constant float2& mw_fw [[buffer(6)]], uint3 g [[thread_position_in_grid]]) {
    int nx = dims_f.x, ny = dims_f.y, nz = dims_f.z, f = dims_f.w;
    int c = g.x, b = g.y, a = g.z;
    if (a >= cdims.x || b >= cdims.y || c >= cdims.z) return;
    uint ci = (uint(a) * uint(cdims.y) + uint(b)) * uint(cdims.z) + uint(c);
    float s = 0.0f;
    int n = 0, m = 0;
    for (int i = a * f; i < min(a * f + f, nx); i++)
        for (int j = b * f; j < min(b * f + f, ny); j++)
            for (int k = c * f; k < min(c * f + f, nz); k++) {
                uint v = (uint(i) * uint(ny) + uint(j)) * uint(nz) + uint(k);
                m++;
                if (observed(tsdf[v], wgt[v], mw_fw.x, mw_fw.y)) { s += tsdf[v]; n++; }
            }
    if (2 * n >= m) { Fc[ci] = s / float(n); M[ci] = 1; } else { M[ci] = 0; }
}

kernel void relax_masked(device const float* src [[buffer(0)]], device float* dst [[buffer(1)]],
                         device const float* P [[buffer(2)]], device const uchar* M [[buffer(3)]],
                         constant PriorP& pp [[buffer(5)]], uint3 g [[thread_position_in_grid]]) {
    int nx = pp.dims_nh.x, ny = pp.dims_nh.y, nz = pp.dims_nh.z;
    int z = g.x, y = g.y, x = g.z;
    if (x >= nx || y >= ny || z >= nz) return;
    uint i = (uint(x) * uint(ny) + uint(y)) * uint(nz) + uint(z);
    if (M[i]) { dst[i] = src[i]; return; }
    uint sx = uint(ny) * uint(nz), sy = uint(nz);
    float s = 0.0f;
    int n = 0;
    if (x > 0) { s += src[i - sx]; n++; }
    if (x < nx - 1) { s += src[i + sx]; n++; }
    if (y > 0) { s += src[i - sy]; n++; }
    if (y < ny - 1) { s += src[i + sy]; n++; }
    if (z > 0) { s += src[i - 1]; n++; }
    if (z < nz - 1) { s += src[i + 1]; n++; }
    float a = pp.e3_alpha.w;
    dst[i] = (1.0f - a) * s / float(n) + a * P[i];
}

kernel void prior_up(device const float* tsdf [[buffer(0)]], device const float* wgt [[buffer(1)]],
                     device const float* Fc [[buffer(2)]], device float* F [[buffer(3)]],
                     constant int4& dims_f [[buffer(4)]], constant int4& cdims [[buffer(5)]],
                     constant float2& mw_fw [[buffer(6)]], uint3 g [[thread_position_in_grid]]) {
    int nx = dims_f.x, ny = dims_f.y, nz = dims_f.z, f = dims_f.w;
    int z = g.x, y = g.y, x = g.z;
    if (x >= nx || y >= ny || z >= nz) return;
    uint i = (uint(x) * uint(ny) + uint(y)) * uint(nz) + uint(z);
    float t = tsdf[i];
    if (observed(t, wgt[i], mw_fw.x, mw_fw.y)) { F[i] = t; return; }
    int cx = cdims.x, cy = cdims.y, cz = cdims.z;
    float3 p = (float3(x, y, z) + 0.5f) / float(f) - 0.5f;
    int3 p0 = clamp(int3(floor(p)), int3(0), int3(cx, cy, cz) - 1);
    int3 p1 = min(p0 + 1, int3(cx, cy, cz) - 1);
    float3 tt = clamp(p - float3(p0), 0.0f, 1.0f);
    #define FC(A, B, Cc) Fc[(uint(A) * uint(cy) + uint(B)) * uint(cz) + uint(Cc)]
    F[i] = ((FC(p0.x, p0.y, p0.z) * (1 - tt.z) + FC(p0.x, p0.y, p1.z) * tt.z) * (1 - tt.y)
          + (FC(p0.x, p1.y, p0.z) * (1 - tt.z) + FC(p0.x, p1.y, p1.z) * tt.z) * tt.y) * (1 - tt.x)
         + ((FC(p1.x, p0.y, p0.z) * (1 - tt.z) + FC(p1.x, p0.y, p1.z) * tt.z) * (1 - tt.y)
          + (FC(p1.x, p1.y, p0.z) * (1 - tt.z) + FC(p1.x, p1.y, p1.z) * tt.z) * tt.y) * tt.x;
    #undef FC
}

kernel void prior_relax_tpl(device const float* src [[buffer(0)]], device float* dst [[buffer(1)]],
                            device const float* R [[buffer(2)]], device const float* tsdf [[buffer(3)]],
                            device const float* wgt [[buffer(4)]], constant PriorP& pp [[buffer(5)]],
                            uint3 g [[thread_position_in_grid]]) {
    int nx = pp.dims_nh.x, ny = pp.dims_nh.y, nz = pp.dims_nh.z;
    int z = g.x, y = g.y, x = g.z;
    if (x >= nx || y >= ny || z >= nz) return;
    uint i = (uint(x) * uint(ny) + uint(y)) * uint(nz) + uint(z);
    if (observed(tsdf[i], wgt[i], pp.mw_fw_nt.x, pp.mw_fw_nt.y)) { dst[i] = src[i]; return; }
    uint sx = uint(ny) * uint(nz), sy = uint(nz);
    float s = 0.0f;
    int n = 0;
    if (x > 0) { s += src[i - sx]; n++; }
    if (x < nx - 1) { s += src[i + sx]; n++; }
    if (y > 0) { s += src[i - sy]; n++; }
    if (y < ny - 1) { s += src[i + sy]; n++; }
    if (z > 0) { s += src[i - 1]; n++; }
    if (z < nz - 1) { s += src[i + 1]; n++; }
    float a = pp.e3_alpha.w;
    dst[i] = (1.0f - a) * s / float(n) + a * prior_template(pp, R, x, y, z);
}

kernel void prior_relax(device const float* src [[buffer(0)]], device float* dst [[buffer(1)]],
                        device const float* P [[buffer(2)]], device const float* tsdf [[buffer(3)]],
                        device const float* wgt [[buffer(4)]], constant PriorP& pp [[buffer(5)]],
                        uint3 g [[thread_position_in_grid]]) {
    int nx = pp.dims_nh.x, ny = pp.dims_nh.y, nz = pp.dims_nh.z;
    int z = g.x, y = g.y, x = g.z;
    if (x >= nx || y >= ny || z >= nz) return;
    uint i = (uint(x) * uint(ny) + uint(y)) * uint(nz) + uint(z);
    if (observed(tsdf[i], wgt[i], pp.mw_fw_nt.x, pp.mw_fw_nt.y)) { dst[i] = src[i]; return; }
    uint sx = uint(ny) * uint(nz), sy = uint(nz);
    float s = 0.0f;
    int n = 0;
    if (x > 0) { s += src[i - sx]; n++; }
    if (x < nx - 1) { s += src[i + sx]; n++; }
    if (y > 0) { s += src[i - sy]; n++; }
    if (y < ny - 1) { s += src[i + sy]; n++; }
    if (z > 0) { s += src[i - 1]; n++; }
    if (z < nz - 1) { s += src[i + 1]; n++; }
    float a = pp.e3_alpha.w;
    dst[i] = (1.0f - a) * s / float(n) + a * P[i];
}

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
                      constant float& keep [[buffer(6)]], device const float* tsdf [[buffer(7)]],
                      constant float2& mw_fw [[buffer(8)]], uint3 g [[thread_position_in_grid]]) {
    // keep = 1: blurred only where data is thin (mesh.py); keep = 0: blurred everywhere
    int nx = vp.dims.x, ny = vp.dims.y, nz = vp.dims.z;
    int z = g.x, y = g.y, x = g.z;
    if (x >= nx || y >= ny || z >= nz) return;
    uint i = (uint(x) * uint(ny) + uint(y)) * uint(nz) + uint(z);
    float conf = observed(tsdf[i], wgt[i], mw_fw.x, mw_fw.y) ? clamp(wgt[i] / 4.0f, 0.0f, 1.0f) * keep : 0.0f;
    float f = conf * F[i] + (1.0f - conf) * Fb[i];
    float3 ctr = vp.origin_voxel.xyz + (float3(x, y, z) + 0.5f) * vp.origin_voxel.w;
    float h = dot(ctr, up_cut.xyz);
    out[i] = max(f, (up_cut.w - h) / vp.trunc_maxw_wobs_wfree.x);
}

// Grey-level erosion/dilation with a flat ball (offsets in `ball`): mode 0 = max (erodes the
// solid F < 0), 1 = min (dilates it). max then min = opening: removes solid thinner than the
// ball's diameter (flaps, fins) and, because flat morphology commutes with thresholding, leaves
// every other part of the surface where it was. mesh.morph is the reference.
kernel void morph(device const float* in [[buffer(0)]], device float* out [[buffer(1)]],
                  constant int4& dims_mode [[buffer(2)]], constant int4* ball [[buffer(3)]],
                  constant int& nball [[buffer(4)]], uint3 g [[thread_position_in_grid]]) {
    int nx = dims_mode.x, ny = dims_mode.y, nz = dims_mode.z;
    int z = g.x, y = g.y, x = g.z;
    if (x >= nx || y >= ny || z >= nz) return;
    bool mx = dims_mode.w == 0;
    float v = in[(uint(x) * uint(ny) + uint(y)) * uint(nz) + uint(z)];
    for (int b = 0; b < nball; b++) {
        int3 q = int3(x, y, z) + ball[b].xyz;
        if (q.x < 0 || q.y < 0 || q.z < 0 || q.x >= nx || q.y >= ny || q.z >= nz) continue;
        float u = in[(uint(q.x) * uint(ny) + uint(q.y)) * uint(nz) + uint(q.z)];
        v = mx ? max(v, u) : min(v, u);
    }
    out[(uint(x) * uint(ny) + uint(y)) * uint(nz) + uint(z)] = v;
}

// mesh.drape's blend: F <- mix(F, Fd, smoothstep below the chin), then the cut again (flat base).
// hb: (height where it starts, ramp length).
kernel void drape_blend(device float* F [[buffer(0)]], device const float* Fd [[buffer(1)]],
                        constant VolP& vp [[buffer(2)]], constant float4& up_cut [[buffer(3)]],
                        constant float4& hb [[buffer(4)]], uint3 g [[thread_position_in_grid]]) {
    int nx = vp.dims.x, ny = vp.dims.y, nz = vp.dims.z;
    int z = g.x, y = g.y, x = g.z;
    if (x >= nx || y >= ny || z >= nz) return;
    uint i = (uint(x) * uint(ny) + uint(y)) * uint(nz) + uint(z);
    float3 ctr = vp.origin_voxel.xyz + (float3(x, y, z) + 0.5f) * vp.origin_voxel.w;
    float h = dot(ctr, up_cut.xyz);
    float b = clamp((hb.x - h) / hb.y, 0.0f, 1.0f);
    b = b * b * (3.0f - 2.0f * b);
    F[i] = max((1.0f - b) * F[i] + b * Fd[i], (up_cut.w - h) / vp.trunc_maxw_wobs_wfree.x);
}

// mesh.clean_thin: where the opening moved a voxel to the other side of the surface.
// Only changes of more than `tau` (half a voxel, in field units) count: the flat morphology's ripple
// flips voxels hugging the surface everywhere.
kernel void sign_changed(device const float* F [[buffer(0)]], device const float* Fm [[buffer(1)]],
                         device uchar* M [[buffer(2)]], constant int4& dims [[buffer(3)]],
                         constant float& tau [[buffer(4)]], uint3 g [[thread_position_in_grid]]) {
    int nx = dims.x, ny = dims.y, nz = dims.z;
    int z = g.x, y = g.y, x = g.z;
    if (x >= nx || y >= ny || z >= nz) return;
    uint i = (uint(x) * uint(ny) + uint(y)) * uint(nz) + uint(z);
    M[i] = ((F[i] < 0.0f) != (Fm[i] < 0.0f)) && fabs(Fm[i] - F[i]) > tau ? 1 : 0;
}

// mesh.clean_thin's last step: the morphed field (blurred, mesh.THIN_BLUR) only within `r`
// voxels of a voxel whose side changed (a flap removed); elsewhere the original, untouched.
kernel void morph_select(device const float* F [[buffer(0)]], device const float* Fm [[buffer(1)]],
                         device float* out [[buffer(2)]], constant int4& dims_r [[buffer(3)]],
                         device const uchar* M [[buffer(4)]], uint3 g [[thread_position_in_grid]]) {
    int nx = dims_r.x, ny = dims_r.y, nz = dims_r.z, r = dims_r.w;
    int z = g.x, y = g.y, x = g.z;
    if (x >= nx || y >= ny || z >= nz) return;
    uint i = (uint(x) * uint(ny) + uint(y)) * uint(nz) + uint(z);
    bool near = false;
    for (int a = max(x - r, 0); a <= min(x + r, nx - 1) && !near; a++)
        for (int b = max(y - r, 0); b <= min(y + r, ny - 1) && !near; b++)
            for (int c = max(z - r, 0); c <= min(z + r, nz - 1); c++) {
                if (M[(uint(a) * uint(ny) + uint(b)) * uint(nz) + uint(c)]) { near = true; break; }
            }
    out[i] = near ? Fm[i] : F[i];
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
    \#(liveShading)
    float3 c = liveColor;
    c = pow(clamp(c, 0.0f, 1.0f), float3(1.0f / 2.2f));
    uint r = uint(c.x * 255.0f + 0.5f), gg = uint(c.y * 255.0f + 0.5f), b = uint(c.z * 255.0f + 0.5f);
    out[i] = r | (gg << 8) | (b << 16) | 0xFF000000u;
}
"""#
}
