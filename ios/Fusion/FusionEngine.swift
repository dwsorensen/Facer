// On-device KinectFusion-style reconstruction: Metal port of python/headscan/pipeline.py.
//
// Per frame: clean the depth, build a 3-level tracking pyramid, ray-cast the fused model from
// the previous pose, align the new frame to it with point-to-plane ICP (GPU sums, 6x6 solve on
// the CPU in double), and integrate it into a 256^3 truncated signed distance volume.
// Python stays the reference implementation; FacerFuse (macOS) runs this on a saved session so
// the two can be compared.

import Foundation
import Metal
import simd

struct FusionParams {
    var trackingMode: TrackingMode = .claude
    var voxel = 0.0015                // 1.5 mm voxels
    /// Volume extent x (across), y (up), z (along frame 0's view), metres. The default is taller
    /// than wide so a neck cut low enough to keep the shoulders fits: 272 x 320 x 272 voxels.
    var volumeSize = SIMD3<Double>(0.48, 0.51, 0.48)   // wide enough for shoulders; 320 x 340 x 320 voxels
    var trunc = 0.006
    var zMin = 0.15
    var zMax = 0.80
    var edgeRelJump = 0.03
    var edgeRadius = 1
    var iters = [4, 5, 8]             // coarse -> fine
    var distThr = [0.03, 0.02, 0.012]
    var cosThr = 0.7
    var huber = 0.003
    var sigmaData = 0.0015
    var headCenterOffset = 0.08       // metres behind frame 0's face points
    var crownMargin = 0.06            // volume top this far above the highest point in frame 0
    var maxWeight = 64.0
    var subpixel = true               // bilinear depth when fusing (tsdf.py _integrate subpix)
    var edgeJump = 0.01               // ... unless the 4 pixels disagree by more (a depth edge: skipped)
    var angleWeight = true            // weight samples by cos(incidence) * (zRef / depth)^2
    var zRef = 0.35
    /// Plausibility gate (pipeline.py plausible): a tracked pose that moves the head centre, in
    /// camera coordinates, more than gateMove from the constant-velocity prediction or turns more
    /// than gateRotDeg from it is a false lock: the frame counts as lost.
    var gateMove = 0.04
    var gateRotDeg = 15.0
    var maxFuseRms = 0.003            // tracked but fit worse than this: keep the pose, don't fuse

    /// The Python pipeline's defaults (256^3 cube), for like-for-like comparisons.
    static var pythonReference: FusionParams {
        var p = FusionParams()
        p.volumeSize = SIMD3(repeating: 0.384)
        return p
    }
}

struct FrameInfo {
    var ok: Bool
    var pairs: Int
    var rmsMetres: Double
    var fused = false
    var recovered = false
    var lever = 0.0
    var translation = 0.0
    var support = 0.0
    var overlap = 0.0
}

enum FusionError: Error, CustomStringConvertible {
    case noMetal, shader(String), emptyFirstFrame, message(String)
    var description: String {
        switch self {
        case .message(let s): return s
        case .noMetal: return "No Metal GPU available"
        case .shader(let s): return "Shader: \(s)"
        case .emptyFirstFrame: return "The first frame has no depth in range (15–80 cm)"
        }
    }
}

// GPU-side parameter structs; layouts match FusionShaders.
struct IntrGPU { var fx, fy, cx, cy: Float; var w, h, p0, p1: Int32 }
struct PoseGPU { var r0, r1, r2: SIMD4<Float> }
struct VolGPU { var originVoxel: SIMD4<Float>; var dims: SIMD4<Int32>; var params: SIMD4<Float> }
struct PrepGPU { var zmin, zmax, relJump: Float; var radius: Int32 }
struct IcpGPU { var distThr, cosThr, huber: Float; var n: Int32; var pivot: SIMD4<Float>; var roi: SIMD4<Float> }
struct PriorGPU { var c_h0, e1_dh, up_scale, e3_alpha: SIMD4<Float>; var dims_nh: SIMD4<Int32>; var mw_fw_nt, origin_voxel: SIMD4<Float> }

extension FusionIntrinsics {
    var gpu: IntrGPU {
        IntrGPU(fx: Float(fx), fy: Float(fy), cx: Float(cx), cy: Float(cy), w: Int32(width), h: Int32(height), p0: 0, p1: 0)
    }
}

func poseGPU(_ T: simd_double4x4) -> PoseGPU {
    func row(_ i: Int) -> SIMD4<Float> { SIMD4(Float(T[0][i]), Float(T[1][i]), Float(T[2][i]), Float(T[3][i])) }
    return PoseGPU(r0: row(0), r1: row(1), r2: row(2))
}

/// The compiled kernels, once per GPU. Compiling the source takes far longer than a frame, and the
/// camera screen builds a new engine every time it comes back from a model.
private final class FusionPipelines {
    static let shared = FusionPipelines()
    private let lock = NSLock()
    private var compiled: [ObjectIdentifier: [String: MTLComputePipelineState]] = [:]   // each pipeline retains its device

    func get(_ dev: MTLDevice) throws -> [String: MTLComputePipelineState] {
        lock.lock()
        defer { lock.unlock() }
        let key = ObjectIdentifier(dev as AnyObject)
        if let done = compiled[key] { return done }
        let lib: MTLLibrary
        do { lib = try dev.makeLibrary(source: FusionShaders.source, options: nil) } catch { throw FusionError.shader("\(error)") }
        var pso: [String: MTLComputePipelineState] = [:]
        for name in ["undistort", "edge_mask", "invalidate", "bilateral", "downsample", "vertex_normal",
                     "integrate", "raycast", "icp_accumulate", "clear_volume", "shade"] {
            guard let f = lib.makeFunction(name: name) else { throw FusionError.shader("missing \(name)") }
            pso[name] = try dev.makeComputePipelineState(function: f)
        }
        // SIMD-group sums where the GPU has them; the plain reduction stays as the fallback
        if dev.supportsFamily(.apple7), let f = lib.makeFunction(name: "icp_accumulate_simd"),
           let p = try? dev.makeComputePipelineState(function: f),
           p.maxTotalThreadsPerThreadgroup >= 128, p.threadExecutionWidth >= 4 {
            pso["icp_accumulate_simd"] = p
        }
        compiled[key] = pso
        return pso
    }
}

final class FusionEngine {
    private(set) var params: FusionParams
    let intr: FusionIntrinsics
    let device: MTLDevice
    private let queue: MTLCommandQueue
    private let pso: [String: MTLComputePipelineState]
    private let icpKernel: MTLComputePipelineState
    /// Work committed without waiting for it (the last integration).
    private var inFlight: MTLCommandBuffer?

    // volume
    let dims: SIMD3<Int32>
    private(set) var origin = SIMD3<Double>(0, 0, 0)
    private let tsdfBuf: MTLBuffer
    private let weightBuf: MTLBuffer
    /// The volume, for reading from outside: waits for an integration still on the GPU.
    var tsdf: MTLBuffer { settle(); return tsdfBuf }
    var weight: MTLBuffer { settle(); return weightBuf }

    // per-frame image buffers
    private let rawBuf, undistBuf, trackBuf, fuseBuf, smoothBuf: MTLBuffer
    private let edgeBuf, remapBuf: MTLBuffer
    private var levelDepth: [MTLBuffer] = []          // fine -> coarse: 1/2, 1/4, 1/8 resolution
    private var levelV: [MTLBuffer] = [], levelN: [MTLBuffer] = []
    private var modelV: [MTLBuffer] = [], modelN: [MTLBuffer] = []
    private var levelIntr: [FusionIntrinsics] = []
    private let partialBuf: MTLBuffer
    private var previewV: MTLBuffer!, previewN: MTLBuffer!, previewRGBA: MTLBuffer!

    // state
    private(set) var poses: [simd_double4x4] = []
    private(set) var infos: [FrameInfo] = []
    private(set) var up = SIMD3<Double>(0, 1, 0)
    private(set) var pivot = SIMD3<Double>(0, 0, 0)
    /// Tracking uses only measured points within roi.w of roi.xyz (w = 0: all); see realign().
    private var roi = SIMD4<Double>(0, 0, 0, 0)
    private var trackPivot = SIMD3<Double>(0, 0, 0)
    private var tPrev = matrix_identity_double4x4
    private var velocity = matrix_identity_double4x4
    private var lostRun = 0               // consecutive lost frames (loosens the gate)
    private var orbit = OrbitTracker()
    private var frameIndex = 0
    var orbitDegrees: Double? { params.trackingMode == .gpt ? orbit.progress : nil }
    func setTrackingMode(_ mode: TrackingMode) { params.trackingMode = mode }
    private var gyroGate = GyroGate()
    /// Frames the gyro check turned away (counted as lost).
    private(set) var gyroRejected = 0

    init(intrinsics: FusionIntrinsics, remap: [Int32], params: FusionParams = FusionParams(), device: MTLDevice? = nil) throws {
        guard let dev = device ?? MTLCreateSystemDefaultDevice(), let q = dev.makeCommandQueue() else { throw FusionError.noMetal }
        self.device = dev
        self.queue = q
        self.params = params
        self.intr = intrinsics
        let kernels = try FusionPipelines.shared.get(dev)
        guard let icp = kernels["icp_accumulate_simd"] ?? kernels["icp_accumulate"] else { throw FusionError.shader("missing icp_accumulate") }
        self.pso = kernels
        self.icpKernel = icp

        let n = (params.volumeSize / params.voxel).rounded(.toNearestOrAwayFromZero)
        dims = SIMD3(Int32(n.x), Int32(n.y), Int32(n.z))
        let nv = Int(dims.x) * Int(dims.y) * Int(dims.z)
        func buf(_ bytes: Int) throws -> MTLBuffer {
            guard bytes <= dev.maxBufferLength,
                  let buffer = dev.makeBuffer(length: max(bytes, 16), options: .storageModeShared)
            else { throw FusionError.message("Insufficient GPU memory for this reconstruction grid.") }
            return buffer
        }
        tsdfBuf = try buf(nv * 4)
        weightBuf = try buf(nv * 4)
        let np = intrinsics.width * intrinsics.height
        rawBuf = try buf(np * 4); undistBuf = try buf(np * 4); trackBuf = try buf(np * 4); fuseBuf = try buf(np * 4); smoothBuf = try buf(np * 4)
        edgeBuf = try buf(np)
        guard let map = dev.makeBuffer(bytes: remap, length: remap.count * 4, options: .storageModeShared)
        else { throw FusionError.message("Insufficient GPU memory for calibration.") }
        remapBuf = map
        var s = 0.5
        for _ in 0..<params.iters.count {
            let k = intrinsics.scaled(s)
            let m = k.width * k.height
            levelIntr.append(k)
            levelDepth.append(try buf(m * 4))
            levelV.append(try buf(m * 16)); levelN.append(try buf(m * 16))
            modelV.append(try buf(m * 16)); modelN.append(try buf(m * 16))
            s *= 0.5
        }
        let maxGroups = (levelIntr[0].width * levelIntr[0].height + 127) / 128
        partialBuf = try buf(maxGroups * 32 * 4)
        let m0 = levelIntr[0].width * levelIntr[0].height
        previewV = try buf(m0 * 16); previewN = try buf(m0 * 16); previewRGBA = try buf(m0 * 4)
        reset()
    }

    /// Empty volume, no frames (on the GPU: 2 x 95 MB would take a while on the CPU).
    func reset() {
        var n = UInt32(Int(dims.x) * Int(dims.y) * Int(dims.z))
        run { enc in
            encode(enc, "clear_volume", (Int(n), 1, 1)) { e in
                e.setBuffer(tsdfBuf, offset: 0, index: 0); e.setBuffer(weightBuf, offset: 0, index: 1)
                e.setBytes(&n, length: 4, index: 2)
            }
        }
        poses = []; infos = []
        sawBack = false
        lostRun = 0
        velocity = matrix_identity_double4x4
        tPrev = matrix_identity_double4x4
        orbit = OrbitTracker()
        frameIndex = 0
        gyroGate.reset()
        gyroRejected = 0
    }

    /// Depth beyond this is free space ("exclude beyond"); takes effect from the next frame.
    func setMaxDepth(_ z: Double) { params.zMax = max(z, params.zMin + 0.05) }

    /// The most recent camera pose (world <- camera).
    var currentPose: simd_double4x4 { tPrev }
    var previewSize: (width: Int, height: Int) { (levelIntr[0].width, levelIntr[0].height) }

    /// The model as seen from `pose`, shaded like clay, at half the depth resolution, in the
    /// depth buffer's native orientation. Thinly observed surface is tinted blue (coverage).
    /// RGBA bytes, black where there is no surface.
    func renderPreview(pose T: simd_double4x4) -> [UInt32] {
        var wc = poseGPU(T)
        var vp = volGPU
        var z = SIMD2<Float>(Float(params.zMin), Float(params.zMax))
        var kg = levelIntr[0].gpu
        let k = levelIntr[0]
        let t = FusionMath.translation(T)
        var cam = SIMD4<Float>(Float(t.x), Float(t.y), Float(t.z), 0)
        run { enc in
            encode(enc, "raycast", (k.width, k.height, 1)) { e in
                e.setBuffer(tsdfBuf, offset: 0, index: 0); e.setBuffer(weightBuf, offset: 0, index: 1)
                e.setBuffer(previewV, offset: 0, index: 2); e.setBuffer(previewN, offset: 0, index: 3)
                e.setBytes(&kg, length: MemoryLayout<IntrGPU>.size, index: 4)
                e.setBytes(&wc, length: MemoryLayout<PoseGPU>.size, index: 5)
                e.setBytes(&vp, length: MemoryLayout<VolGPU>.size, index: 6)
                e.setBytes(&z, length: 8, index: 7)
            }
            encode(enc, "shade", (k.width, k.height, 1)) { e in
                e.setBuffer(previewV, offset: 0, index: 0); e.setBuffer(previewN, offset: 0, index: 1)
                e.setBuffer(weightBuf, offset: 0, index: 2); e.setBuffer(previewRGBA, offset: 0, index: 3)
                e.setBytes(&kg, length: MemoryLayout<IntrGPU>.size, index: 4)
                e.setBytes(&vp, length: MemoryLayout<VolGPU>.size, index: 5)
                e.setBytes(&cam, length: 16, index: 6)
            }
        }
        let n = k.width * k.height
        return Array(UnsafeBufferPointer(start: previewRGBA.contents().bindMemory(to: UInt32.self, capacity: n), count: n))
    }

    var volGPU: VolGPU {
        VolGPU(originVoxel: SIMD4(Float(origin.x), Float(origin.y), Float(origin.z), Float(params.voxel)),
               dims: SIMD4(dims.x, dims.y, dims.z, 0),
               params: SIMD4(Float(params.trunc), Float(params.maxWeight), 1.0, 0.5))
    }

    // MARK: - dispatch helpers

    private func encode(_ enc: MTLComputeCommandEncoder, _ name: String, _ size: (Int, Int, Int), _ setup: (MTLComputeCommandEncoder) -> Void) {
        let p = pso[name]!
        enc.setComputePipelineState(p)
        setup(enc)
        let tw = p.threadExecutionWidth
        let th = max(1, min(p.maxTotalThreadsPerThreadgroup / tw, size.1 > 1 ? 8 : 1))
        enc.dispatchThreads(MTLSize(width: size.0, height: size.1, depth: size.2),
                            threadsPerThreadgroup: MTLSize(width: tw, height: th, depth: 1))
    }

    /// Encode, commit and wait. All dispatches share one serial encoder, so each sees the
    /// results of the ones before it.
    private func run(_ body: (MTLComputeCommandEncoder) -> Void) {
        submit(body)
        settle()
    }

    /// Encode and commit without waiting. Later work on this queue that touches the same buffers
    /// runs after it; the CPU must settle() before reading its results, or before writing a
    /// buffer it reads.
    private func submit(_ body: (MTLComputeCommandEncoder) -> Void) {
        let cb = queue.makeCommandBuffer()!
        let enc = cb.makeComputeCommandEncoder()!
        body(enc)
        enc.endEncoding()
        cb.commit()
        inFlight = cb
    }

    private func settle() {
        inFlight?.waitUntilCompleted()
        inFlight = nil
    }

    // MARK: - per-frame stages

    /// Raw depth (metres, distorted) -> trackBuf (cleaned) and fuseBuf (with free space).
    private func encodePrepare(_ enc: MTLComputeCommandEncoder, raw: [Float]) {
        raw.withUnsafeBytes { rawBuf.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
        let w = intr.width, h = intr.height
        var n = Int32(w * h)
        var size = SIMD2<Int32>(Int32(w), Int32(h))
        var prep = PrepGPU(zmin: Float(params.zMin), zmax: Float(params.zMax), relJump: Float(params.edgeRelJump),
                           radius: Int32(params.edgeRadius))
        encode(enc, "undistort", (w * h, 1, 1)) { e in
            e.setBuffer(rawBuf, offset: 0, index: 0); e.setBuffer(remapBuf, offset: 0, index: 1)
            e.setBuffer(undistBuf, offset: 0, index: 2); e.setBytes(&n, length: 4, index: 3)
        }
        encode(enc, "edge_mask", (w, h, 1)) { e in
            e.setBuffer(undistBuf, offset: 0, index: 0); e.setBuffer(edgeBuf, offset: 0, index: 1)
            e.setBytes(&prep, length: MemoryLayout<PrepGPU>.size, index: 2); e.setBytes(&size, length: 8, index: 3)
        }
        encode(enc, "invalidate", (w, h, 1)) { e in
            e.setBuffer(undistBuf, offset: 0, index: 0); e.setBuffer(edgeBuf, offset: 0, index: 1)
            e.setBuffer(trackBuf, offset: 0, index: 2); e.setBuffer(fuseBuf, offset: 0, index: 3)
            e.setBytes(&prep, length: MemoryLayout<PrepGPU>.size, index: 4); e.setBytes(&size, length: 8, index: 5)
        }
    }

    /// trackBuf -> bilateral -> 1/2, 1/4, 1/8 depth + vertex/normal maps (pipeline.pyramid).
    private func encodePyramid(_ enc: MTLComputeCommandEncoder) {
        var size = SIMD2<Int32>(Int32(intr.width), Int32(intr.height))
        var jump: Float = 0.01
        encode(enc, "bilateral", (intr.width, intr.height, 1)) { e in
            e.setBuffer(trackBuf, offset: 0, index: 0); e.setBuffer(smoothBuf, offset: 0, index: 1)
            e.setBytes(&size, length: 8, index: 2)
        }
        var src = smoothBuf
        var srcSize = size
        for l in 0..<levelIntr.count {
            let k = levelIntr[l]
            var inSize = srcSize
            let dst = levelDepth[l]
            let s0 = src
            encode(enc, "downsample", (k.width, k.height, 1)) { e in
                e.setBuffer(s0, offset: 0, index: 0); e.setBuffer(dst, offset: 0, index: 1)
                e.setBytes(&inSize, length: 8, index: 2); e.setBytes(&jump, length: 4, index: 3)
            }
            var kg = k.gpu
            encode(enc, "vertex_normal", (k.width, k.height, 1)) { e in
                e.setBuffer(dst, offset: 0, index: 0); e.setBuffer(levelV[l], offset: 0, index: 1)
                e.setBuffer(levelN[l], offset: 0, index: 2); e.setBytes(&kg, length: MemoryLayout<IntrGPU>.size, index: 3)
                e.setBytes(&jump, length: 4, index: 4)
            }
            src = dst
            srcSize = SIMD2(Int32(k.width), Int32(k.height))
        }
    }

    private func encodeRaycast(_ enc: MTLComputeCommandEncoder, pose T: simd_double4x4) {
        var wc = poseGPU(T)
        var vp = volGPU
        var z = SIMD2<Float>(Float(params.zMin), Float(params.zMax))
        for l in 0..<levelIntr.count {
            var kg = levelIntr[l].gpu
            encode(enc, "raycast", (levelIntr[l].width, levelIntr[l].height, 1)) { e in
                e.setBuffer(tsdfBuf, offset: 0, index: 0); e.setBuffer(weightBuf, offset: 0, index: 1)
                e.setBuffer(modelV[l], offset: 0, index: 2); e.setBuffer(modelN[l], offset: 0, index: 3)
                e.setBytes(&kg, length: MemoryLayout<IntrGPU>.size, index: 4)
                e.setBytes(&wc, length: MemoryLayout<PoseGPU>.size, index: 5)
                e.setBytes(&vp, length: MemoryLayout<VolGPU>.size, index: 6)
                e.setBytes(&z, length: 8, index: 7)
            }
        }
    }

    private var sawBack = false

    private func encodeIntegrate(_ enc: MTLComputeCommandEncoder, pose T: simd_double4x4, revisiting: Bool = false) {
        var cw = poseGPU(T.inverse)
        var vp = volGPU
        vp.dims.w = params.trackingMode == .gpt ? 2 : (revisiting ? 1 : 0)
        var kg = intr.gpu
        encode(enc, "integrate", (Int(dims.z), Int(dims.y), 1)) { e in
            e.setBuffer(tsdfBuf, offset: 0, index: 0); e.setBuffer(weightBuf, offset: 0, index: 1)
            e.setBuffer(fuseBuf, offset: 0, index: 2)
            e.setBytes(&kg, length: MemoryLayout<IntrGPU>.size, index: 3)
            e.setBytes(&cw, length: MemoryLayout<PoseGPU>.size, index: 4)
            e.setBytes(&vp, length: MemoryLayout<VolGPU>.size, index: 5)
            var fo = SIMD4<Float>(params.subpixel ? 1 : 0, Float(params.edgeJump), params.angleWeight ? 1 : 0, Float(params.zRef))
            e.setBytes(&fo, length: 16, index: 6)
            var zfar = Float(params.zMax + params.trunc)
            e.setBytes(&zfar, length: 4, index: 7)
        }
    }

    /// One ICP accumulation at pyramid level `l` (coarse-first index into the reversed lists).
    private func icpSums(level l: Int, T: simd_double4x4, modelCW: simd_double4x4, distThr: Double) -> [Double] {
        let k = levelIntr[l]
        let n = k.width * k.height
        let groups = (n + 127) / 128
        var t = poseGPU(T), m = poseGPU(modelCW), kg = k.gpu
        var ip = IcpGPU(distThr: Float(distThr), cosThr: Float(params.cosThr), huber: Float(params.huber), n: Int32(n),
                        pivot: SIMD4(Float(trackPivot.x), Float(trackPivot.y), Float(trackPivot.z), 0),
                        roi: SIMD4(Float(roi.x), Float(roi.y), Float(roi.z), Float(roi.w)))
        run { e in
            e.setComputePipelineState(icpKernel)
            e.setBuffer(levelV[l], offset: 0, index: 0); e.setBuffer(levelN[l], offset: 0, index: 1)
            e.setBuffer(modelV[l], offset: 0, index: 2); e.setBuffer(modelN[l], offset: 0, index: 3)
            e.setBytes(&t, length: MemoryLayout<PoseGPU>.size, index: 4)
            e.setBytes(&m, length: MemoryLayout<PoseGPU>.size, index: 5)
            e.setBytes(&kg, length: MemoryLayout<IntrGPU>.size, index: 6)
            e.setBytes(&ip, length: MemoryLayout<IcpGPU>.size, index: 7)
            e.setBuffer(partialBuf, offset: 0, index: 8)
            e.dispatchThreadgroups(MTLSize(width: groups, height: 1, depth: 1),
                                   threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        }
        let p = partialBuf.contents().bindMemory(to: Float.self, capacity: groups * 32)
        var acc = [Double](repeating: 0, count: 32)
        acc.withUnsafeMutableBufferPointer { a in
            for g in 0..<groups { for c in 0..<32 { a[c] += Double(p[g * 32 + c]) } }
        }
        return acc
    }

    // MARK: - public API

    /// Start a reconstruction from the first frame: world frame from gravity, volume placement.
    func begin(depth raw: [Float], gravityCamera g: SIMD3<Double>?, gyro: GyroSample? = nil, time: Double? = nil) throws {
        reset()
        run { enc in encodePrepare(enc, raw: raw) }
        let T0 = FusionMath.gravityAlignedFrame(g ?? SIMD3(0, 1, 0))
        let R = simd_double3x3(columns: (SIMD3(T0[0][0], T0[0][1], T0[0][2]), SIMD3(T0[1][0], T0[1][1], T0[1][2]),
                                         SIMD3(T0[2][0], T0[2][1], T0[2][2])))
        // frame-0 points in the world frame
        let d = trackBuf.contents().bindMemory(to: Float.self, capacity: intr.width * intr.height)
        var xs: [Double] = [], ys: [Double] = [], zs: [Double] = []
        for v in 0..<intr.height {
            for u in 0..<intr.width {
                let z = Double(d[v * intr.width + u])
                guard z > 0 else { continue }
                let c = SIMD3((Double(Float(u) - Float(intr.cx)) / intr.fx) * z, (Double(Float(v) - Float(intr.cy)) / intr.fy) * z, z)
                let p = R * c
                xs.append(p.x); ys.append(p.y); zs.append(p.z)
            }
        }
        guard xs.count >= (params.trackingMode == .gpt ? max(500, intr.width * intr.height / 100) : 1) else { throw FusionError.emptyFirstFrame }
        let c = SIMD3(FusionMath.median(xs), FusionMath.median(ys), FusionMath.median(zs) + params.headCenterOffset)
        let top = FusionMath.percentile(ys, 99.5)
        let half = params.volumeSize / 2
        let center = SIMD3(c.x, top + params.crownMargin - half.y, c.z)
        origin = center - half
        pivot = SIMD3(c.x, top - 0.10, c.z)
        up = SIMD3(0, 1, 0)
        run { enc in encodeIntegrate(enc, pose: T0) }
        poses = [T0]
        infos = [FrameInfo(ok: true, pairs: 0, rmsMetres: 0, fused: true)]
        if params.trackingMode == .gpt {
            orbit.accept(.init(pose: T0, gyro: gyro, time: time ?? gyro?.t, index: 0), pivot: pivot, info: infos[0])
        }
        tPrev = T0
        velocity = matrix_identity_double4x4
        gyroGate.accept(FusionMath.rotation(T0), gyro)
    }

    /// Point-to-plane ICP of the prepared frame (encodePrepare + encodePyramid) against the
    /// model ray-cast from modelPose (encodeRaycast), coarse to fine.
    private func icp(from initial: simd_double4x4, modelPose: simd_double4x4, distThr: [Double], inertial: Bool = false) -> (simd_double4x4, FrameInfo) {
        var T = initial
        let modelCW = modelPose.inverse
        var info = FrameInfo(ok: true, pairs: 0, rmsMetres: 0)
        let s2 = params.sigmaData * params.sigmaData
        // levels are stored fine -> coarse; iterate coarse -> fine
        outer: for (step, l) in (0..<levelIntr.count).reversed().enumerated() {
            for _ in 0..<params.iters[step] {
                let acc = icpSums(level: l, T: T, modelCW: modelCW, distThr: distThr[step])
                let n = acc[28]
                if n < 50 {
                    info = FrameInfo(ok: false, pairs: Int(n), rmsMetres: 0)
                    break outer
                }
                var A = [Double](repeating: 0, count: 36), b = [Double](repeating: 0, count: 6)
                var c = 0
                for i in 0..<6 { for j in i..<6 { A[i * 6 + j] = acc[c] / s2; A[j * 6 + i] = acc[c] / s2; c += 1 } }
                for i in 0..<6 { b[i] = acc[21 + i] / s2 }
                var surface: SurfaceInformation?
                if params.trackingMode == .gpt {
                    let weight = acc[29] / s2
                    let metrics = SurfaceInformation(A, weight: weight)
                    metrics.constrain(&A, &b, weight: weight, rotation: FusionMath.rotation(T),
                                      target: FusionMath.rotation(initial), inertial: inertial)
                    surface = metrics
                }
                let tr = (0..<6).reduce(0.0) { $0 + A[$1 * 6 + $1] }
                for i in 0..<6 { A[i * 6 + i] += 1e-6 * tr / 6 }
                guard let xi = FusionMath.solve6(A, b.map { -$0 }) else {
                    info = FrameInfo(ok: false, pairs: Int(n), rmsMetres: 0)
                    break outer
                }
                let dR = FusionMath.expSO3(SIMD3(xi[0], xi[1], xi[2]))
                let R = dR * FusionMath.rotation(T)
                let t = dR * (FusionMath.translation(T) - trackPivot) + trackPivot + SIMD3(xi[3], xi[4], xi[5])
                T = FusionMath.pose(R, t)
                info = FrameInfo(ok: true, pairs: Int(n), rmsMetres: (acc[27] / n).squareRoot())
                if let surface {
                    info.lever = surface.lever
                    info.translation = surface.translation
                    info.support = acc[29]
                    info.overlap = n / max(1, acc[30])
                    info.rmsMetres = sqrt(acc[31] / max(1, acc[29]))
                    if simd_length(SIMD3(xi[0], xi[1], xi[2])) < 0.00012 &&
                        simd_length(SIMD3(xi[3], xi[4], xi[5])) < 0.000015 { break }
                }
                if simd_length(SIMD3(xi[0], xi[1], xi[2])) < 1e-6 && simd_length(SIMD3(xi[3], xi[4], xi[5])) < 1e-6 { break }
            }
        }
        return (T, info)
    }

    /// Second pass (python/headscan/refine.py): register a frame to the finished model using only
    /// points within `radius` of the head centre `centre`, starting from `pose`. Nothing is fused.
    func realign(depth raw: [Float], pose: simd_double4x4, centre: SIMD3<Double>, radius: Double,
                 distThr: [Double] = [0.02, 0.012, 0.008]) -> (simd_double4x4, FrameInfo) {
        run { enc in
            encodePrepare(enc, raw: raw)
            encodePyramid(enc)
            encodeRaycast(enc, pose: pose)
        }
        trackPivot = centre
        roi = SIMD4(centre.x, centre.y, centre.z, radius)
        defer { roi = .zero }
        var (T, info) = icp(from: pose, modelPose: pose, distThr: distThr)
        if params.trackingMode == .gpt {
            // The source pose is a prior from the complete first pass. Don't
            // slide far around the crown just to improve a local residual.
            let angle = GyroGate.angleDeg(FusionMath.rotation(T).transpose * FusionMath.rotation(pose))
            info.ok = info.ok && info.support >= 120 && info.translation > 0.002
                && angle < (info.lever < 0.006 ? 2 : 5) && info.rmsMetres <= params.maxFuseRms
        }
        if info.ok && !plausible(T, pose, centre) { info.ok = false }
        return (info.ok ? T : pose, info)
    }

    /// For a volume placed by hand (a finer second-pass volume): set where it is.
    func place(origin o: SIMD3<Double>, up u: SIMD3<Double>) {
        reset()
        origin = o
        up = u
        poses = []
        infos = []
    }

    /// Fuse a frame at a known pose (no tracking).
    func fuse(depth raw: [Float], pose: simd_double4x4) {
        run { enc in
            encodePrepare(enc, raw: raw)
            encodeIntegrate(enc, pose: pose)
        }
        poses.append(pose)
        infos.append(FrameInfo(ok: true, pairs: 0, rmsMetres: 0))
    }

    /// Track and fuse one more frame. Returns what the tracker found. `gap`: session frames
    /// since the previous one given here (more than 1 when the live view skipped some).
    /// `gyro`: the frame's gyro attitude; a tracked rotation that disagrees with it (GyroGate)
    /// counts as lost.
    @discardableResult
    func add(depth raw: [Float], gap: Int = 1, gyro: GyroSample? = nil, time: Double? = nil) -> FrameInfo {
        if params.trackingMode == .gpt {
            return trackOrbit(raw, gap: gap, gyro: gyro, time: time ?? gyro?.t)
        }
        let tPred = velocity * tPrev
        run { enc in
            encodePrepare(enc, raw: raw)
            encodePyramid(enc)
            encodeRaycast(enc, pose: tPrev)
        }
        trackPivot = pivot
        roi = .zero
        var (T, info) = icp(from: tPred, modelPose: tPrev, distThr: params.distThr)
        // the gate widens with the frame gap and with every frame lost in a row: after a loss
        // the prediction is the held pose, and the camera has kept moving
        if info.ok && !plausible(T, tPred, pivot, slack: Double(min(max(gap, 1) + lostRun, 4))) { info.ok = false }
        if info.ok && !gyroGate.consistent(FusionMath.rotation(T), gyro) { info.ok = false; gyroRejected += 1 }
        if info.ok { gyroGate.accept(FusionMath.rotation(T), gyro) }
        lostRun = info.ok ? 0 : lostRun + 1
        if !info.ok {
            // lost: hold the last good pose (the extrapolation runs away) and don't fuse; the
            // next frame is tracked from there, so tracking re-locks when the view comes back
            T = tPrev
            velocity = matrix_identity_double4x4
        } else {
            if info.rmsMetres <= params.maxFuseRms {
                info.fused = true
                // A return to the face after scanning the back is prone to drift.
                // During the initial sweep, keep averaging away sensor noise.
                let facing = simd_dot(poses[0].columns.2, T.columns.2)
                if facing < -0.5 { sawBack = true }
                submit { enc in encodeIntegrate(enc, pose: T, revisiting: sawBack && facing > 0) }
            }
            velocity = T * tPrev.inverse
        }
        tPrev = T
        poses.append(T)
        infos.append(info)
        return info
    }

    private func trackOrbit(_ raw: [Float], gap: Int, gyro: GyroSample?, time: Double?) -> FrameInfo {
        frameIndex += max(1, gap)
        let seed = orbit.prediction(gyro: gyro, time: time, index: frameIndex, pivot: pivot, lost: lostRun)
        trackPivot = pivot
        roi = SIMD4(pivot.x, pivot.y, pivot.z, -0.135)
        defer { roi = .zero }
        run { enc in
            encodePrepare(enc, raw: raw)
            encodePyramid(enc)
            encodeRaycast(enc, pose: seed.pose)
        }
        func align(_ start: simd_double4x4, inertial: Bool, retry: Bool) -> (simd_double4x4, FrameInfo) {
            var (pose, fit) = icp(from: start, modelPose: start, distThr: params.distThr, inertial: inertial)
            let recovering = retry || lostRun >= 3
            fit.ok = orbit.reliable(fit, inertial: inertial, recovering: recovering)
                && plausible(pose, start, pivot, slack: recovering ? 1.5 : Double(min(2, max(1, gap + lostRun))))
            if fit.ok && !gyroGate.consistent(FusionMath.rotation(pose), gyro) {
                fit.ok = false
                gyroRejected += 1
            }
            fit.recovered = fit.ok && recovering
            return (pose, fit)
        }
        var (pose, info) = align(seed.pose, inertial: seed.inertial, retry: false)
        // Reframing can rotate about the handset instead of the head. Test
        // this independent seed before losing overlap with the last good view.
        if !info.ok, seed.inertial, lostRun < 3 {
            let fixed = FusionMath.pose(FusionMath.rotation(seed.pose), FusionMath.translation(tPrev))
            run { encodeRaycast($0, pose: fixed) }
            (pose, info) = align(fixed, inertial: true, retry: false)
        }
        if !info.ok, lostRun >= 2, lostRun % 3 == 2, let key = orbit.recovery(gyro: gyro, pivot: pivot) {
            run { encodeRaycast($0, pose: key) }
            (pose, info) = align(key, inertial: true, retry: true)
        }
        if info.ok {
            // Require another good frame before writing a recovered viewpoint.
            info.fused = !info.recovered && info.rmsMetres <= params.maxFuseRms &&
                info.overlap > 0.20 && (info.lever > 0.003 || seed.inertial)
            if info.fused { submit { encodeIntegrate($0, pose: pose) } }
            gyroGate.accept(FusionMath.rotation(pose), gyro)
            orbit.accept(.init(pose: pose, gyro: gyro, time: time, index: frameIndex), pivot: pivot, info: info)
            tPrev = pose
            lostRun = 0
        } else {
            lostRun += 1
        }
        poses.append(tPrev)
        infos.append(info)
        return info
    }

    /// pipeline.py plausible(): is T close enough to the prediction P (both world <- camera)?
    func plausible(_ T: simd_double4x4, _ P: simd_double4x4, _ c: SIMD3<Double>, slack: Double = 1) -> Bool {
        let a = T.inverse * SIMD4(c, 1), b = P.inverse * SIMD4(c, 1)
        let D = FusionMath.rotation(T).transpose * FusionMath.rotation(P)
        let ang = acos(min(max((D[0][0] + D[1][1] + D[2][2] - 1) / 2, -1), 1)) * 180 / .pi
        return simd_length(SIMD3(a.x - b.x, a.y - b.y, a.z - b.z)) <= params.gateMove * slack
            && ang <= min(params.gateRotDeg * slack, 180)
    }
}

// MARK: - gyro check

/// The gyro's attitude of one frame: reference <- camera rotation, and the frame's time (s).
struct GyroSample {
    var R: simd_double3x3
    var t: Double
}

/// pipeline.py GyroGate. A tracked rotation that disagrees with the gyro is a false lock: ICP
/// slid round the near-spherical crown seen from above, or locked onto the wrong surface, while
/// its fit stayed good. Tracking measures the camera relative to the person and the gyro relative
/// to the room, so A = R_tracked * R_gyro^T is constant while the person sits still and drifts
/// slowly when they move. A frame passes when its A is within tolDeg + rateDegPerS * dt of the
/// last frame that passed (dt seconds ago); slow drift always passes, a sudden 20-120 degree
/// false lock stays out until tracking comes back. On 20261208-080502 the live track slid 20-35
/// degrees off the gyro over its last 20 frames (camera above the head), and those frames carved
/// the neck out of the detail model.
struct GyroGate {
    var tolDeg = 3.0
    var rateDegPerS = 10.0
    private var last: (A: simd_double3x3, t: Double)?

    static func angleDeg(_ D: simd_double3x3) -> Double {
        acos(min(max((D[0][0] + D[1][1] + D[2][2] - 1) / 2, -1), 1)) * 180 / .pi
    }

    /// R: world <- camera from tracking. No gyro sample, or nothing passed yet: true.
    func consistent(_ R: simd_double3x3, _ g: GyroSample?) -> Bool {
        guard let g, let last else { return true }
        let A = R * g.R.transpose
        return GyroGate.angleDeg(A * last.A.transpose) <= tolDeg + rateDegPerS * max(g.t - last.t, 0)
    }

    mutating func accept(_ R: simd_double3x3, _ g: GyroSample?) {
        if let g { last = (R * g.R.transpose, g.t) }
    }

    mutating func reset() { last = nil }

    /// For a whole sequence in time order: which of the `ok` frames pass (the others stay false).
    static func filter(_ poses: [simd_double4x4], _ gyro: [GyroSample?], ok: [Bool],
                       tolDeg: Double = 3, rateDegPerS: Double = 10) -> [Bool] {
        var gate = GyroGate(tolDeg: tolDeg, rateDegPerS: rateDegPerS)
        return poses.indices.map { k in
            guard ok[k] else { return false }
            let R = FusionMath.rotation(poses[k])
            guard gate.consistent(R, gyro[k]) else { return false }
            gate.accept(R, gyro[k])
            return true
        }
    }
}

// MARK: - small linear algebra

enum FusionMath {
    static func rotation(_ T: simd_double4x4) -> simd_double3x3 {
        simd_double3x3(columns: (SIMD3(T[0][0], T[0][1], T[0][2]), SIMD3(T[1][0], T[1][1], T[1][2]), SIMD3(T[2][0], T[2][1], T[2][2])))
    }
    static func translation(_ T: simd_double4x4) -> SIMD3<Double> { SIMD3(T[3][0], T[3][1], T[3][2]) }
    static func pose(_ R: simd_double3x3, _ t: SIMD3<Double>) -> simd_double4x4 {
        simd_double4x4(columns: (SIMD4(R.columns.0, 0), SIMD4(R.columns.1, 0), SIMD4(R.columns.2, 0), SIMD4(t, 1)))
    }

    /// World<-camera0: world y = up (against gravity), z = camera 0's view direction made horizontal.
    static func gravityAlignedFrame(_ gCam: SIMD3<Double>) -> simd_double4x4 {
        let up = -simd_normalize(gCam)
        var fwd = SIMD3<Double>(0, 0, 1) - up * up.z
        if simd_length(fwd) < 1e-3 { fwd = SIMD3<Double>(1, 0, 0) - up * up.x }
        fwd = simd_normalize(fwd)
        let x = simd_cross(up, fwd)
        // rows are the world axes in camera coordinates
        let R = simd_double3x3(rows: [x, up, fwd])
        return pose(R, .zero)
    }

    static func expSO3(_ w: SIMD3<Double>) -> simd_double3x3 {
        let th = simd_length(w)
        if th < 1e-12 { return matrix_identity_double3x3 }
        let k = w / th
        let K = simd_double3x3(rows: [SIMD3(0, -k.z, k.y), SIMD3(k.z, 0, -k.x), SIMD3(-k.y, k.x, 0)])
        return matrix_identity_double3x3 + sin(th) * K + (1 - cos(th)) * (K * K)
    }

    /// Gaussian elimination with partial pivoting for the 6x6 normal equations.
    static func solve6(_ Ain: [Double], _ bin: [Double]) -> [Double]? {
        var A = Ain, b = bin
        for c in 0..<6 {
            var p = c
            for r in (c + 1)..<6 where abs(A[r * 6 + c]) > abs(A[p * 6 + c]) { p = r }
            if abs(A[p * 6 + c]) < 1e-300 { return nil }
            if p != c {
                for k in 0..<6 { A.swapAt(c * 6 + k, p * 6 + k) }
                b.swapAt(c, p)
            }
            for r in (c + 1)..<6 {
                let f = A[r * 6 + c] / A[c * 6 + c]
                if f == 0 { continue }
                for k in c..<6 { A[r * 6 + k] -= f * A[c * 6 + k] }
                b[r] -= f * b[c]
            }
        }
        var x = [Double](repeating: 0, count: 6)
        for r in stride(from: 5, through: 0, by: -1) {
            var s = b[r]
            for k in (r + 1)..<6 { s -= A[r * 6 + k] * x[k] }
            x[r] = s / A[r * 6 + r]
        }
        return x
    }

    /// numpy.percentile with linear interpolation.
    static func percentile(_ a: [Double], _ q: Double) -> Double {
        let s = a.sorted()
        let pos = q / 100 * Double(s.count - 1)
        let i = Int(pos.rounded(.down)), f = pos - Double(i)
        return i + 1 < s.count ? s[i] * (1 - f) + s[i + 1] * f : s[i]
    }

    static func median(_ a: [Double]) -> Double { percentile(a, 50) }
}
