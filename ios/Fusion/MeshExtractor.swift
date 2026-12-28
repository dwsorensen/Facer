// Fused volume -> closed, printable mesh. Port of python/headscan/mesh.py. Marching cubes is done
// by tracing each cell's contour loops instead of skimage's lookup tables, so triangle counts
// and saddle choices differ slightly; the surface is the same to well under a voxel.
//
// Closing rule (unchanged): never-seen voxels count as solid, observed empty space and the
// observed surface band keep their values, a flat cut below the chin makes the base, and the
// volume is padded with "empty" so the surface is always closed.

import Foundation
import Metal
import simd

struct FusedMesh {
    var vertices: [SIMD3<Float>]       // world frame, metres
    var faces: [SIMD3<UInt32>]
    var confidence: [Float]            // 0 = hole-filled, 1 = well observed
    var cutHeight: Double
    var up: SIMD3<Double>
    /// Shading normals from the distance field's gradient (as the live view shades); nil: from the faces.
    var normals: [SIMD3<Float>]? = nil

    var isPreview = false

    var isEmpty: Bool { faces.isEmpty }

    /// What the viewer shades with.
    func shadingNormals() -> [SIMD3<Float>] {
        if let n = normals, n.count == vertices.count { return n }
        return vertexNormals()
    }
}

/// How to turn a volume into a mesh: where the base is cut, and how much to smooth.
struct MeshSettings: Codable, Equatable {
    /// Flat base this far below the crown, cm (25 = mesh.py's default).
    var neckCutCM = 28.0
    /// Gaussian blur of the distance field, mm (sigma). mesh.py: 1.5 voxels = 2.25 mm.
    var radiusMM = 2.25
    /// 0: blur only where data is thin (mesh.py); 1: blur the observed surface as much as the fills.
    /// Keep it moderate: at full strength with a wide radius, never-seen space (solid by the closing
    /// rule), e.g. a pocket above the crown, bleeds into the surface as a bump. Polish is safer.
    var strength = 0.0
    /// Taubin smoothing passes over the whole surface (smooths without shrinking).
    var polish = 0
    /// Laplacian passes on filled-in (never seen) areas only.
    var fillSmooth = 25
    /// Feature-preserving denoising (MeshOps.sculpt, mesh.sculpt): bilateral normal-filter
    /// iterations. Removes the sensor's speckle while keeping creases (lip line, eyelids,
    /// nostrils): the "statue" look. 0 = off.
    var sculpt = 20
    /// Remove solid thinner than twice this, mm (morphological opening of the field): flaps of
    /// hood or collar, fins at depth edges, stray strands. 0 = off.
    var thinMM = 2.25
    /// Body finish below the chin (mesh.drape), mm: an opening at this radius removes collar
    /// flaps and fabric clutter, then a blur smooths the clothing into simple drapery. The head
    /// is untouched. 0 = off.
    var drapeMM = 4.0
    /// Mesh exactly what the live view shows (extractPreviewMesh): the raw fused surface wherever
    /// it was observed, with no fill of unseen space, no base cut, no smoothing, and no detail
    /// pass after a scan. The other settings are kept but unused. Not closed, so not printable as
    /// is. Off here (the statue finish); on in the settings new scans start with (AppSettings).
    var preview = false

    init(neckCutCM: Double = 28.0, radiusMM: Double = 2.25, strength: Double = 0.0, polish: Int = 0,
         fillSmooth: Int = 25, sculpt: Int = 20, thinMM: Double = 2.25, drapeMM: Double = 4.0, preview: Bool = false) {
        (self.neckCutCM, self.radiusMM, self.strength, self.polish, self.fillSmooth, self.sculpt, self.thinMM, self.drapeMM) =
            (neckCutCM, radiusMM, strength, polish, fillSmooth, sculpt, thinMM, drapeMM)
        self.preview = preview
    }

    /// What new scans start with until the editor saves something else: the live view's surface.
    static let livePreview = MeshSettings(preview: true)

    /// Settings saved by an older app, with the knobs it didn't have yet at today's defaults:
    /// for the settings new scans start with (AppSettings.mesh), where a knob the user never saw
    /// was not turned off by them. A stored model's own settings decode through init(from:)
    /// instead, with those knobs off, as the model was built.
    static func upgrading(_ data: Data, defaults base: MeshSettings = MeshSettings()) -> MeshSettings? {
        guard var stored = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
              let d = try? JSONEncoder().encode(base),
              let defaults = (try? JSONSerialization.jsonObject(with: d)) as? [String: Any] else { return nil }
        for (k, v) in defaults where stored[k] == nil { stored[k] = v }
        guard let merged = try? JSONSerialization.data(withJSONObject: stored) else { return nil }
        return try? JSONDecoder().decode(MeshSettings.self, from: merged)
    }

    // settings saved before `sculpt` existed decode with sculpt off (as they were built)
    init(from d: Decoder) throws {
        let c = try d.container(keyedBy: CodingKeys.self)
        neckCutCM = try c.decode(Double.self, forKey: .neckCutCM)
        radiusMM = try c.decode(Double.self, forKey: .radiusMM)
        strength = try c.decode(Double.self, forKey: .strength)
        polish = try c.decode(Int.self, forKey: .polish)
        fillSmooth = try c.decode(Int.self, forKey: .fillSmooth)
        sculpt = try c.decodeIfPresent(Int.self, forKey: .sculpt) ?? 0
        thinMM = try c.decodeIfPresent(Double.self, forKey: .thinMM) ?? 0
        drapeMM = try c.decodeIfPresent(Double.self, forKey: .drapeMM) ?? 0
        preview = try c.decodeIfPresent(Bool.self, forKey: .preview) ?? false
    }

    enum Preset: String, CaseIterable, Identifiable {
        case crisp, natural, smooth, soft
        var id: String { rawValue }
        var name: String { rawValue.capitalized }
    }

    /// The smoothing part of a preset (the neck cut is kept); picking one turns the finish on.
    func with(_ p: Preset) -> MeshSettings {
        var s = self
        s.preview = false
        switch p {
        case .crisp: (s.radiusMM, s.strength, s.polish, s.fillSmooth, s.sculpt, s.drapeMM) = (2.25, 0.0, 0, 10, 0, 0)
        case .natural: (s.radiusMM, s.strength, s.polish, s.fillSmooth, s.sculpt, s.drapeMM) = (2.25, 0.0, 0, 15, 8, 2.5)
        case .smooth: (s.radiusMM, s.strength, s.polish, s.fillSmooth, s.sculpt, s.drapeMM) = (2.25, 0.0, 0, 25, 20, 4)
        case .soft: (s.radiusMM, s.strength, s.polish, s.fillSmooth, s.sculpt, s.drapeMM) = (3.0, 0.3, 10, 40, 30, 6)
        }
        return s
    }

    /// The preset these smoothing values match, if any.
    var preset: Preset? { Preset.allCases.first { with($0) == self } }

    /// mesh.py's behaviour with reconstruct.py's default 25 cm cut.
    static let python = MeshSettings(neckCutCM: 25, radiusMM: 2.25, strength: 0, polish: 0, fillSmooth: 10, sculpt: 0, thinMM: 0, drapeMM: 0)
}

/// A fused signed-distance volume on the GPU: the live engine's, or one read back from disk.
protocol FusedVolume: AnyObject {
    var device: MTLDevice { get }
    var tsdf: MTLBuffer { get }        // truncated signed distance / trunc, 1 = empty or unseen
    var weight: MTLBuffer { get }      // observation weight, 0 = never seen
    var dims: SIMD3<Int32> { get }     // index (i * ny + j) * nz + k
    var origin: SIMD3<Double> { get }  // corner of voxel (0, 0, 0), world metres
    var voxel: Double { get }
    var trunc: Double { get }
    var up: SIMD3<Double> { get }
}

extension FusionEngine: FusedVolume {
    var voxel: Double { params.voxel }
    var trunc: Double { params.trunc }
}

/// Constants of the closing rule; python/headscan/closing.py has the reasoning.
enum Closing {
    static let cellMetres = 0.0045
    static let maxDistance = 0.25
    static let enclosedFraction: Float = 0.6
    static let freeWeight: Float = 2.0      // empty space counts as observed from this weight
    static func cellFactor(_ voxel: Double) -> Int { max(1, Int((cellMetres / voxel).rounded())) }
}

extension FusedVolume {
    func extractMesh(_ settings: MeshSettings = MeshSettings(), minWeight: Float = 0.5) -> FusedMesh? {
        if settings.preview { return extractPreviewMesh(neckCutCM: settings.neckCutCM) }
        let nx = Int(dims.x), ny = Int(dims.y), nz = Int(dims.z)
        let nv = nx * ny * nz
        let T = tsdf.contents().bindMemory(to: Float.self, capacity: nv)
        let W = weight.contents().bindMemory(to: Float.self, capacity: nv)
        let vs = voxel
        let upN = simd_normalize(up)
        var tLap = Date()
        let timing = ProcessInfo.processInfo.environment["FACER_TIMING"] != nil
        func lap(_ what: String) {
            if timing { print(String(format: "  mesh: %@ %.2f s", what, Date().timeIntervalSince(tLap))) }
            tLap = Date()
        }

        // highest observed surface voxel along up -> cut height (99.9th percentile, as in Python)
        var heights: [Double] = []
        heights.reserveCapacity(1 << 20)
        for i in 0..<nx {
            let px = origin.x + (Double(i) + 0.5) * vs
            for j in 0..<ny {
                let py = origin.y + (Double(j) + 0.5) * vs
                let row = (i * ny + j) * nz
                for k in 0..<nz where W[row + k] >= minWeight && abs(T[row + k]) < 0.5 {
                    let pz = origin.z + (Double(k) + 0.5) * vs
                    heights.append(px * upN.x + py * upN.y + pz * upN.z)
                }
            }
        }
        guard !heights.isEmpty else { return nil }
        let cut = FusionMath.percentile(heights, 99.9) - settings.neckCutCM / 100   // (sorted twice; cheap next to meshing)

        let top = FusionMath.percentile(heights, 99.9)
        lap("heights")
        let prior = ShapePrior.radialMap(T: T, W: W, dims: dims, origin: origin, voxel: vs, up: up, top: top, cutHeight: cut,
                                         minWeight: minWeight, freeWeight: Closing.freeWeight)
        guard let field = closedField(cut: cut, minWeight: minWeight, prior: prior, sigmaVox: settings.radiusMM / 1000 / vs,
                                      keep: Float(1 - min(max(settings.strength, 0), 1)),
                                      openVox: settings.thinMM / 1000 / vs, drapeVox: settings.drapeMM / 1000 / vs,
                                      top: top) else { return nil }
        lap("prior + closed field")
        let F = field.contents().bindMemory(to: Float.self, capacity: nv)
        var mesh = MarchingCubes.extract(F, nx: nx, ny: ny, nz: nz, origin: origin, voxel: vs)
        guard !mesh.faces.isEmpty else { return nil }
        lap("marching cubes")

        let org = origin
        func conf(_ p: SIMD3<Float>) -> Float {
            let g = (SIMD3<Double>(p) - org) / vs - 0.5
            let i = min(max(Int(g.x.rounded(.toNearestOrEven)), 0), nx - 1)
            let j = min(max(Int(g.y.rounded(.toNearestOrEven)), 0), ny - 1)
            let k = min(max(Int(g.z.rounded(.toNearestOrEven)), 0), nz - 1)
            return min(max(W[(i * ny + j) * nz + k] / 8, 0), 1)
        }
        mesh = MeshOps.keepMostObserved(mesh, confidence: conf)
        if MeshOps.signedVolume(mesh) < 0 { mesh.faces = mesh.faces.map { SIMD3($0.x, $0.z, $0.y) } }
        lap("components")
        let c = mesh.vertices.map(conf)
        let upF = SIMD3<Float>(upN)
        let pinned = mesh.vertices.map { abs(Double(simd_dot($0, upF)) - cut) < 1.5 * vs }
        let adj = MeshOps.Adjacency(mesh)
        let extracted = mesh.vertices
        if settings.fillSmooth > 0 { MeshOps.smoothUnconfident(&mesh, adj, confidence: c, pinned: pinned, iters: settings.fillSmooth) }
        if settings.polish > 0 { MeshOps.taubin(&mesh, adj, pinned: pinned, iters: settings.polish) }
        if settings.sculpt > 0 {
            MeshOps.sculpt(&mesh, pinned: pinned, iters: settings.sculpt)
            // bilateral filtering drifts toward piecewise-flat facets (terraces on gently curved
            // skin); a few low-pass passes round their edges off without bringing noise back
            MeshOps.taubin(&mesh, adj, pinned: pinned, iters: MeshOps.sculptPolish)
        }
        lap("adjacency + smoothing")
        var out = FusedMesh(vertices: mesh.vertices, faces: mesh.faces, confidence: c, cutHeight: cut, up: upN)
        // shading: the field's gradient hides marching-cubes facets, but it is as noisy as the
        // field; once sculpted, the mesh's own normals are smooth and match what gets printed
        out.normals = settings.sculpt > 0 ? out.vertexNormals()
            : MeshOps.fieldNormals(F, nx: nx, ny: ny, nz: nz, origin: origin, voxel: vs,
                                   vertices: mesh.vertices, extracted: extracted, faceNormals: out.vertexNormals())
        lap("normals")
        return out
    }

    /// The surface the live view ray-casts (FusionShaders raycast): the zero crossing of the raw
    /// distance field, in every cell whose 8 corners were all observed (weight > 0). Requiring
    /// all 8 drops the back of the truncation band (observed band next to never-seen space),
    /// which the ray caster only shows when looking from where no camera was. No fill, cut or
    /// smoothing; the mesh is open where the scan saw nothing. Shaded with the field's gradient,
    /// as the live view is. `cutHeight` is where the statue finish would cut (for the print frame).
    func extractPreviewMesh(neckCutCM: Double = MeshSettings().neckCutCM) -> FusedMesh? {
        let nx = Int(dims.x), ny = Int(dims.y), nz = Int(dims.z)
        let nv = nx * ny * nz
        let T = tsdf.contents().bindMemory(to: Float.self, capacity: nv)
        let W = weight.contents().bindMemory(to: Float.self, capacity: nv)
        let vs = voxel
        let upN = simd_normalize(up)
        let mesh = MarchingCubes.extract(T, nx: nx, ny: ny, nz: nz, origin: origin, voxel: vs, observed: W)
        guard !mesh.faces.isEmpty else { return nil }
        let upF = SIMD3<Float>(upN)
        var heights = mesh.vertices.map { Double(simd_dot($0, upF)) }
        heights.sort()
        let top = heights[min(Int(Double(heights.count - 1) * 0.999), heights.count - 1)]
        // Store the same continuous coverage ramp used by the live Metal shader.
        let org = SIMD3<Float>(origin)
        let conf = mesh.vertices.map { p -> Float in
            let g = (p - org) / Float(vs) - 0.5
            let weight = MeshOps.sample(W, g, nx: nx, ny: ny, nz: nz)
            return min(max((weight - 1) / 10, 0), 1)
        }
        var out = FusedMesh(vertices: mesh.vertices, faces: mesh.faces, confidence: conf,
                            cutHeight: top - neckCutCM / 100, up: upN)
        out.isPreview = true
        out.normals = MeshOps.fieldNormals(T, nx: nx, ny: ny, nz: nz, origin: origin, voxel: vs,
                                           vertices: mesh.vertices, extracted: mesh.vertices, faceNormals: out.vertexNormals())
        return out
    }

    /// mesh.closed_field on the GPU: unobserved -> solid where enclosed (Closing), Gaussian-blurred (fully where data is thin,
    /// by 1 - keep elsewhere), cut plane.
    private func closedField(cut: Double, minWeight: Float, prior: RadialMap?, sigmaVox: Double, keep: Float,
                             openVox: Double = 0, drapeVox: Double = 0, top: Double = 0) -> MTLBuffer? {
        let nx = Int(dims.x), ny = Int(dims.y), nz = Int(dims.z)
        let nv = nx * ny * nz
        guard let F = device.makeBuffer(length: nv * 4, options: .storageModeShared),
              let A = device.makeBuffer(length: nv * 4, options: .storageModeShared),
              let B = device.makeBuffer(length: nv * 4, options: .storageModeShared),
              let lib = try? device.makeLibrary(source: FusionShaders.source, options: nil),
              let queue = device.makeCommandQueue(), let cb = queue.makeCommandBuffer() else { return nil }
        func pipe(_ n: String) -> MTLComputePipelineState { try! device.makeComputePipelineState(function: lib.makeFunction(name: n)!) }

        // scipy.ndimage.gaussian_filter: radius int(4 sigma + 0.5), normalised taps
        let sigma = max(sigmaVox, 0.3)
        let radius = min(Int(4 * sigma + 0.5), 30)
        var taps = (-radius...radius).map { Float(exp(-0.5 * Double($0 * $0) / (sigma * sigma))) }
        let sum = taps.reduce(0, +)
        taps = taps.map { $0 / sum }

        let grid = MTLSize(width: nz, height: ny, depth: nx)
        let tg = MTLSize(width: 32, height: 4, depth: 1)
        var mwfw = SIMD2<Float>(minWeight, Closing.freeWeight)
        if let pr = prior {
            // person-shaped prior (ShapePrior / prior.py): F <- observed ? tsdf : P, then relax
            var rr = pr.r
            guard let R = device.makeBuffer(bytes: &rr, length: rr.count * 4, options: .storageModeShared) else { return nil }
            func f4(_ v: SIMD3<Double>, _ w: Double) -> SIMD4<Float> { SIMD4(Float(v.x), Float(v.y), Float(v.z), Float(w)) }
            func params(_ d: SIMD3<Int32>, _ h: Double) -> PriorGPU {
                PriorGPU(c_h0: f4(pr.centre, pr.h0), e1_dh: f4(pr.e1, pr.dh), up_scale: f4(pr.up, trunc),
                         e3_alpha: SIMD4(Float(pr.e3.x), Float(pr.e3.y), Float(pr.e3.z), ShapePrior.diffusionSteps(voxel: h).0),
                         dims_nh: SIMD4(d.x, d.y, d.z, Int32(pr.nh)),
                         mw_fw_nt: SIMD4(minWeight, Closing.freeWeight, Float(pr.nt), 0),
                         origin_voxel: f4(origin, h))
            }
            func relaxLoop(_ name: String, _ X: MTLBuffer, _ Y: MTLBuffer, _ n: Int, _ g: MTLSize, _ p: inout PriorGPU,
                           _ b2: MTLBuffer, _ b3: MTLBuffer, _ b4: MTLBuffer?) {
                let relax = pipe(name)
                for it in 0..<n {
                    let (src, dst) = it % 2 == 0 ? (X, Y) : (Y, X)
                    let er = cb.makeComputeCommandEncoder()!
                    er.setComputePipelineState(relax)
                    er.setBuffer(src, offset: 0, index: 0); er.setBuffer(dst, offset: 0, index: 1)
                    er.setBuffer(b2, offset: 0, index: 2); er.setBuffer(b3, offset: 0, index: 3)
                    if let b4 { er.setBuffer(b4, offset: 0, index: 4) }
                    er.setBytes(&p, length: MemoryLayout<PriorGPU>.size, index: 5)
                    er.dispatchThreads(g, threadsPerThreadgroup: tg)
                    er.endEncoding()
                }
            }
            let f = ShapePrior.relaxFactor(voxel: voxel)
            if f == 1 {
                var pp = params(dims, voxel)
                let e = cb.makeComputeCommandEncoder()!
                e.setComputePipelineState(pipe("prior_field"))
                e.setBuffer(tsdf, offset: 0, index: 0); e.setBuffer(weight, offset: 0, index: 1); e.setBuffer(R, offset: 0, index: 2)
                e.setBuffer(F, offset: 0, index: 3); e.setBuffer(B, offset: 0, index: 4)
                e.setBytes(&pp, length: MemoryLayout<PriorGPU>.size, index: 5)
                e.dispatchThreads(grid, threadsPerThreadgroup: tg)
                e.endEncoding()
                relaxLoop("prior_relax", F, A, ShapePrior.diffusionSteps(voxel: voxel).1, grid, &pp, B, tsdf, weight)
            } else {
                // cells of f^3 voxels (prior.fill_prior)
                let cd = SIMD3<Int32>(Int32((nx + f - 1) / f), Int32((ny + f - 1) / f), Int32((nz + f - 1) / f))
                let nc = Int(cd.x) * Int(cd.y) * Int(cd.z)
                guard let Fc = device.makeBuffer(length: nc * 4, options: .storageModePrivate),
                      let Ac = device.makeBuffer(length: nc * 4, options: .storageModePrivate),
                      let Pc = device.makeBuffer(length: nc * 4, options: .storageModePrivate),
                      let M = device.makeBuffer(length: nc, options: .storageModePrivate) else { return nil }
                let cgrid = MTLSize(width: Int(cd.z), height: Int(cd.y), depth: Int(cd.x))
                var pc = params(cd, voxel * Double(f))
                var dimsF = SIMD4<Int32>(Int32(nx), Int32(ny), Int32(nz), Int32(f))
                var cdims = SIMD4<Int32>(cd.x, cd.y, cd.z, 0)
                // template on the cells -> Pc, and the starting Fc
                let e = cb.makeComputeCommandEncoder()!
                e.setComputePipelineState(pipe("prior_template_grid"))
                e.setBuffer(R, offset: 0, index: 2); e.setBuffer(Fc, offset: 0, index: 3); e.setBuffer(Pc, offset: 0, index: 4)
                e.setBytes(&pc, length: MemoryLayout<PriorGPU>.size, index: 5)
                e.dispatchThreads(cgrid, threadsPerThreadgroup: tg)
                e.endEncoding()
                let ed = cb.makeComputeCommandEncoder()!
                ed.setComputePipelineState(pipe("prior_down"))
                ed.setBuffer(tsdf, offset: 0, index: 0); ed.setBuffer(weight, offset: 0, index: 1)
                ed.setBuffer(Fc, offset: 0, index: 2); ed.setBuffer(M, offset: 0, index: 3)
                ed.setBytes(&dimsF, length: 16, index: 4); ed.setBytes(&cdims, length: 16, index: 5); ed.setBytes(&mwfw, length: 8, index: 6)
                ed.dispatchThreads(cgrid, threadsPerThreadgroup: tg)
                ed.endEncoding()
                relaxLoop("relax_masked", Fc, Ac, ShapePrior.diffusionSteps(voxel: voxel * Double(f)).1, cgrid, &pc, Pc, M, nil)
                let eu = cb.makeComputeCommandEncoder()!
                eu.setComputePipelineState(pipe("prior_up"))
                eu.setBuffer(tsdf, offset: 0, index: 0); eu.setBuffer(weight, offset: 0, index: 1)
                eu.setBuffer(Fc, offset: 0, index: 2); eu.setBuffer(F, offset: 0, index: 3)
                eu.setBytes(&dimsF, length: 16, index: 4); eu.setBytes(&cdims, length: 16, index: 5); eu.setBytes(&mwfw, length: 8, index: 6)
                eu.dispatchThreads(grid, threadsPerThreadgroup: tg)
                eu.endEncoding()
                var pf = params(dims, voxel)
                relaxLoop("prior_relax_tpl", F, A, ShapePrior.fineSteps, grid, &pf, R, tsdf, weight)
            }
        } else {
            // which unobserved space is enclosed (closing.py): cells of ~4.5 mm, rays out to 25 cm
            let f = Closing.cellFactor(voxel)
            let cx = (nx + f - 1) / f, cy = (ny + f - 1) / f, cz = (nz + f - 1) / f
            guard let C = device.makeBuffer(length: cx * cy * cz, options: .storageModePrivate),
                  let H = device.makeBuffer(length: cx * cy * cz * 4, options: .storageModePrivate) else { return nil }
            let cgrid = MTLSize(width: cz, height: cy, depth: cx)
            var dimsF = SIMD4<Int32>(Int32(nx), Int32(ny), Int32(nz), Int32(f))
            var cdims = SIMD4<Int32>(Int32(cx), Int32(cy), Int32(cz), Int32((Closing.maxDistance / (Double(f) * voxel)).rounded()))
            var mwfwFrac = SIMD4<Float>(minWeight, Closing.freeWeight, Closing.enclosedFraction, 0)

            let ec = cb.makeComputeCommandEncoder()!
            ec.setComputePipelineState(pipe("classify_cells"))
            ec.setBuffer(tsdf, offset: 0, index: 0); ec.setBuffer(weight, offset: 0, index: 1); ec.setBuffer(C, offset: 0, index: 2)
            ec.setBytes(&dimsF, length: 16, index: 3); ec.setBytes(&mwfw, length: 8, index: 4)
            ec.dispatchThreads(cgrid, threadsPerThreadgroup: tg)
            ec.endEncoding()
            let ee = cb.makeComputeCommandEncoder()!
            ee.setComputePipelineState(pipe("enclosed_cells"))
            ee.setBuffer(C, offset: 0, index: 0); ee.setBuffer(H, offset: 0, index: 1)
            ee.setBytes(&cdims, length: 16, index: 2)
            ee.dispatchThreads(cgrid, threadsPerThreadgroup: tg)
            ee.endEncoding()
            let e0 = cb.makeComputeCommandEncoder()!
            e0.setComputePipelineState(pipe("closed_init"))
            e0.setBuffer(tsdf, offset: 0, index: 0); e0.setBuffer(weight, offset: 0, index: 1); e0.setBuffer(F, offset: 0, index: 2)
            e0.setBuffer(H, offset: 0, index: 3)
            e0.setBytes(&dimsF, length: 16, index: 4); e0.setBytes(&mwfwFrac, length: 16, index: 5)
            e0.dispatchThreads(grid, threadsPerThreadgroup: tg)
            e0.endEncoding()
        }

        let blur = pipe("blur_axis")
        var r = Int32(radius)
        for (axis, (src, dst)) in [(F, A), (A, B), (B, A)].enumerated() {
            var da = SIMD4<Int32>(Int32(nx), Int32(ny), Int32(nz), Int32(axis))
            let e = cb.makeComputeCommandEncoder()!
            e.setComputePipelineState(blur)
            e.setBuffer(src, offset: 0, index: 0); e.setBuffer(dst, offset: 0, index: 1)
            e.setBytes(&da, length: 16, index: 2); e.setBytes(&taps, length: taps.count * 4, index: 3)
            e.setBytes(&r, length: 4, index: 4)
            e.dispatchThreads(grid, threadsPerThreadgroup: tg)
            e.endEncoding()
        }

        var vp = VolGPU(originVoxel: SIMD4(Float(origin.x), Float(origin.y), Float(origin.z), Float(voxel)),
                        dims: SIMD4(dims.x, dims.y, dims.z, 0), params: SIMD4(Float(trunc), 64, 1, 0.5))
        let u = simd_normalize(up)
        var upCut = SIMD4<Float>(Float(u.x), Float(u.y), Float(u.z), Float(cut))
        var kp = keep
        let e2 = cb.makeComputeCommandEncoder()!
        e2.setComputePipelineState(pipe("blend_cut"))
        e2.setBuffer(F, offset: 0, index: 0); e2.setBuffer(A, offset: 0, index: 1); e2.setBuffer(weight, offset: 0, index: 2)
        e2.setBuffer(B, offset: 0, index: 3)
        e2.setBytes(&vp, length: MemoryLayout<VolGPU>.size, index: 4); e2.setBytes(&upCut, length: 16, index: 5)
        e2.setBytes(&kp, length: 4, index: 6)
        e2.setBuffer(tsdf, offset: 0, index: 7); e2.setBytes(&mwfw, length: 8, index: 8)
        e2.dispatchThreads(grid, threadsPerThreadgroup: tg)
        e2.endEncoding()
        // mesh.clean_thin: opening at openVox (max then min: removes flaps; a closing first,
        // min then max, is off: it filled real concave detail), B -> A -> F per operation, then
        // the result is used only near voxels that changed side (morph_select)
        var morphed = false
        for (r, modes) in [(openVox * MeshOps.closeFraction, [1, 0]), (openVox, [0, 1])] where r >= 0.5 {
            var ball = MeshOps.ball(radius: r)
            var nb = Int32(ball.count)
            let m = pipe("morph")
            for (mode, (src, dst)) in zip(modes, [(morphed ? F : B, A), (A, F)]) {
                var dm = SIMD4<Int32>(Int32(nx), Int32(ny), Int32(nz), Int32(mode))
                let e = cb.makeComputeCommandEncoder()!
                e.setComputePipelineState(m)
                e.setBuffer(src, offset: 0, index: 0); e.setBuffer(dst, offset: 0, index: 1)
                e.setBytes(&dm, length: 16, index: 2); e.setBytes(&ball, length: ball.count * 16, index: 3)
                e.setBytes(&nb, length: 4, index: 4)
                e.dispatchThreads(grid, threadsPerThreadgroup: tg)
                e.endEncoding()
            }
            morphed = true
        }
        // mesh.clean_thin: mark where the opening changed side (M), blur the opened field
        // (rounds the plateau "tablets" flat morphology leaves), use it only near M
        var R = morphed ? A : B
        if morphed {
            guard let M = device.makeBuffer(length: nv, options: .storageModePrivate) else { return nil }
            var d4 = SIMD4<Int32>(Int32(nx), Int32(ny), Int32(nz), 0)
            let em = cb.makeComputeCommandEncoder()!
            em.setComputePipelineState(pipe("sign_changed"))
            em.setBuffer(B, offset: 0, index: 0); em.setBuffer(F, offset: 0, index: 1); em.setBuffer(M, offset: 0, index: 2)
            em.setBytes(&d4, length: 16, index: 3)
            var tau = Float(0.5 * voxel / trunc)
            em.setBytes(&tau, length: 4, index: 4)
            em.dispatchThreads(grid, threadsPerThreadgroup: tg)
            em.endEncoding()
            var fm = F, out = A
            let tb = MeshOps.thinBlur * openVox
            if tb > 0 {
                let rd = min(Int(4 * tb + 0.5), 30)
                var bt = (-rd...rd).map { Float(exp(-0.5 * Double($0 * $0) / (tb * tb))) }
                let bs = bt.reduce(0, +)
                bt = bt.map { $0 / bs }
                var r32 = Int32(rd)
                for (axis, (src, dst)) in [(F, A), (A, F), (F, A)].enumerated() {
                    var da = SIMD4<Int32>(Int32(nx), Int32(ny), Int32(nz), Int32(axis))
                    let e = cb.makeComputeCommandEncoder()!
                    e.setComputePipelineState(blur)
                    e.setBuffer(src, offset: 0, index: 0); e.setBuffer(dst, offset: 0, index: 1)
                    e.setBytes(&da, length: 16, index: 2); e.setBytes(&bt, length: bt.count * 4, index: 3)
                    e.setBytes(&r32, length: 4, index: 4)
                    e.dispatchThreads(grid, threadsPerThreadgroup: tg)
                    e.endEncoding()
                }
                (fm, out, R) = (A, F, F)
            }
            var dr = SIMD4<Int32>(Int32(nx), Int32(ny), Int32(nz), 2)
            let e = cb.makeComputeCommandEncoder()!
            e.setComputePipelineState(pipe("morph_select"))
            e.setBuffer(B, offset: 0, index: 0); e.setBuffer(fm, offset: 0, index: 1); e.setBuffer(out, offset: 0, index: 2)
            e.setBytes(&dr, length: 16, index: 3); e.setBuffer(M, offset: 0, index: 4)
            e.dispatchThreads(grid, threadsPerThreadgroup: tg)
            e.endEncoding()
        }
        if drapeVox >= 0.5 {
            // mesh.drape: opening by n small balls each way, blur, blend in below the chin
            let (X, Y) = !morphed ? (A, F) : (R === A ? (B, F) : (A, B))
            let n = max(1, Int((drapeVox / 3).rounded()))
            var ball = MeshOps.ball(radius: drapeVox / Double(n))
            var nb = Int32(ball.count)
            let m = pipe("morph")
            var src = R, dst = X
            for mode in [0, 1] {
                for _ in 0..<n {
                    var dm = SIMD4<Int32>(Int32(nx), Int32(ny), Int32(nz), Int32(mode))
                    let e = cb.makeComputeCommandEncoder()!
                    e.setComputePipelineState(m)
                    e.setBuffer(src, offset: 0, index: 0); e.setBuffer(dst, offset: 0, index: 1)
                    e.setBytes(&dm, length: 16, index: 2); e.setBytes(&ball, length: ball.count * 16, index: 3)
                    e.setBytes(&nb, length: 4, index: 4)
                    e.dispatchThreads(grid, threadsPerThreadgroup: tg)
                    e.endEncoding()
                    (src, dst) = (dst, dst === X ? Y : X)
                }
            }
            let s = MeshOps.drapeBlur * drapeVox
            let rd = min(Int(4 * s + 0.5), 60)
            var dt = (-rd...rd).map { Float(exp(-0.5 * Double($0 * $0) / (s * s))) }
            let dsum = dt.reduce(0, +)
            dt = dt.map { $0 / dsum }
            var r32 = Int32(rd)
            for axis in 0..<3 {
                var da = SIMD4<Int32>(Int32(nx), Int32(ny), Int32(nz), Int32(axis))
                let e = cb.makeComputeCommandEncoder()!
                e.setComputePipelineState(blur)
                e.setBuffer(src, offset: 0, index: 0); e.setBuffer(dst, offset: 0, index: 1)
                e.setBytes(&da, length: 16, index: 2); e.setBytes(&dt, length: dt.count * 4, index: 3)
                e.setBytes(&r32, length: 4, index: 4)
                e.dispatchThreads(grid, threadsPerThreadgroup: tg)
                e.endEncoding()
                (src, dst) = (dst, dst === X ? Y : X)
            }
            var hb = SIMD4<Float>(Float(top - MeshOps.drapeFrom), Float(MeshOps.drapeFull - MeshOps.drapeFrom), 0, 0)
            let e = cb.makeComputeCommandEncoder()!
            e.setComputePipelineState(pipe("drape_blend"))
            e.setBuffer(R, offset: 0, index: 0); e.setBuffer(src, offset: 0, index: 1)
            e.setBytes(&vp, length: MemoryLayout<VolGPU>.size, index: 2); e.setBytes(&upCut, length: 16, index: 3)
            e.setBytes(&hb, length: 16, index: 4)
            e.dispatchThreads(grid, threadsPerThreadgroup: tg)
            e.endEncoding()
        }
        cb.commit()
        cb.waitUntilCompleted()
        return R
    }
}

/// A volume read back from disk (model/volume.bin): 8-bit distance and weight, LZ4-compressed (10x faster to save than LZFSE, 1.5x larger),
/// about 1/8 of the float volume before compression.
final class StoredVolume: FusedVolume {
    let device: MTLDevice
    let tsdf: MTLBuffer
    let weight: MTLBuffer
    let dims: SIMD3<Int32>
    let origin: SIMD3<Double>
    let voxel: Double
    let trunc: Double
    let up: SIMD3<Double>

    struct Header: Codable {
        var dims: [Int32]; var origin: [Double]; var voxel: Double; var trunc: Double; var up: [Double]
    }

    /// Bytes: "FCRV", UInt32 header length, header JSON, LZ4( Int8 tsdf * 127 | UInt8 weight * 4 ).
    static func encode(_ v: FusedVolume) throws -> Data {
        let n = Int(v.dims.x) * Int(v.dims.y) * Int(v.dims.z)
        let T = v.tsdf.contents().bindMemory(to: Float.self, capacity: n)
        let W = v.weight.contents().bindMemory(to: Float.self, capacity: n)
        var raw = Data(count: 2 * n)
        raw.withUnsafeMutableBytes { (b: UnsafeMutableRawBufferPointer) in
            let t = b.bindMemory(to: Int8.self)
            for i in 0..<n { t[i] = Int8(max(-127, min(127, (T[i] * 127).rounded()))) }
            let w = UnsafeMutableRawBufferPointer(rebasing: b[n...]).bindMemory(to: UInt8.self)
            for i in 0..<n { w[i] = UInt8(max(0, min(255, (W[i] * 4).rounded()))) }
        }
        let packed = try (raw as NSData).compressed(using: .lz4) as Data
        let h = Header(dims: [v.dims.x, v.dims.y, v.dims.z], origin: [v.origin.x, v.origin.y, v.origin.z],
                       voxel: v.voxel, trunc: v.trunc, up: [v.up.x, v.up.y, v.up.z])
        let hj = try JSONEncoder().encode(h)
        var out = Data("FCRV".utf8)
        withUnsafeBytes(of: UInt32(hj.count).littleEndian) { out.append(contentsOf: $0) }
        out.append(hj)
        out.append(packed)
        return out
    }

    static func unpack(_ data: Data) throws -> (Header, Data) {
        guard data.count > 8, data.prefix(4) == Data("FCRV".utf8) else { throw FusionError.message("not a Facer volume") }
        let hl = Int(data.subdata(in: 4..<8).withUnsafeBytes { $0.loadUnaligned(as: UInt32.self) }.littleEndian)
        guard hl < data.count - 8 else { throw CocoaError(.fileReadCorruptFile) }
        let h = try JSONDecoder().decode(Header.self, from: data.subdata(in: 8..<(8 + hl)))
        guard h.dims.count == 3, h.dims.allSatisfy({ (1...16384).contains($0) }),
              h.up.count == 3, h.origin.count == 3, h.voxel > 0, h.trunc > 0
        else { throw CocoaError(.fileReadCorruptFile) }
        let raw = try (data.subdata(in: (8 + hl)..<data.count) as NSData).decompressed(using: .lz4) as Data
        let n = Int(h.dims[0]) * Int(h.dims[1]) * Int(h.dims[2])
        guard raw.count == 2 * n else { throw CocoaError(.fileReadCorruptFile) }
        return (h, raw)
    }

    init(data: Data, device: MTLDevice? = nil) throws {
        let (h, raw) = try Self.unpack(data)
        let n = raw.count / 2
        guard let dev = device ?? MTLCreateSystemDefaultDevice(),
              let tb = dev.makeBuffer(length: n * 4, options: .storageModeShared),
              let wb = dev.makeBuffer(length: n * 4, options: .storageModeShared) else { throw FusionError.message("bad volume") }
        let T = tb.contents().bindMemory(to: Float.self, capacity: n)
        let W = wb.contents().bindMemory(to: Float.self, capacity: n)
        raw.withUnsafeBytes { (b: UnsafeRawBufferPointer) in
            let t = b.bindMemory(to: Int8.self)
            for i in 0..<n { T[i] = Float(t[i]) / 127 }
            let w = UnsafeRawBufferPointer(rebasing: b[n...]).bindMemory(to: UInt8.self)
            for i in 0..<n { W[i] = Float(w[i]) / 4 }
        }
        self.device = dev; tsdf = tb; weight = wb
        dims = SIMD3(h.dims[0], h.dims[1], h.dims[2])
        origin = SIMD3(h.origin[0], h.origin[1], h.origin[2])
        voxel = h.voxel; trunc = h.trunc
        up = SIMD3(h.up[0], h.up[1], h.up[2])
    }
}

// MARK: - marching cubes

/// Marching cubes without lookup tables: in each cell the surface's boundary loops are traced face
/// by face, then fanned into triangles. Every face decides its own ambiguous (saddle) case from its
/// four values alone, so the two cells sharing a face always agree, and every segment is directed
/// with the inside on a fixed side. Result: closed, manifold, consistently oriented (normals point
/// from negative to positive), vertices shared through the grid edges they lie on.
enum MarchingCubes {
    // corner c = (c & 1, (c >> 1) & 1, (c >> 2) & 1); edges as (corner a, corner b, axis)
    static let edges: [(Int, Int)] = [(0, 1), (2, 3), (4, 5), (6, 7),     // along x
                                      (0, 2), (1, 3), (4, 6), (5, 7),     // along y
                                      (0, 4), (1, 5), (2, 6), (3, 7)]     // along z
    /// Faces: corners counter-clockwise seen from outside the cube.
    static let faces: [[Int]] = [[0, 4, 6, 2], [1, 3, 7, 5],    // x = 0, x = 1
                                 [0, 1, 5, 4], [2, 6, 7, 3],    // y = 0, y = 1
                                 [0, 2, 3, 1], [4, 5, 7, 6]]    // z = 0, z = 1
    static let edgeOf: [[Int]] = {
        var m = [[Int]](repeating: [Int](repeating: -1, count: 8), count: 8)
        for (e, (a, b)) in edges.enumerated() { m[a][b] = e; m[b][a] = e }
        return m
    }()
    static let faceEdges: [[Int]] = faces.map { f in (0..<4).map { edgeOf[f[$0]][f[($0 + 1) % 4]] } }

    /// Isosurface F = 0 of a field that is negative inside, with an implicit 1-voxel border of +1
    /// (so the result is closed). F is indexed (i * ny + j) * nz + k. Positions: world metres.
    /// `observed` (same indexing): only cells whose 8 corners all have observed > 0 and lie inside
    /// the grid are meshed; the result is then open where that stops.
    static func extract(_ F: UnsafePointer<Float>, nx: Int, ny: Int, nz: Int,
                        origin: SIMD3<Double>, voxel: Double,
                        observed: UnsafePointer<Float>? = nil) -> (vertices: [SIMD3<Float>], faces: [SIMD3<UInt32>]) {
        let Nx = nx + 2, Ny = ny + 2, Nz = nz + 2      // padded grid points
        @inline(__always) func f(_ i: Int, _ j: Int, _ k: Int) -> Float {
            if i == 0 || j == 0 || k == 0 || i == Nx - 1 || j == Ny - 1 || k == Nz - 1 { return 1 }
            return F[((i - 1) * ny + (j - 1)) * nz + (k - 1)]
        }
        var vertices: [SIMD3<Float>] = []
        var tris: [SIMD3<UInt32>] = []
        let plane = Ny * Nz
        // vertex index per grid edge: x-edges leaving plane i; y- and z-edges in planes i and i + 1
        var xE = [Int32](repeating: -1, count: plane)
        var yA = [Int32](repeating: -1, count: plane), zA = [Int32](repeating: -1, count: plane)
        var yB = [Int32](repeating: -1, count: plane), zB = [Int32](repeating: -1, count: plane)
        let o = SIMD3<Float>(origin) - Float(voxel) * 0.5      // padded index p -> origin + (p - 1 + 0.5) * voxel
        let vsz = Float(voxel)
        let corner: [SIMD3<Int>] = (0..<8).map { SIMD3($0 & 1, ($0 >> 1) & 1, ($0 >> 2) & 1) }

        var v = [Float](repeating: 0, count: 8)
        var next = [Int](repeating: -1, count: 12)
        var vid = [Int32](repeating: -1, count: 12)
        var loop: [Int32] = []
        loop.reserveCapacity(12)
        for i in 0..<(Nx - 1) {
            for j in 0..<(Ny - 1) {
                for k in 0..<(Nz - 1) {
                    var mask = 0
                    for c in 0..<8 {
                        let val = f(i + (c & 1), j + ((c >> 1) & 1), k + ((c >> 2) & 1))
                        v[c] = val
                        if val < 0 { mask |= 1 << c }
                    }
                    if mask == 0 || mask == 255 { continue }
                    if let Wo = observed {
                        // padded index p -> grid index p - 1; the border is never observed
                        if i == 0 || j == 0 || k == 0 || i >= Nx - 2 || j >= Ny - 2 || k >= Nz - 2 { continue }
                        var seen = true
                        for c in 0..<8 where Wo[((i - 1 + (c & 1)) * ny + (j - 1 + ((c >> 1) & 1))) * nz + (k - 1 + ((c >> 2) & 1))] <= 0 {
                            seen = false
                            break
                        }
                        if !seen { continue }
                    }
                    @inline(__always) func neg(_ c: Int) -> Bool { (mask >> c) & 1 == 1 }
                    for e in 0..<12 { next[e] = -1; vid[e] = -1 }
                    var saddle = false
                    // directed segments per face: from the crossing entered outside -> inside (going
                    // counter-clockwise) to the one left inside -> outside
                    for (fi, fc) in faces.enumerated() {
                        let fe = faceEdges[fi]
                        var cross = 0
                        for q in 0..<4 where neg(fc[q]) != neg(fc[(q + 1) % 4]) { cross += 1 }
                        if cross == 2 {
                            var inE = -1, outE = -1
                            for q in 0..<4 where neg(fc[q]) != neg(fc[(q + 1) % 4]) {
                                if neg(fc[(q + 1) % 4]) { inE = fe[q] } else { outE = fe[q] }
                            }
                            next[inE] = outE
                        } else if cross == 4 {
                            saddle = true
                            // saddle: inside diagonal joined iff its corner product beats the other's
                            // (asymptotic decider; symmetric, so both cells sharing the face agree)
                            let n0 = neg(fc[0])
                            let pIn = n0 ? v[fc[0]] * v[fc[2]] : v[fc[1]] * v[fc[3]]
                            let pOut = n0 ? v[fc[1]] * v[fc[3]] : v[fc[0]] * v[fc[2]]
                            let cutInside = !(pIn > pOut)       // inside corners separated -> cut them off
                            for q in 0..<4 where neg(fc[q]) == cutInside {
                                let before = fe[(q + 3) % 4], after = fe[q]
                                if cutInside { next[before] = after } else { next[after] = before }
                            }
                        }
                    }
                    // vertices on crossing edges (shared with neighbouring cells)
                    for e in 0..<12 where next[e] >= 0 {
                        let (a, b) = edges[e]
                        let ca = corner[a]
                        let gi = i + ca.x, gj = j + ca.y, gk = k + ca.z
                        let slot = gj * Nz + gk
                        let axis = e / 4
                        var idx: Int32
                        if axis == 0 { idx = xE[slot] } else if ca.x == 0 { idx = axis == 1 ? yA[slot] : zA[slot] } else { idx = axis == 1 ? yB[slot] : zB[slot] }
                        if idx < 0 {
                            let t = v[a] / (v[a] - v[b])
                            var p = SIMD3<Float>(Float(gi), Float(gj), Float(gk))
                            p[axis] += t
                            idx = Int32(vertices.count)
                            vertices.append(o + p * vsz)
                            if axis == 0 { xE[slot] = idx } else if ca.x == 0 {
                                if axis == 1 { yA[slot] = idx } else { zA[slot] = idx }
                            } else {
                                if axis == 1 { yB[slot] = idx } else { zB[slot] = idx }
                            }
                        }
                        vid[e] = idx
                    }
                    // trace loops and fan them
                    for start in 0..<12 where next[start] >= 0 {
                        loop.removeAll(keepingCapacity: true)
                        var e = start
                        while next[e] >= 0 {
                            loop.append(vid[e])
                            let n = next[e]
                            next[e] = -1
                            e = n
                        }
                        if loop.count < 3 { continue }
                        if saddle && loop.count > 3 {
                            // a loop can visit a saddle face twice; a plain fan could then put a
                            // diagonal between two vertices of that face, which the neighbouring
                            // cell may use too. Fan around a centre vertex of this cell instead.
                            var c = SIMD3<Float>(0, 0, 0)
                            for q in loop { c += vertices[Int(q)] }
                            let ci = UInt32(vertices.count)
                            vertices.append(c / Float(loop.count))
                            for q in 0..<loop.count {
                                tris.append(SIMD3(ci, UInt32(loop[q]), UInt32(loop[(q + 1) % loop.count])))
                            }
                        } else {
                            for q in 1..<(loop.count - 1) {
                                tris.append(SIMD3(UInt32(loop[0]), UInt32(loop[q]), UInt32(loop[q + 1])))
                            }
                        }
                    }
                }
            }
            // move on to the next slab of cells
            swap(&yA, &yB); swap(&zA, &zB)
            for q in 0..<plane { yB[q] = -1; zB[q] = -1; xE[q] = -1 }
        }
        return (vertices, tris)
    }
}

// MARK: - mesh clean-up

enum MeshOps {
    typealias Mesh = (vertices: [SIMD3<Float>], faces: [SIMD3<UInt32>])

    static func signedVolume(_ m: Mesh) -> Double {
        var s = 0.0
        for f in m.faces {
            let a = SIMD3<Double>(m.vertices[Int(f.x)]), b = SIMD3<Double>(m.vertices[Int(f.y)]), c = SIMD3<Double>(m.vertices[Int(f.z)])
            s += simd_dot(a, simd_cross(b, c))
        }
        return s / 6
    }

    /// Keep the connected piece with the most observed area (area x confidence at face centres):
    /// never-seen pockets at the volume edge are solid too and can be bigger than the head.
    static func keepMostObserved(_ m: Mesh, confidence: (SIMD3<Float>) -> Float) -> Mesh {
        var parent = Array(0..<m.vertices.count)
        func find(_ x: Int) -> Int {
            var r = x
            while parent[r] != r { r = parent[r] }
            var y = x
            while parent[y] != r { let n = parent[y]; parent[y] = r; y = n }
            return r
        }
        for f in m.faces {
            let a = find(Int(f.x)), b = find(Int(f.y)), c = find(Int(f.z))
            parent[b] = a
            parent[find(c)] = a
        }
        var score: [Int: Double] = [:]
        for f in m.faces {
            let a = m.vertices[Int(f.x)], b = m.vertices[Int(f.y)], c = m.vertices[Int(f.z)]
            let area = Double(simd_length(simd_cross(b - a, c - a))) / 2
            score[find(Int(f.x)), default: 0] += area * Double(confidence((a + b + c) / 3))
        }
        guard score.count > 1, let best = score.max(by: { $0.value < $1.value })?.key else { return m }
        var remap = [Int32](repeating: -1, count: m.vertices.count)
        var verts: [SIMD3<Float>] = []
        var faces: [SIMD3<UInt32>] = []
        for f in m.faces where find(Int(f.x)) == best {
            var idx = SIMD3<UInt32>(0, 0, 0)
            for c in 0..<3 {
                let v = Int(f[c])
                if remap[v] < 0 { remap[v] = Int32(verts.count); verts.append(m.vertices[v]) }
                idx[c] = UInt32(remap[v])
            }
            faces.append(idx)
        }
        return (verts, faces)
    }

    /// Vertex neighbours in compressed rows: nbr[start[i] ..< start[i + 1]].
    struct Adjacency {
        var start: [Int]
        var nbr: [Int32]

        init(_ m: Mesh) {
            let n = m.vertices.count
            var pairs: [(Int32, Int32)] = []
            pairs.reserveCapacity(m.faces.count * 6)
            for f in m.faces {
                let a = Int32(f.x), b = Int32(f.y), c = Int32(f.z)
                pairs += [(a, b), (b, a), (b, c), (c, b), (c, a), (a, c)]
            }
            pairs.sort { $0.0 != $1.0 ? $0.0 < $1.0 : $0.1 < $1.1 }
            start = [Int](repeating: 0, count: n + 1)
            nbr = []
            nbr.reserveCapacity(pairs.count / 2)
            var last: (Int32, Int32) = (-1, -1)
            for p in pairs where !(p.0 == last.0 && p.1 == last.1) {
                nbr.append(p.1)
                start[Int(p.0) + 1] += 1
                last = p
            }
            for i in 0..<n { start[i + 1] += start[i] }
        }

        /// One umbrella step: v + factor[i] * (mean of neighbours - v).
        func step(_ v: [SIMD3<Float>], factor: (Int) -> Float) -> [SIMD3<Float>] {
            var out = v
            for i in 0..<v.count where start[i + 1] > start[i] {
                let f = factor(i)
                guard f != 0 else { continue }
                var s = SIMD3<Float>(0, 0, 0)
                for q in start[i]..<start[i + 1] { s += v[Int(nbr[q])] }
                out[i] = v[i] + f * (s / Float(start[i + 1] - start[i]) - v[i])
            }
            return out
        }
    }

    /// Laplacian smoothing that moves low-confidence (hole-filled) vertices only.
    static func smoothUnconfident(_ m: inout Mesh, _ adj: Adjacency, confidence: [Float], pinned: [Bool], iters: Int) {
        let alpha = (0..<m.vertices.count).map { pinned[$0] ? Float(0) : (1 - confidence[$0]) * 0.6 }
        var v = m.vertices
        for _ in 0..<iters { v = adj.step(v) { alpha[$0] } }
        m.vertices = v
    }

    /// Trilinear field value at continuous voxel coordinates.
    static func sample(_ F: UnsafePointer<Float>, _ g: SIMD3<Float>, nx: Int, ny: Int, nz: Int) -> Float {
        let x = min(max(g.x, 0), Float(nx - 1)), y = min(max(g.y, 0), Float(ny - 1)), z = min(max(g.z, 0), Float(nz - 1))
        let x0 = min(Int(x), nx - 2), y0 = min(Int(y), ny - 2), z0 = min(Int(z), nz - 2)
        let tx = x - Float(x0), ty = y - Float(y0), tz = z - Float(z0)
        func at(_ i: Int, _ j: Int, _ k: Int) -> Float { F[(i * ny + j) * nz + k] }
        let c00 = at(x0, y0, z0) * (1 - tz) + at(x0, y0, z0 + 1) * tz
        let c01 = at(x0, y0 + 1, z0) * (1 - tz) + at(x0, y0 + 1, z0 + 1) * tz
        let c10 = at(x0 + 1, y0, z0) * (1 - tz) + at(x0 + 1, y0, z0 + 1) * tz
        let c11 = at(x0 + 1, y0 + 1, z0) * (1 - tz) + at(x0 + 1, y0 + 1, z0 + 1) * tz
        return ((c00 * (1 - ty) + c01 * ty) * (1 - tx) + (c10 * (1 - ty) + c11 * ty) * tx)
    }

    /// Unit normals from the gradient of the field the mesh was extracted from (trilinear,
    /// central differences one voxel apart): smooth across triangles, like the live view's
    /// ray-cast shading. Where smoothing moved a vertex off the extracted surface the field no
    /// longer describes it, so the normal blends to the faces' (fully at half a voxel).
    static func fieldNormals(_ F: UnsafePointer<Float>, nx: Int, ny: Int, nz: Int, origin: SIMD3<Double>, voxel: Double,
                             vertices: [SIMD3<Float>], extracted: [SIMD3<Float>], faceNormals: [SIMD3<Float>]) -> [SIMD3<Float>] {
        let org = SIMD3<Float>(origin), vs = Float(voxel)
        func sample(_ g: SIMD3<Float>) -> Float {
            MeshOps.sample(F, g, nx: nx, ny: ny, nz: nz)
        }
        let out = UnsafeMutableBufferPointer<SIMD3<Float>>.allocate(capacity: vertices.count)
        defer { out.deallocate() }
        DispatchQueue.concurrentPerform(iterations: 16) { chunk in
            for i in (vertices.count * chunk / 16)..<(vertices.count * (chunk + 1) / 16) {
                let g = (vertices[i] - org) / vs - 0.5
                let grad = SIMD3(sample(g + SIMD3(1, 0, 0)) - sample(g - SIMD3(1, 0, 0)),
                                 sample(g + SIMD3(0, 1, 0)) - sample(g - SIMD3(0, 1, 0)),
                                 sample(g + SIMD3(0, 0, 1)) - sample(g - SIMD3(0, 0, 1)))
                let fn = faceNormals[i]
                let t = min(simd_length(vertices[i] - extracted[i]) / (0.5 * vs), 1)
                let n = simd_length(grad) > 1e-6 ? simd_normalize(simd_normalize(grad) * (1 - t) + fn * t) : fn
                (out.baseAddress! + i).initialize(to: n.x.isFinite ? n : fn)
            }
        }
        return Array(out)
    }

    /// Bilateral normal filtering (Zheng et al. 2011) and vertex update to the filtered normals
    /// (Sun et al. 2007); mesh.sculpt is the reference. Face normals are averaged over the faces
    /// sharing a vertex with each face, weighted by area, by distance (sigmaS) and by normal
    /// similarity (sigmaR on |n_i - n_j|): noise goes, creases stay.
    static func sculpt(_ m: inout Mesh, pinned: [Bool], iters: Int, sigmaS: Float = 0.0015, sigmaR: Float = 0.3) {
        let nv = m.vertices.count, nf = m.faces.count
        guard nf > 0 else { return }
        // vertex -> faces
        var ptr = [Int](repeating: 0, count: nv + 1)
        for f in m.faces { ptr[Int(f.x) + 1] += 1; ptr[Int(f.y) + 1] += 1; ptr[Int(f.z) + 1] += 1 }
        for i in 0..<nv { ptr[i + 1] += ptr[i] }
        var idx = [Int32](repeating: 0, count: ptr[nv])
        var fill = Array(ptr[0..<nv])
        for (fi, f) in m.faces.enumerated() {
            for v in [Int(f.x), Int(f.y), Int(f.z)] { idx[fill[v]] = Int32(fi); fill[v] += 1 }
        }
        var V = m.vertices
        let F = m.faces
        var N = [SIMD3<Float>](repeating: .zero, count: nf), C = N
        var A = [Float](repeating: 0, count: nf)
        func geometry() {
            V.withUnsafeBufferPointer { v in
            N.withUnsafeMutableBufferPointer { n in C.withUnsafeMutableBufferPointer { c in A.withUnsafeMutableBufferPointer { a in
                parallel(nf) { i in
                    let f = F[i]
                    let p = v[Int(f.x)], q = v[Int(f.y)], r = v[Int(f.z)]
                    let x = simd_cross(q - p, r - p)
                    let l = simd_length(x)
                    a[i] = 0.5 * l
                    n[i] = l > 0 ? x / l : .zero
                    c[i] = (p + q + r) / 3
                }
            } } }
            }
        }
        geometry()
        let s2 = 2 * sigmaS * sigmaS, r2 = 2 * sigmaR * sigmaR
        var M = N, out = N
        for _ in 0..<iters {
            M.withUnsafeBufferPointer { mm in C.withUnsafeBufferPointer { c in A.withUnsafeBufferPointer { a in
            idx.withUnsafeBufferPointer { ix in out.withUnsafeMutableBufferPointer { o in
                parallel(nf) { i in
                    let f = F[i]
                    var acc = SIMD3<Float>.zero
                    for v in [Int(f.x), Int(f.y), Int(f.z)] {
                        for q in ptr[v]..<ptr[v + 1] {
                            let g = Int(ix[q])
                            let d = c[i] - c[g], e = mm[i] - mm[g]
                            acc += a[g] * exp(-simd_length_squared(d) / s2 - simd_length_squared(e) / r2) * mm[g]
                        }
                    }
                    let l = simd_length(acc)
                    o[i] = l > 0 ? acc / l : mm[i]
                }
            } } } } }
            swap(&M, &out)
        }
        var W = V
        for _ in 0..<(10 + iters / 4) {
            geometry()
            V.withUnsafeBufferPointer { v in M.withUnsafeBufferPointer { mm in C.withUnsafeBufferPointer { c in
            A.withUnsafeBufferPointer { a in idx.withUnsafeBufferPointer { ix in W.withUnsafeMutableBufferPointer { w in
                parallel(nv) { i in
                    guard !pinned[i] else { w[i] = v[i]; return }
                    var acc = SIMD3<Float>.zero
                    var ws: Float = 0
                    for q in ptr[i]..<ptr[i + 1] {
                        let g = Int(ix[q])
                        acc += a[g] * mm[g] * simd_dot(mm[g], c[g] - v[i])
                        ws += a[g]
                    }
                    w[i] = ws > 0 ? v[i] + acc / ws : v[i]
                }
            } } } } } }
            swap(&V, &W)
        }
        m.vertices = V
    }

    /// Integer offsets within `radius` voxels (mesh.ball), without the centre.
    static func ball(radius r: Double) -> [SIMD4<Int32>] {
        let n = Int(r)
        var out: [SIMD4<Int32>] = []
        for i in -n...n { for j in -n...n { for k in -n...n where (i, j, k) != (0, 0, 0) && Double(i * i + j * j + k * k) <= r * r + 1e-9 {
            out.append(SIMD4(Int32(i), Int32(j), Int32(k), 0))
        } } }
        return out
    }

    static let sculptPolish = 5
    static let closeFraction = 0.0      // mesh.CLOSE_FRACTION
    static let thinBlur = 0.33          // mesh.THIN_BLUR (fraction of the opening radius)
    // mesh.DRAPE_FROM, DRAPE_FULL (metres below the crown), DRAPE_BLUR
    static let drapeFrom = 0.22, drapeFull = 0.26, drapeBlur = 0.75

    /// body(i) for i in 0..<n, in chunks across cores.
    static func parallel(_ n: Int, _ body: (Int) -> Void) {
        let chunks = min(64, max(1, n / 4096))
        DispatchQueue.concurrentPerform(iterations: chunks) { c in
            for i in (n * c / chunks)..<(n * (c + 1) / chunks) { body(i) }
        }
    }

    static func taubin(_ m: inout Mesh, _ adj: Adjacency, pinned: [Bool], iters: Int, lambda: Float = 0.5, mu: Float = -0.53) {
        var v = m.vertices
        for _ in 0..<iters {
            v = adj.step(v) { pinned[$0] ? 0 : lambda }
            v = adj.step(v) { pinned[$0] ? 0 : mu }
        }
        m.vertices = v
    }
}

// MARK: - export

extension FusedMesh {
    /// Copy in millimetres, z up, base on z = 0, centred in x/y (mesh.to_print_frame).
    func printFrameVertices() -> [SIMD3<Float>] {
        let z = up
        var x = abs(z.z) < 0.9 ? simd_cross(SIMD3<Double>(0, 0, 1), z) : SIMD3<Double>(1, 0, 0)
        x -= z * simd_dot(x, z)
        x = simd_normalize(x)
        let y = simd_cross(z, x)
        var out = vertices.map { p -> SIMD3<Float> in
            let q = SIMD3<Double>(p)
            return SIMD3<Float>(SIMD3(simd_dot(x, q), simd_dot(y, q), simd_dot(z, q)) * 1000)
        }
        let minZ = out.map(\.z).min() ?? 0
        var mean = SIMD2<Double>(0, 0)
        for p in out { mean += SIMD2(Double(p.x), Double(p.y)) }
        mean /= Double(max(out.count, 1))
        for i in out.indices { out[i] -= SIMD3(Float(mean.x), Float(mean.y), minZ) }
        return out
    }

    /// Binary STL in millimetres (print frame).
    func stlData() -> Data {
        let v = printFrameVertices()
        var d = Data(count: 80)
        func put<T>(_ x: T) { withUnsafeBytes(of: x) { d.append(contentsOf: $0) } }
        put(UInt32(faces.count).littleEndian)
        for f in faces {
            let a = v[Int(f.x)], b = v[Int(f.y)], c = v[Int(f.z)]
            let nrm = simd_normalize(simd_cross(b - a, c - a))
            for p in [nrm.x.isFinite ? nrm : .zero, a, b, c] {
                put(p.x.bitPattern.littleEndian); put(p.y.bitPattern.littleEndian); put(p.z.bitPattern.littleEndian)
            }
            put(UInt16(0))
        }
        return d
    }

    /// Binary PLY in world metres with per-vertex confidence and shading normal (same frame as
    /// reconstruct.py's head.ply).
    func plyData() -> Data {
        var d = Data("""
        ply
        format binary_little_endian 1.0
        comment Facer fused head, world frame, metres
        element vertex \(vertices.count)
        property float x
        property float y
        property float z
        property float confidence
        property float nx
        property float ny
        property float nz
        element face \(faces.count)
        property list uchar int vertex_indices
        end_header

        """.utf8)
        func put<T>(_ x: T) { withUnsafeBytes(of: x) { d.append(contentsOf: $0) } }
        let nrm = shadingNormals()
        for i in vertices.indices {
            let p = vertices[i], n = nrm[i]
            put(p.x.bitPattern.littleEndian); put(p.y.bitPattern.littleEndian); put(p.z.bitPattern.littleEndian)
            put(confidence[i].bitPattern.littleEndian)
            put(n.x.bitPattern.littleEndian); put(n.y.bitPattern.littleEndian); put(n.z.bitPattern.littleEndian)
        }
        for f in faces {
            put(UInt8(3)); put(Int32(f.x).littleEndian); put(Int32(f.y).littleEndian); put(Int32(f.z).littleEndian)
        }
        return d
    }

    /// Smooth per-vertex normals (area-weighted), world frame.
    func vertexNormals() -> [SIMD3<Float>] {
        var n = [SIMD3<Float>](repeating: .zero, count: vertices.count)
        for f in faces {
            let a = vertices[Int(f.x)], b = vertices[Int(f.y)], c = vertices[Int(f.z)]
            let fn = simd_cross(b - a, c - a)
            n[Int(f.x)] += fn; n[Int(f.y)] += fn; n[Int(f.z)] += fn
        }
        return n.map { simd_length($0) > 0 ? simd_normalize($0) : SIMD3(0, 1, 0) }
    }
}

// MARK: - reading back

extension FusedMesh {
    /// Reads a PLY written by plyData() (and only that layout).
    init?(ply d: Data, cutHeight: Double, up: SIMD3<Double>) {
        guard let end = d.range(of: Data("end_header\n".utf8)),
              let header = String(data: d.subdata(in: 0..<end.lowerBound), encoding: .utf8) else { return nil }
        var nv = 0, nf = 0, vprops = 0, inVertex = false
        for line in header.split(separator: "\n") {
            let w = line.split(separator: " ")
            if w.count == 3, w[0] == "element" {
                inVertex = w[1] == "vertex"
                if w[1] == "vertex" { nv = Int(w[2]) ?? 0 } else if w[1] == "face" { nf = Int(w[2]) ?? 0 }
            } else if inVertex, w.count == 3, w[0] == "property", w[1] == "float" {
                vprops += 1
            }
        }
        // 4 floats (x y z confidence) or, since normals were added, 7 (+ nx ny nz)
        guard vprops == 4 || vprops == 7 else { return nil }
        let stride = vprops * 4
        let start = end.upperBound
        guard nv > 0, nf > 0, d.count - start >= nv * stride + nf * 13 else { return nil }
        var v = [SIMD3<Float>](repeating: .zero, count: nv), c = [Float](repeating: 0, count: nv)
        var n: [SIMD3<Float>]? = vprops == 7 ? [SIMD3<Float>](repeating: .zero, count: nv) : nil
        var f = [SIMD3<UInt32>](repeating: .zero, count: nf)
        d.withUnsafeBytes { raw in
            let base = raw.baseAddress! + start
            func fl(_ o: Int) -> Float { Float(bitPattern: UInt32(littleEndian: (base + o).loadUnaligned(as: UInt32.self))) }
            for i in 0..<nv {
                let o = i * stride
                v[i] = SIMD3(fl(o), fl(o + 4), fl(o + 8))
                c[i] = fl(o + 12)
                if vprops == 7 { n![i] = SIMD3(fl(o + 16), fl(o + 20), fl(o + 24)) }
            }
            let fb = base + nv * stride
            for i in 0..<nf {
                let o = i * 13 + 1
                func ix(_ k: Int) -> UInt32 { UInt32(bitPattern: Int32(littleEndian: (fb + o + 4 * k).loadUnaligned(as: Int32.self))) }
                f[i] = SIMD3(ix(0), ix(1), ix(2))
            }
        }
        self.init(vertices: v, faces: f, confidence: c, cutHeight: cutHeight, up: up, normals: n)
    }
}
