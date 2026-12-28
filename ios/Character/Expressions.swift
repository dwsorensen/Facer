import SceneKit
import Vision

enum Expression: String, CaseIterable {
    case neutral = "Neutral", smile = "Smile", frown = "Frown", angry = "Angry"
    case scared = "Scared", surprised = "Surprised", smirk = "Smirk", skeptical = "Skeptical"
    case disgust = "Disgust", delight = "Delight"

    // Displacements in millimetres for a 63 mm eye separation. jaw: how far the chin drops.
    struct Pose {
        var corner: Float = 0, widen: Float = 0, cheek: Float = 0
        var inner: Float = 0, outer: Float = 0, knit: Float = 0
        var lid: Float = 0, jaw: Float = 0, sneer: Float = 0
    }

    func pose(right: Bool) -> Pose {
        switch self {
        case .neutral: return Pose()
        case .smile: return Pose(corner: 12, widen: 4, cheek: 3, outer: 1, lid: -0.8)
        case .frown: return Pose(corner: -7, widen: -1, inner: 6, outer: -2, knit: 2, lid: -1)
        case .angry: return Pose(corner: -3, widen: 2, cheek: 1, inner: -6, outer: 3, knit: 4, lid: -1.6, sneer: 2)
        case .scared: return Pose(corner: -5, widen: 4, inner: 9, outer: 2, knit: 3, lid: 2.4, jaw: 5)
        case .surprised: return Pose(widen: -5, inner: 9, outer: 9, lid: 2.7, jaw: 10)
        case .smirk: return right ? Pose(corner: 9, widen: 3, cheek: 3, lid: -1) : Pose(outer: 3)
        case .skeptical: return right ? Pose(corner: -3, inner: 4, outer: 9) : Pose(inner: -3, knit: 2, lid: -1.5)
        case .disgust: return Pose(corner: -3, cheek: 3, inner: -3, knit: 2, lid: -2, sneer: right ? 6 : 3)
        case .delight: return Pose(corner: 14, widen: 5, cheek: 5, inner: 3, outer: 5, lid: -2, jaw: 4)
        }
    }

    // The preset as one displacement per handle, in face millimetres.
    func handles() -> [SIMD3<Float>] {
        var d = [SIMD3<Float>](repeating: .zero, count: FaceHandle.count)
        for (s, q) in [(Float(1), pose(right: true)), (Float(-1), pose(right: false))] {
            let side = s > 0 ? FaceHandle.Side.left : .right
            d[FaceHandle.mouth(side).rawValue] = [s * q.widen, q.corner, -0.65 * q.widen]
            d[FaceHandle.cheek(side).rawValue] = [s * 0.35 * q.cheek, q.cheek, 0.65 * q.cheek]
            d[FaceHandle.browInner(side).rawValue] = [-s * q.knit, q.inner, 0.5 * q.knit]
            d[FaceHandle.browOuter(side).rawValue] = [-s * q.knit, q.outer, 0.5 * q.knit]
            d[FaceHandle.lid(side).rawValue] = [0, q.lid, 0]
            d[FaceHandle.nose(side).rawValue] = [0, q.sneer, 0]
            d[FaceHandle.chin.rawValue].y -= q.jaw / 2
            // A sneer lifts the upper lip on its side.
            let outer = s > 0 ? FaceHandle.upperLeftOuter : .upperRightOuter
            let inner = s > 0 ? FaceHandle.upperLeftInner : .upperRightInner
            d[outer.rawValue].y += 0.5 * q.sneer
            d[inner.rawValue].y += 0.35 * q.sneer
        }
        return d
    }
}

// The control points of the expression rig. Face +x is the subject's left (image right in a
// front view). Each handle drags the skin around it with a smooth falloff. The chin swings the
// jaw about a hinge in front of the ears; the lip handles move one lip each.
enum FaceHandle: Int, CaseIterable {
    case mouthLeft, mouthRight, cheekLeft, cheekRight, browInnerLeft, browInnerRight
    case browOuterLeft, browOuterRight, lidLeft, lidRight, noseLeft, noseRight, chin
    case upperLeftOuter, upperLeftInner, upperCenter, upperRightInner, upperRightOuter
    case lowerLeftOuter, lowerLeftInner, lowerCenter, lowerRightInner, lowerRightOuter

    enum Side: Int { case left = 0, right = 1 }

    static let count = allCases.count
    static func mouth(_ s: Side) -> FaceHandle { s == .left ? .mouthLeft : .mouthRight }
    static func cheek(_ s: Side) -> FaceHandle { s == .left ? .cheekLeft : .cheekRight }
    static func browInner(_ s: Side) -> FaceHandle { s == .left ? .browInnerLeft : .browInnerRight }
    static func browOuter(_ s: Side) -> FaceHandle { s == .left ? .browOuterLeft : .browOuterRight }
    static func lid(_ s: Side) -> FaceHandle { s == .left ? .lidLeft : .lidRight }
    static func nose(_ s: Side) -> FaceHandle { s == .left ? .noseLeft : .noseRight }

    static let upper: [FaceHandle] = [.upperLeftOuter, .upperLeftInner, .upperCenter, .upperRightInner, .upperRightOuter]
    static let lower: [FaceHandle] = [.lowerLeftOuter, .lowerLeftInner, .lowerCenter, .lowerRightInner, .lowerRightOuter]
    /// Where the lip handles sit across the mouth, as a fraction of the half-width (+: subject's left).
    static let lipSpan: [Float] = [0.72, 0.36, 0, -0.36, -0.72]
    /// How much each lip handle takes part in a whole-lip motion.
    static let lipProfile: [Float] = [0.55, 0.9, 1, 0.9, 0.55]

    var isLip: Bool { rawValue >= FaceHandle.upperLeftOuter.rawValue }

    var name: String {
        switch self {
        case .mouthLeft: return "Left mouth corner"
        case .mouthRight: return "Right mouth corner"
        case .cheekLeft: return "Left cheek"
        case .cheekRight: return "Right cheek"
        case .browInnerLeft: return "Left inner brow"
        case .browInnerRight: return "Right inner brow"
        case .browOuterLeft: return "Left outer brow"
        case .browOuterRight: return "Right outer brow"
        case .lidLeft: return "Left upper lid"
        case .lidRight: return "Right upper lid"
        case .noseLeft: return "Left nostril"
        case .noseRight: return "Right nostril"
        case .chin: return "Jaw"
        case .upperLeftOuter: return "Upper lip, left"
        case .upperLeftInner: return "Upper lip, left of centre"
        case .upperCenter: return "Upper lip, centre"
        case .upperRightInner: return "Upper lip, right of centre"
        case .upperRightOuter: return "Upper lip, right"
        case .lowerLeftOuter: return "Lower lip, left"
        case .lowerLeftInner: return "Lower lip, left of centre"
        case .lowerCenter: return "Lower lip, centre"
        case .lowerRightInner: return "Lower lip, right of centre"
        case .lowerRightOuter: return "Lower lip, right"
        }
    }
}

struct FaceRig {
    typealias Point = SIMD3<Float>
    typealias XY = SIMD2<Float>
    let origin: Point
    let axes: simd_float3x3
    let scale: Float
    let mouth: XY
    let halfWidth: Float
    let brow: XY
    /// The crease between the lips.
    let seam: LipSeam
    /// The lips part between these x positions; the corners stay joined.
    let cutLo: Float, cutHi: Float
    /// The jaw turns about the face x axis through this point.
    let hinge: Point
    /// The subject's left eye, then the right; empty if they couldn't be traced.
    let eyes: [EyeFit]

    // A separate orthographic camera keeps landmark fitting independent of orbit and zoom.
    static func fit(mesh: FusedMesh, photo: PhotoPaint.Surface?, front: Point) throws -> FaceRig? {
        let scene = ModelScene(mesh: mesh)
        scene.showPhoto(photo)
        scene.setView(azimuth: 0, elevation: 0)
        let half: Float = 0.17
        scene.cameraNode.camera?.usesOrthographicProjection = true
        scene.cameraNode.camera?.orthographicScale = Double(half)
        let size = 768
        guard let image = scene.snapshot(width: size, height: size) else { return nil }
        let face = try Closeup.detect(image, .constellationNotDefined)
        guard let left = face["leftEye"], let right = face["rightEye"], let lips = face["outer"],
              let lb = face["leftBrow"], let rb = face["rightBrow"],
              [left,right,lips,lb,rb].allSatisfy({ !$0.isEmpty }) else { return nil }
        func points(_ region: [XY]) -> [XY] { region.map { ($0 * 2 - 1) * half } }
        func center(_ region: [XY]) -> XY { points(region).reduce(.zero,+) / Float(region.count) }
        let a = center(left), b = center(right), mid = (a + b) / 2
        let width = simd_distance(a,b)
        guard (0.035...0.09).contains(width) else { return nil }
        let scale = width / 63
        let x = (b.x > a.x ? b - a : a - b) / width
        let y = XY(-x.y,x.x)
        func local(_ p: XY) -> XY { XY(simd_dot(p-mid,x),simd_dot(p-mid,y)) / scale }
        let mouth = local(center(lips))
        let outer = points(lips).map(local)
        let radius = outer.map { abs($0.x - mouth.x) }.max() ?? 0
        guard (-105 ... -38).contains(mouth.y), (12...46).contains(radius) else { return nil }
        let brows = [local(center(lb)),local(center(rb))]
        let brow = XY((abs(brows[0].x)+abs(brows[1].x))/2, (brows[0].y+brows[1].y)/2)
        let horizontal = simd_cross(scene.up,front)
        func world(_ p: XY) -> Point { horizontal * p.x + scene.up * p.y }
        let axes = simd_float3x3(columns: (world(x),world(y),front))
        let base = scene.target + world(mid)
        // Estimate face depth at the lips. Reject geometry behind the face (hair, neck).
        var depths = [Float]()
        for v in mesh.vertices {
            let p = axes.transpose * (v-base) / scale
            if abs(p.x-mouth.x) < 9 && abs(p.y-mouth.y) < 6 { depths.append(p.z) }
        }
        guard depths.count > 5 else { return nil }
        depths.sort()
        let origin = base + front * (depths[depths.count * 4 / 5] * scale)

        // Trace the lip line and the lids in close-up views of the photo.
        guard let leftCorner = outer.max(by: { $0.x < $1.x }),
              let rightCorner = outer.min(by: { $0.x < $1.x }) else { return nil }
        let inverse = axes.transpose
        let depth = DepthMap(mesh.vertices.map { inverse * ($0 - origin) / scale })
        func view(_ c: XY, _ half: Float) -> Closeup? {
            Closeup(scene, origin: origin, axes: axes, scale: scale, center: c, half: half, size: 1400)
        }
        guard let whole = view(XY(0, -20), 105), let close = view(mouth, 42) else { return nil }
        let marks = whole.landmarks()
        var guide = [leftCorner, rightCorner]
        if let inner = marks["inner"], inner.count > 2 { guide += inner + inner }
        else if let inner = face["inner"], inner.count > 2 { guide += points(inner).map(local) }
        else { guide.append(mouth) }
        let parabola = Self.parabola(guide, about: mouth.x)
        // The lips part a little beyond the landmark corners.
        let cutHi = leftCorner.x + 1.2, cutLo = rightCorner.x - 1.2
        guard cutHi - cutLo > 15 else { return nil }
        let seam = LipSeam.find(close, depth: depth, from: cutLo - 5, to: cutHi + 5, guess: parabola)
        var eyes = [EyeFit]()
        for side in [Float(1), -1] {   // the subject's left eye first
            guard let set = [marks["leftEye"], marks["rightEye"]].compactMap({ $0 })
                .first(where: { !$0.isEmpty && $0.map(\.x).reduce(0, +) * side > 0 }),
                  let zoom = view(set.reduce(.zero, +) / Float(set.count), 22) else { continue }
            let pupil = [marks["leftPupil"], marks["rightPupil"]].compactMap { $0?.first }.first { $0.x * side > 0 }
            if let eye = EyeFit.find(zoom, landmarks: set, pupil: pupil, depth: depth) { eyes.append(eye) }
        }
        if eyes.count < 2 { eyes = [] }
        let hinge = Point(mouth.x, mouth.y + 42, -88)
        return FaceRig(origin: origin, axes: axes, scale: scale, mouth: mouth, halfWidth: radius, brow: brow,
                       seam: seam, cutLo: cutLo, cutHi: cutHi, hinge: hinge, eyes: eyes)
    }

    /// Least-squares y = c0 + c1 (x - x0) + c2 (x - x0)^2.
    private static func parabola(_ p: [XY], about x0: Float) -> (Float) -> Float {
        var m = simd_double3x3(), r = SIMD3<Double>()
        for q in p {
            let t = Double(q.x - x0)
            let v = SIMD3<Double>(1, t, t * t)
            m += simd_double3x3(columns: (v * v.x, v * v.y, v * v.z))
            r += v * Double(q.y)
        }
        guard abs(m.determinant) > 1e-9 else {
            let mean = p.map(\.y).reduce(0, +) / Float(max(1, p.count))
            return { _ in mean }
        }
        let c = m.inverse * r
        return { x in let t = Double(x - x0); return Float(c.x + c.y * t + c.z * t * t) }
    }

    func world(_ p: Point) -> Point { origin + axes * p * scale }

    // The point (in face millimetres) each handle sits on before it moves.
    func anchors() -> [XY] {
        let peak = halfWidth * 1.22, top = max(15, brow.y)
        var a = [XY](repeating: .zero, count: FaceHandle.count)
        for (s, side) in [(Float(1), FaceHandle.Side.left), (-1, .right)] {
            a[FaceHandle.mouth(side).rawValue] = XY(mouth.x + s * peak, mouth.y)
            a[FaceHandle.cheek(side).rawValue] = XY(s * 41, -27)
            a[FaceHandle.browInner(side).rawValue] = XY(s * max(9, brow.x - 16), top)
            a[FaceHandle.browOuter(side).rawValue] = XY(s * (brow.x + 16), top)
            a[FaceHandle.lid(side).rawValue] = XY(s * 31.5, 6)
            a[FaceHandle.nose(side).rawValue] = XY(s * 14, mouth.y + 15)
        }
        a[FaceHandle.chin.rawValue] = XY(mouth.x, seam.y(mouth.x) - 27)
        for (i, u) in FaceHandle.lipSpan.enumerated() {
            let x = mouth.x + u * (u >= 0 ? cutHi - mouth.x : mouth.x - cutLo)
            a[FaceHandle.upper[i].rawValue] = XY(x, seam.y(x) + 4.5)
            a[FaceHandle.lower[i].rawValue] = XY(x, seam.y(x) - 5.5)
        }
        return a
    }

    /// The tag a handle's anchor point is evaluated with.
    func anchorTag(_ k: Int) -> VertexTag {
        let h = FaceHandle(rawValue: k)!
        if FaceHandle.upper.contains(h) { return VertexTag(lower: 0) }
        if FaceHandle.lower.contains(h) || h == .chin { return VertexTag(lower: 1) }
        return VertexTag()
    }

    /// 0 above the lip line, 1 below it (the jaw side). Hard labels from the cut apply up to the
    /// corners, where FaceField spreads the step over the skin around them.
    func lowerness(_ p: Point, _ tag: VertexTag) -> Float {
        if !tag.lower.isNaN { return tag.lower }
        let out = max(0, p.x - cutHi, cutLo - p.x)
        let width = 1.2 + 0.5 * out
        return smoothstep((seam.y(p.x) - p.y) / (2 * width) + 0.5)
    }

    /// How much of the jaw's swing a point takes. Along the lips it follows an oval: all of it at
    /// the middle of the lower lip, none at the middle of the upper, a bit under half at the
    /// corners, so an open mouth is round rather than a slot.
    func jawShare(_ p: Point, _ tag: VertexTag) -> Float {
        let corner: Float = 0.40
        let below = seam.y(p.x) - p.y
        let dx = p.x - mouth.x, half = dx >= 0 ? cutHi - mouth.x : mouth.x - cutLo
        let u = min(1, abs(dx) / half)
        guard !tag.lower.isNaN else {
            // Beyond the corners, or away from the lips.
            if u >= 1 { return smoothstep(below / 32 + corner) }
            return below > 0 ? 1 : 0
        }
        let oval: Float = sqrt(max(0, 1 - powf(u, 2.3)))
        let low: Float = corner + (1 - corner) * oval
        let high: Float = corner * (1 - oval)
        if tag.interior { // the inside follows its lip at the edge, its own jaw deeper in
            let edge: Float = tag.lower * low + (1 - tag.lower) * high
            let deep: Float = tag.lower == 0.5 ? edge : tag.lower
            return edge + (deep - edge) * (1 - tag.lip)
        }
        if tag.lower > 0.5 {
            let t: Float = smoothstep(below / 18)
            return low + (1 - low) * t
        }
        let t: Float = smoothstep(-below / 16)
        return high * (1 - t)
    }

    // How strongly each handle moves the face point p (millimetres). The displacement of p is
    // the sum of weight times handle displacement, then the jaw rotation scaled by the returned
    // jaw weight. Left and right fields blend across the midline so one-sided poses stay smooth.
    @discardableResult
    func weights(_ p: Point, _ tag: VertexTag = VertexTag(), into w: inout [Float]) -> Float {
        let x = abs(p.x), y = p.y
        func falloff(_ x: Float, _ y: Float, _ w: Float, _ h: Float) -> Float {
            let u = x/w, v = y/h
            return expf(-0.5 * (u*u + v*v))
        }
        let left = smoothstep((p.x + 8) / 16), right = 1 - left
        let depth = smoothstep((p.z + 68) / 38)
        let mx = p.x - mouth.x, my = y - mouth.y
        let peak = halfWidth * 1.22
        let cheek = falloff(x-41, y+27, 18, 19)
        let eye = falloff(x-31.5, y, 14, 6)
        let arch = falloff(x-brow.x, y-max(15,brow.y), 22, 8) * (1 - eye)
        let tilt = min(1, max(0, (x-brow.x+16)/32))
        let lid = eye * (y/7)
        let nose = falloff(x-14, my-15, 10, 12)
        func pair(_ i: Int, _ value: Float) {
            w[i] = value * left * depth
            w[i+1] = value * right * depth
        }
        let interior: Float = tag.interior ? 0 : 1
        w[0] = falloff(mx-peak, my, 14, 14) * depth
        w[1] = falloff(mx+peak, my, 14, 14) * depth
        pair(2, cheek * interior)
        pair(4, arch * (1 - tilt) * interior)
        pair(6, arch * tilt * interior)
        pair(8, lid * interior)
        pair(10, nose * interior)

        // The jaw: everything below the lip line, in front of the hinge, above the throat.
        let low = lowerness(p, tag)
        let share = jawShare(p, tag)
        let lateral = 1 - smoothstep((abs(mx) - 34) / 26)
        let neck = smoothstep((p.y - (mouth.y - 95)) / 25)
        let back = smoothstep((p.z - hinge.z + 5) / 35)
        let jaw = share * lateral * neck * back
        w[12] = jaw

        // The lips: five handles across each lip, a partition of unity along the mouth, each lip
        // only on its own side of the crease.
        for i in 13..<FaceHandle.count { w[i] = 0 }
        let half = mx >= 0 ? max(5, cutHi - mouth.x) : max(5, mouth.x - cutLo)
        let u = mx / half
        let ex = 1 - smoothstep((abs(u) - 0.8) / 0.45)
        if ex > 0 {
            let dy = p.y - seam.y(p.x)
            let front = tag.interior ? tag.lip : smoothstep((p.z + 26) / 10)
            func gauss(_ d: Float, _ s: Float) -> Float { expf(-0.5 * (d / s) * (d / s)) }
            let eu = (1 - low) * gauss(max(0, dy - 6), 7) * ex * front
            let el = low * gauss(max(0, -dy - 7), 7) * ex * front
            if eu > 1e-5 || el > 1e-5 {
                var raw: (Float, Float, Float, Float, Float) = (0, 0, 0, 0, 0)
                func r(_ s: Float) -> Float { gauss(u - s, 0.26) }
                raw = (r(0.72), r(0.36), r(0), r(-0.36), r(-0.72))
                let sum = max(1e-6, raw.0 + raw.1 + raw.2 + raw.3 + raw.4)
                let n = [raw.0, raw.1, raw.2, raw.3, raw.4].map { $0 / sum }
                for i in 0..<5 {
                    w[13 + i] = n[i] * eu
                    w[18 + i] = n[i] * el
                }
            }
        }
        return jaw
    }

    /// Jaw rotation (radians) for a pose: the chin handle's drop over its distance from the hinge.
    func jawAngle(_ pose: [Point]) -> Float {
        let chin = anchors()[FaceHandle.chin.rawValue]
        let lever = max(40, simd_length(SIMD2(chin.y - hinge.y, 0 - hinge.z)))
        return max(-0.05, -pose[FaceHandle.chin.rawValue].y / lever)
    }

    /// Turn q (relative to the hinge) about face x by angle a; positive opens the mouth.
    static func rotate(_ q: Point, _ a: Float) -> Point {
        let c = cosf(a), s = sinf(a)
        return Point(q.x, q.y * c - q.z * s, q.y * s + q.z * c)
    }
}

