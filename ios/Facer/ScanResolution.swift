import AVFoundation

enum ScanResolution: String, CaseIterable {
    case standard, hd, ultra

    static let preference = "scanResolution"
    static var selected: Self {
        UserDefaults.standard.string(forKey: preference).flatMap(Self.init(rawValue:)) ?? .hd
    }
    var title: String {
        switch self { case .standard: return "Standard"; case .hd: return "HD"; case .ultra: return "4K" }
    }
    var width: Int {
        switch self { case .standard: return 640; case .hd: return 1920; case .ultra: return 3840 }
    }
    var height: Int { self == .standard ? 480 : width * 9 / 16 }
    var jpegQuality: Double { self == .standard ? 0.85 : 0.95 }
    var gridMM: Double {
        switch self { case .standard: return 1.5; case .hd: return 0.75; case .ultra: return 0.375 }
    }

    // Use only native RGB + depth pairs. Prefer an exact match, then the nearest
    // available width below the target. Never synthesize resolution by upscaling.
    func rank(videoWidth w: Int, height h: Int, depthPixels: Int) -> Int? {
        guard w > 0, h > 0, w <= width, h <= width, depthPixels > 0 else { return nil }
        return w * 100_000_000 + (h == height ? 10_000_000 : 0) + depthPixels
    }

    func formats(on device: AVCaptureDevice) -> (AVCaptureDevice.Format, AVCaptureDevice.Format)? {
        var best: (AVCaptureDevice.Format, AVCaptureDevice.Format)?
        var score = -1
        for video in device.formats {
            let subtype = CMFormatDescriptionGetMediaSubType(video.formatDescription)
            guard subtype == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange ||
                  subtype == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange,
                  video.videoSupportedFrameRateRanges.contains(where: { $0.maxFrameRate >= 24 && $0.minFrameRate <= 30 })
            else { continue }
            let size = CMVideoFormatDescriptionGetDimensions(video.formatDescription)
            for depth in video.supportedDepthDataFormats {
                let type = CMFormatDescriptionGetMediaSubType(depth.formatDescription)
                guard type == kCVPixelFormatType_DepthFloat16 || type == kCVPixelFormatType_DepthFloat32 else { continue }
                let d = CMVideoFormatDescriptionGetDimensions(depth.formatDescription)
                guard let candidate = rank(videoWidth: Int(size.width), height: Int(size.height),
                                           depthPixels: Int(d.width)*Int(d.height)), candidate > score else { continue }
                score = candidate
                best = (video, depth)
            }
        }
        return best
    }
}
