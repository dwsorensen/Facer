import AVFoundation
import Accelerate

/// Which mouth shape each moment of a voice recording calls for. A small neural network reads
/// the spectrum (24 bands over 160 ms) and gives a probability for each of 15 mouth shapes every
/// 10 ms. It was trained by mac/visemes/train.py on words read by the Mac's system voices.
struct SpeechTrack {
    enum Viseme: Int, CaseIterable { case sil, pp, ff, th, dd, kk, ch, ss, rr, aa, e, i, o, u, ah }
    static let rate = 100.0
    static let count = Viseme.allCases.count

    /// Probabilities, `count` per frame.
    var shapes: [Float]
    /// Loudness, 0...1 over the 35 dB below the loudest passages.
    var level: [Float]
    var duration: Double
    var frames: Int { level.count }

    enum Failure: Error, CustomStringConvertible {
        case unreadable, silent, model
        var description: String {
            switch self {
            case .unreadable: return "Couldn’t read that audio file."
            case .silent: return "No voice found in that file."
            case .model: return "The speech model is missing from the app."
            }
        }
    }

    /// The file as mono samples at the given rate.
    static func samples(_ url: URL, rate: Double) throws -> [Float] {
        guard let file = try? AVAudioFile(forReading: url),
              let format = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: rate, channels: 1, interleaved: false),
              let converter = AVAudioConverter(from: file.processingFormat, to: format),
              let input = AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: AVAudioFrameCount(max(1, file.length))),
              (try? file.read(into: input)) != nil,
              let out = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(Double(file.length) * rate / file.processingFormat.sampleRate) + 4096)
        else { throw Failure.unreadable }
        var fed = false, error: NSError?
        converter.convert(to: out, error: &error) { _, status in
            if fed { status.pointee = .endOfStream; return nil }
            fed = true
            status.pointee = .haveData
            return input
        }
        guard error == nil, let data = out.floatChannelData, out.frameLength > 0 else { throw Failure.unreadable }
        return Array(UnsafeBufferPointer(start: data[0], count: Int(out.frameLength)))
    }

    private static let size = 512, hop = 160, bands = 24
    private static let context = [-8, -5, -3, -1, 0, 1, 3, 5, 8]
    private static let layers = [225, 128, 64, 15]

    // Must match visemes/feat.py exactly: the network was trained on those numbers.
    private static func features(_ x: [Float]) throws -> (f: [Float], level: [Float]) {
        let padded = [Float](repeating: 0, count: size / 2) + x + [Float](repeating: 0, count: size / 2)
        let frames = (padded.count - size) / hop + 1, bins = size / 2 + 1
        func mel(_ f: Float) -> Float { 1127 * log(1 + f / 700) }
        func inverse(_ m: Float) -> Float { 700 * (exp(m / 1127) - 1) }
        let edges = (0..<(bands + 2)).map { inverse(mel(80) + (mel(7600) - mel(80)) * Float($0) / Float(bands + 1)) }
        var bank = [Float](repeating: 0, count: bands * bins)
        for b in 0..<bands { for k in 0..<bins {
            let f = Float(k) * 16000 / Float(size)
            bank[b * bins + k] = max(0, min((f - edges[b]) / (edges[b + 1] - edges[b]), (edges[b + 2] - f) / (edges[b + 2] - edges[b + 1])))
        } }
        guard let setup = vDSP_create_fftsetup(9, FFTRadix(kFFTRadix2)) else { throw Failure.unreadable }
        defer { vDSP_destroy_fftsetup(setup) }
        let window = (0..<size).map { 0.5 - 0.5 * cos(2 * Float.pi * Float($0) / Float(size)) }
        var out = [Float](repeating: 0, count: frames * bands), db = [Float](repeating: 0, count: frames)
        var re = [Float](repeating: 0, count: size / 2), im = re, frame = window
        var power = [Float](repeating: 0, count: bins)
        for f in 0..<frames {
            padded.withUnsafeBufferPointer { vDSP_vmul($0.baseAddress! + f * hop, 1, window, 1, &frame, 1, vDSP_Length(size)) }
            re.withUnsafeMutableBufferPointer { R in im.withUnsafeMutableBufferPointer { I in
                var split = DSPSplitComplex(realp: R.baseAddress!, imagp: I.baseAddress!)
                frame.withUnsafeBufferPointer { $0.baseAddress!.withMemoryRebound(to: DSPComplex.self, capacity: size / 2) {
                    vDSP_ctoz($0, 2, &split, 1, vDSP_Length(size / 2)) } }
                vDSP_fft_zrip(setup, &split, 1, 9, FFTDirection(FFT_FORWARD))
                // The packed transform is twice the plain one; the first pair is DC and Nyquist.
                power[0] = R[0] * R[0] / 4; power[size / 2] = I[0] * I[0] / 4
                for k in 1..<(size / 2) { power[k] = (R[k] * R[k] + I[k] * I[k]) / 4 }
            } }
            db[f] = 10 * log10(power[3...].reduce(0, +) + 1e-9)
            for b in 0..<bands {
                var s: Float = 0
                vDSP_dotpr([Float](power), 1, Array(bank[b * bins ..< (b + 1) * bins]), 1, &s, vDSP_Length(bins))
                out[f * bands + b] = log(s + 1e-7)
            }
        }
        return (out, db)
    }

    static func analyze(_ url: URL) throws -> SpeechTrack {
        let x = try samples(url, rate: 16000)
        guard x.count > 4000 else { throw Failure.silent }
        guard let file = Bundle.main.url(forResource: "Visemes", withExtension: "bin"), let data = try? Data(contentsOf: file) else { throw Failure.model }
        let net = data.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
        guard net.count == zip(layers, layers.dropFirst()).reduce(0, { $0 + ($1.0 + 1) * $1.1 }) else { throw Failure.model }
        var (f, db) = try features(x)
        let frames = db.count, sorted = db.sorted()
        let rank = Float(frames - 1) * 0.98, r = Int(rank)
        let top = sorted[r] + (sorted[min(frames - 1, r + 1)] - sorted[r]) * (rank - Float(r))
        guard top > -45 else { throw Failure.silent }
        // Normalise to the recording's own average spectrum while it is loud.
        let loud = db.indices.filter { db[$0] > top - 35 }
        var mean = [Float](repeating: 0, count: bands)
        for i in loud { for b in 0..<bands { mean[b] += f[i * bands + b] } }
        mean = mean.map { $0 / Float(loud.count) }
        let all = mean.reduce(0, +) / Float(bands)
        var variance: Float = 0
        for i in loud { for b in 0..<bands { let d = f[i * bands + b] - all; variance += d * d } }
        let sd = sqrt(variance / Float(loud.count * bands))
        let width = bands + 1
        var g = [Float](repeating: 0, count: frames * width)
        for i in 0..<frames {
            for b in 0..<bands { g[i * width + b] = min(4, max(-4, (f[i * bands + b] - mean[b]) / sd)) }
            g[i * width + bands] = min(0.5, max(-3, (db[i] - top) / 20))
        }
        f = []
        var a = [Float](repeating: 0, count: frames * layers[0])
        for i in 0..<frames { for (k, c) in context.enumerated() {
            let j = min(frames - 1, max(0, i + c))
            for b in 0..<width { a[(i * context.count + k) * width + b] = g[j * width + b] }
        } }
        var offset = 0
        for l in 0..<(layers.count - 1) {
            let n = layers[l], m = layers[l + 1]
            var y = [Float](repeating: 0, count: frames * m)
            net.withUnsafeBufferPointer { W in
                vDSP_mmul(a, 1, W.baseAddress! + offset, 1, &y, 1, vDSP_Length(frames), vDSP_Length(m), vDSP_Length(n))
                for i in 0..<frames { for k in 0..<m {
                    let v = y[i * m + k] + W[offset + n * m + k]
                    y[i * m + k] = l < layers.count - 2 ? max(0, v) : v
                } }
            }
            offset += (n + 1) * m
            a = y
        }
        for i in 0..<frames {
            let row = i * count ..< (i + 1) * count, peak = a[row].max()!
            var s: Float = 0
            for k in row { a[k] = exp(a[k] - peak); s += a[k] }
            for k in row { a[k] /= s }
        }
        return SpeechTrack(shapes: a, level: db.map { min(1, max(0, ($0 - top + 35) / 35)) }, duration: Double(x.count) / 16000)
    }
}
