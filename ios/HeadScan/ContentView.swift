// Main screen. The screen faces the person being scanned, so it shows big, simple things
// they can read (distance, progress ring) and large buttons for the operator.

import AVFoundation
import SwiftUI

struct ContentView: View {
    @StateObject private var capture = CaptureController()
    @Environment(\.scenePhase) private var scenePhase
    @State private var mode: ScanGuide.Mode = .orbit
    @State private var showDepth = false
    @State private var selfie: SelfieItem?
    @State private var showScans = false
    @State private var grabbing = false

    /// Two loops make a full scan.
    private var targetDegrees: Double { 360 * Double(capture.guide.loops) }

    var body: some View {
        ZStack {
            CameraPreview(capture: capture)
                .ignoresSafeArea()
            if showDepth, let img = capture.depthImage {
                GeometryReader { geo in
                    Image(decorative: img, scale: 1)
                        .resizable()
                        .scaledToFill()
                        .frame(width: geo.size.width, height: geo.size.height)
                        .clipped()
                }
                .ignoresSafeArea()
            }
            Rectangle()
                .fill((capture.inRange ? Color.green : Color.orange).opacity(showDepth ? 0 : 0.18))
                .ignoresSafeArea()
                .allowsHitTesting(false)

            VStack(spacing: 14) {
                topBar
                distanceReadout
                if capture.isRecording { progressRing }
                Spacer()
                if let s = capture.lastSummary, !capture.isRecording { summaryCard(s) }
                controls
            }
            .padding(.vertical, 24)
        }
        .onAppear {
            UIApplication.shared.isIdleTimerDisabled = true
            capture.start()
        }
        .onDisappear { capture.stop() }
        .onChange(of: scenePhase) { _, phase in
            if phase == .active { capture.resume() }
        }
        .onChange(of: showDepth) { _, on in capture.setDepthView(on) }
        .fullScreenCover(item: $selfie) { item in SelfieView(snapshot: item.snapshot, title: item.title) }
        .sheet(isPresented: $showScans) { ScansView() }
    }

    // MARK: pieces

    private var topBar: some View {
        HStack {
            Text(capture.isRecording ? "Hold still" : "HeadScan")
                .font(.system(size: 36, weight: .bold))
            Spacer()
            Picker("View", selection: $showDepth) {
                Image(systemName: "camera").tag(false)
                Image(systemName: "cube.transparent").tag(true)
            }
            .pickerStyle(.segmented)
            .frame(width: 110)
        }
        .padding(.horizontal)
    }

    private var distanceReadout: some View {
        Text(capture.distanceText)
            .font(.system(size: 64, weight: .heavy, design: .rounded))
            .monospacedDigit()
            .foregroundStyle(capture.inRange ? Color.green : Color.orange)
            .shadow(color: .black.opacity(0.6), radius: 6)
    }

    private var progressRing: some View {
        let f = min(capture.progressDegrees / targetDegrees, 1)
        return ZStack {
            Circle().stroke(Color.white.opacity(0.2), lineWidth: 14)
            Circle()
                .trim(from: 0, to: f)
                .stroke(f >= 1 ? Color.green : Color.cyan, style: StrokeStyle(lineWidth: 14, lineCap: .round))
                .rotationEffect(.degrees(-90))
                .animation(.easeOut(duration: 0.2), value: f)
            VStack(spacing: 2) {
                Text("\(Int(capture.progressDegrees))°").font(.title.bold().monospacedDigit())
                Text("\(capture.savedFrames) frames").font(.caption.monospacedDigit())
            }
        }
        .frame(width: 150, height: 150)
        .shadow(color: .black.opacity(0.5), radius: 6)
    }

    private func summaryCard(_ s: ScanSummary) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("Scan saved").font(.headline)
            Text(String(format: "%d frames in %.0f s • %.0f° turned • depth locked %.0f%%",
                        s.frames, s.seconds, s.degrees, s.depthLockFraction * 100))
                .font(.subheadline.monospacedDigit())
            Text(verdict(s)).font(.subheadline).foregroundStyle(.secondary)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding()
        .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 16))
        .padding(.horizontal)
    }

    private func verdict(_ s: ScanSummary) -> String {
        if s.frames < 60 { return "Very short: aim for two full loops (about 40 s)." }
        if s.depthLockFraction < 0.8 { return "Lost the head often: stay 25–45 cm away." }
        if mode == .orbit && s.degrees < 600 { return "Less than two loops: some of the head may be missing." }
        return "Looks complete. Share it from Scans to reconstruct on the Mac."
    }

    private var controls: some View {
        VStack(spacing: 12) {
            if !capture.isRecording {
                Picker("Mode", selection: $mode) {
                    Text("Walk around").tag(ScanGuide.Mode.orbit)
                    Text("Swivel chair").tag(ScanGuide.Mode.swivel)
                }
                .pickerStyle(.segmented)
                .padding(.horizontal)
                Text(capture.status)
                    .font(.footnote)
                    .foregroundStyle(.secondary)
                    .multilineTextAlignment(.center)
                    .padding(.horizontal)
            }
            Button(action: { capture.toggleRecording(mode: mode) }) {
                Text(capture.isRecording ? "Stop" : "Start scan")
                    .font(.title.bold())
                    .frame(maxWidth: .infinity, minHeight: 84)
                    .background(capture.isRecording ? Color.red : Color.blue)
                    .foregroundStyle(.white)
                    .clipShape(RoundedRectangle(cornerRadius: 22))
            }
            .disabled(!capture.cameraReady)
            .opacity(capture.cameraReady ? 1 : 0.4)
            .padding(.horizontal)
            if !capture.isRecording {
                HStack(spacing: 12) {
                    Button(action: grabSelfie) {
                        Label(grabbing ? "Hold still…" : "3D selfie", systemImage: "face.smiling")
                            .frame(maxWidth: .infinity, minHeight: 52)
                    }
                    .disabled(!capture.cameraReady || grabbing)
                    Button(action: { showScans = true }) {
                        Label("Scans", systemImage: "folder")
                            .frame(maxWidth: .infinity, minHeight: 52)
                    }
                }
                .font(.headline)
                .buttonStyle(.bordered)
                .tint(.white)
                .padding(.horizontal)
            }
        }
    }

    private func grabSelfie() {
        grabbing = true
        capture.takeSnapshot { snap in
            grabbing = false
            if let snap { selfie = SelfieItem(snapshot: snap) }
        }
    }
}

struct SelfieItem: Identifiable {
    let id = UUID()
    let snapshot: DepthSnapshot
    var title = "3D selfie"
}

/// Mirrored live preview, so the person being scanned sees themselves like a mirror.
struct CameraPreview: UIViewRepresentable {
    let capture: CaptureController

    final class PreviewView: UIView {
        override class var layerClass: AnyClass { AVCaptureVideoPreviewLayer.self }
        var previewLayer: AVCaptureVideoPreviewLayer { layer as! AVCaptureVideoPreviewLayer }
    }

    func makeUIView(context: Context) -> PreviewView {
        let v = PreviewView()
        v.previewLayer.session = capture.session
        v.previewLayer.videoGravity = .resizeAspectFill
        capture.attach(previewLayer: v.previewLayer)
        return v
    }

    func updateUIView(_ uiView: PreviewView, context: Context) {}
}
