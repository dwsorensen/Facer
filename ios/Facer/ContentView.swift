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
    @State private var model: ModelItem?
    @AppStorage("depthStyle") private var depthStyle: DepthStyle = .turbo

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
                if showDepth && !capture.isRecording { legend }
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
        .onChange(of: depthStyle) { _, s in capture.setDepthStyle(s) }
        .onChange(of: coverOpen) { _, open in
            // the camera and the GPU fusion would compete; nothing to see behind a full-screen view anyway
            if open { capture.stop() } else { capture.start() }
        }
        .fullScreenCover(item: $selfie) { item in SelfieView(snapshot: item.snapshot, title: item.title) }
        .fullScreenCover(item: $model) { item in ModelView(scan: item.scan) }
        .sheet(isPresented: $showScans) { ScansView() }
    }

    private var coverOpen: Bool { model != nil || showScans || selfie != nil }

    // MARK: pieces

    private var topBar: some View {
        HStack(spacing: 10) {
            if capture.isRecording {
                Text("Hold still").font(.system(size: 36, weight: .bold))
            } else {
                Text("Facer").font(.system(size: 30, weight: .heavy, design: .rounded))
            }
            Spacer()
            if showDepth {
                Menu {
                    Picker("Colours", selection: $depthStyle) {
                        ForEach(DepthStyle.allCases) { s in Text(s.name).tag(s) }
                    }
                } label: {
                    Image(systemName: "paintpalette.fill")
                        .font(.title3)
                        .frame(width: 40, height: 32)
                        .background(.ultraThinMaterial, in: Capsule())
                }
                .tint(.white)
            }
            Picker("View", selection: $showDepth) {
                Image(systemName: "camera").tag(false)
                Image(systemName: "square.stack.3d.down.forward").tag(true)
            }
            .pickerStyle(.segmented)
            .frame(width: 110)
        }
        .padding(.horizontal)
    }

    /// Colour scale of the depth view, far to near.
    private var legend: some View {
        VStack(spacing: 3) {
            RoundedRectangle(cornerRadius: 4)
                .fill(LinearGradient(colors: depthStyle.stops, startPoint: .leading, endPoint: .trailing))
                .frame(width: 220, height: 8)
            HStack {
                Text(String(format: "%.0f cm", DepthColormap.far * 100))
                Spacer()
                Text(depthStyle == .contours ? String(format: "lines every %.0f mm", DepthColormap.contourStep * 1000) : depthStyle.name)
                Spacer()
                Text(String(format: "%.0f cm", DepthColormap.near * 100))
            }
            .font(.caption2.monospacedDigit())
            .frame(width: 220)
        }
        .padding(8)
        .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 10))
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
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Text("Scan saved").font(.headline)
                Spacer()
                Button { capture.lastSummary = nil } label: { Image(systemName: "xmark.circle.fill") }
                    .foregroundStyle(.secondary)
            }
            Text(String(format: "%d frames in %.0f s • %.0f° turned • depth locked %.0f%%",
                        s.frames, s.seconds, s.degrees, s.depthLockFraction * 100))
                .font(.subheadline.monospacedDigit())
            Text(verdict(s)).font(.subheadline).foregroundStyle(.secondary)
            if let url = capture.lastSessionURL {
                Button { model = ModelItem(scan: url) } label: {
                    Label("Build 3D model", systemImage: "cube.fill")
                        .font(.headline)
                        .frame(maxWidth: .infinity, minHeight: 44)
                }
                .buttonStyle(.borderedProminent)
                .tint(.cyan)
            }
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
        return "Looks complete."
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
