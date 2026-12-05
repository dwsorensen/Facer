// Minimal UI. The screen faces the person being scanned, so it shows big, simple things
// they can read (distance band colour, "hold still") and one large button for the operator.
//
// UNTESTED: written without a compiler.

import AVFoundation
import SwiftUI

struct ContentView: View {
    @StateObject private var capture = CaptureController()
    @State private var mode: ScanGuide.Mode = .orbit

    var body: some View {
        ZStack {
            CameraPreview(session: capture.session)
                .ignoresSafeArea()
                .overlay((capture.inRange ? Color.green : Color.orange).opacity(0.25))

            VStack(spacing: 16) {
                Text(capture.isRecording ? "Hold still" : "HeadScan")
                    .font(.system(size: 44, weight: .bold))
                Text(capture.distanceText)
                    .font(.system(size: 64, weight: .heavy, design: .rounded))
                    .foregroundStyle(capture.inRange ? Color.green : Color.orange)
                Spacer()
                if !capture.isRecording {
                    Picker("Mode", selection: $mode) {
                        Text("Walk around").tag(ScanGuide.Mode.orbit)
                        Text("Swivel chair").tag(ScanGuide.Mode.swivel)
                    }
                    .pickerStyle(.segmented)
                    .padding(.horizontal)
                }
                Text(capture.isRecording ? "\(capture.savedFrames) frames" : capture.status)
                    .font(.headline)
                    .multilineTextAlignment(.center)
                    .padding(.horizontal)
                Button(action: { capture.toggleRecording(mode: mode) }) {
                    Text(capture.isRecording ? "Stop" : "Start scan")
                        .font(.title.bold())
                        .frame(maxWidth: .infinity, minHeight: 90)
                        .background(capture.isRecording ? Color.red : Color.blue)
                        .foregroundStyle(.white)
                        .clipShape(RoundedRectangle(cornerRadius: 22))
                }
                .padding(.horizontal)
                if let url = capture.lastSessionURL, !capture.isRecording {
                    Text("Saved to Files › HeadScan › Scans › \(url.lastPathComponent)")
                        .font(.footnote)
                        .foregroundStyle(.secondary)
                }
            }
            .padding(.vertical, 40)
        }
        .onAppear {
            UIApplication.shared.isIdleTimerDisabled = true
            capture.start()
        }
        .onDisappear { capture.stop() }
    }
}

/// Mirrored live preview, so the person being scanned sees themselves like a mirror.
struct CameraPreview: UIViewRepresentable {
    let session: AVCaptureSession

    final class PreviewView: UIView {
        override class var layerClass: AnyClass { AVCaptureVideoPreviewLayer.self }
        var previewLayer: AVCaptureVideoPreviewLayer { layer as! AVCaptureVideoPreviewLayer }
    }

    func makeUIView(context: Context) -> PreviewView {
        let v = PreviewView()
        v.previewLayer.session = session
        v.previewLayer.videoGravity = .resizeAspectFill
        return v
    }

    func updateUIView(_ uiView: PreviewView, context: Context) {}
}
