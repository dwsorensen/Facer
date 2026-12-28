// The moving picture on the main screen (depth view or live model), kept out of CaptureController's
// published state: a new frame redraws one image instead of re-evaluating every control.

import SwiftUI

/// Latest-wins hand-over of frames to the main thread. If the main thread is busy, frames in
/// between are dropped instead of queueing up.
final class FrameFeed: ObservableObject {
    @Published private(set) var image: CGImage?
    private let lock = NSLock()
    private var next: CGImage?          // lock
    private var scheduled = false       // lock

    /// Any thread. nil clears the picture.
    func show(_ image: CGImage?) {
        let first = lock.withLock { () -> Bool in
            next = image
            defer { scheduled = true }
            return !scheduled
        }
        guard first else { return }
        DispatchQueue.main.async {
            let image = self.lock.withLock { () -> CGImage? in
                self.scheduled = false
                defer { self.next = nil }
                return self.next
            }
            if image != nil || self.image != nil { self.image = image }
        }
    }
}

/// The live model while recording (the last depth view until there is one), else the depth view.
struct FeedImage<Placeholder: View>: View {
    @ObservedObject var depth: FrameFeed
    @ObservedObject var model: FrameFeed
    let recording: Bool
    @ViewBuilder let placeholder: () -> Placeholder

    var body: some View {
        if let image = recording ? model.image ?? depth.image : depth.image {
            Image(decorative: image, scale: 1).resizable().scaledToFit()
        } else {
            placeholder()
        }
    }
}
