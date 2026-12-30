// The app's look: heads as sculptures in quiet grey daylight. Ink on fog, white plinths, and one
// orange that always means "still to do".

import SwiftUI

extension Color {
    static let ink = Color(red: 0.075, green: 0.094, blue: 0.110)
    static let fog = Color(red: 0.788, green: 0.820, blue: 0.839)
    static let shelfFloor = Color(red: 0.682, green: 0.722, blue: 0.749)
    static let signal = Color(red: 0.757, green: 0.204, blue: 0.071)
    /// The same orange on ink.
    static let ember = Color(red: 1.0, green: 0.49, blue: 0.32)
}

/// Wall and floor behind a plinth.
struct PlinthRoom: View {
    var horizon = 0.66
    var body: some View {
        GeometryReader { g in
            VStack(spacing: 0) {
                LinearGradient(colors: [Color(red: 0.83, green: 0.858, blue: 0.874), .fog], startPoint: .top, endPoint: .bottom)
                    .frame(height: g.size.height * horizon)
                LinearGradient(colors: [.shelfFloor, Color(red: 0.735, green: 0.772, blue: 0.796)], startPoint: .top, endPoint: .bottom)
            }
        }
        .ignoresSafeArea()
        .accessibilityHidden(true)
    }
}

/// Full-width or inline pill.
struct PillStyle: ButtonStyle {
    enum Kind { case ink, white, signal }
    var kind = Kind.ink
    var height: CGFloat = 50
    @Environment(\.isEnabled) private var enabled

    func makeBody(configuration c: Configuration) -> some View {
        c.label
            .font(.body.weight(.semibold))
            .lineLimit(1).minimumScaleFactor(0.75)
            .padding(.horizontal, 22)
            .frame(minHeight: height)
            .foregroundStyle(kind == .white ? Color.ink : .white)
            .background(kind == .ink ? Color.ink : kind == .white ? .white : .signal, in: Capsule())
            .opacity(enabled ? 1 : 0.45)
            .scaleEffect(c.isPressed ? 0.97 : 1)
            .animation(.snappy(duration: 0.18), value: c.isPressed)
    }
}

/// A bare 44-point icon.
struct IconButton: View {
    let icon: String
    let label: String
    let action: () -> Void
    var body: some View {
        Button(action: action) { IconLabel(icon: icon) }.accessibilityLabel(label)
    }
}

struct IconLabel: View {
    let icon: String
    var body: some View {
        Image(systemName: icon).font(.system(size: 20, weight: .medium)).frame(width: 44, height: 44).contentShape(Rectangle())
    }
}

/// The ink-coloured sheets (settings, adjust, talk).
extension View {
    func inkSheet(_ detents: Set<PresentationDetent>, through: PresentationDetent) -> some View {
        tint(.ember)
            .presentationDetents(detents)
            .presentationBackgroundInteraction(.enabled(upThrough: through))
            .presentationBackground(Color.ink)
            .presentationCornerRadius(32)
            .preferredColorScheme(.dark)
    }
}
