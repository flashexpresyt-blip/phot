import AVFoundation
import SwiftUI
import UIKit

private let accent = Color(red: 1.0, green: 0.78, blue: 0.25)

struct ContentView: View {
    @StateObject private var model = CameraModel()

    var body: some View {
        ZStack {
            Color.black.ignoresSafeArea()

            if model.cameraDenied {
                PermissionView()
            } else if model.renderer == nil {
                Text("To urządzenie nie obsługuje Metal.")
                    .foregroundStyle(.white)
            } else {
                VStack(spacing: 10) {
                    TopBar(model: model)
                    Viewfinder(model: model)
                    LensInfo(model: model)
                    LensPicker(model: model)
                    ApertureControl(model: model)
                    Spacer(minLength: 0)
                    BottomBar(model: model)
                }
                .padding(.bottom, 6)
            }

            if let toast = model.toast {
                VStack {
                    Spacer()
                    Text(toast)
                        .font(.footnote.weight(.medium))
                        .foregroundStyle(.white)
                        .padding(.horizontal, 14)
                        .padding(.vertical, 9)
                        .background(.black.opacity(0.75), in: Capsule())
                        .padding(.bottom, 150)
                }
                .transition(.opacity)
                .allowsHitTesting(false)
            }
        }
        .preferredColorScheme(.dark)
        .statusBarHidden()
        .onAppear { model.start() }
        .animation(.easeInOut(duration: 0.2), value: model.toast)
    }
}

// MARK: - Top bar

private struct TopBar: View {
    @ObservedObject var model: CameraModel

    var body: some View {
        HStack(spacing: 10) {
            Text("Phot")
                .font(.system(size: 20, weight: .semibold, design: .serif))
                .foregroundStyle(.white)

            Spacer()

            Button {
                model.toggleDepthMode()
            } label: {
                Label(model.depthMode == .scene ? "Scena" : "Osoba",
                      systemImage: model.depthMode == .scene ? "cube.transparent" : "person.crop.rectangle")
            }
            .buttonStyle(ChipStyle(active: true))

            Button {
                model.colorLook.toggle()
            } label: {
                Label("Kolor", systemImage: "paintpalette")
            }
            .buttonStyle(ChipStyle(active: model.colorLook))

            if model.focusPoint != nil {
                Button {
                    model.clearFocus()
                } label: {
                    Text("AF")
                }
                .buttonStyle(ChipStyle(active: true))
            }
        }
        .padding(.horizontal, 14)
        .frame(height: 40)
    }
}

private struct ChipStyle: ButtonStyle {
    var active: Bool

    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .font(.caption.weight(.semibold))
            .foregroundStyle(active ? Color.black : Color.white.opacity(0.8))
            .padding(.horizontal, 10)
            .padding(.vertical, 6)
            .background(active ? accent : Color.white.opacity(0.12), in: Capsule())
            .opacity(configuration.isPressed ? 0.6 : 1)
    }
}

// MARK: - Viewfinder

private struct Viewfinder: View {
    @ObservedObject var model: CameraModel

    var body: some View {
        GeometryReader { geo in
            ZStack {
                MetalViewfinder(model: model)
                    .contentShape(Rectangle())
                    .gesture(
                        SpatialTapGesture().onEnded { value in
                            let p = CGPoint(x: value.location.x / geo.size.width,
                                            y: value.location.y / geo.size.height)
                            model.setFocus(atNormalized: p)
                        }
                    )

                if let p = model.focusPoint {
                    RoundedRectangle(cornerRadius: 4)
                        .stroke(accent, lineWidth: 1.5)
                        .frame(width: 64, height: 64)
                        .position(x: p.x * geo.size.width, y: p.y * geo.size.height)
                        .allowsHitTesting(false)
                }

                if let status = model.statusText {
                    VStack {
                        Text(status)
                            .font(.caption)
                            .foregroundStyle(.white)
                            .padding(8)
                            .background(.black.opacity(0.6), in: RoundedRectangle(cornerRadius: 8))
                            .padding(.top, 10)
                        Spacer()
                    }
                    .allowsHitTesting(false)
                }

                if model.isCapturing {
                    Color.black.opacity(0.35)
                    ProgressView()
                        .tint(.white)
                        .scaleEffect(1.4)
                }
            }
        }
        .aspectRatio(3.0 / 4.0, contentMode: .fit)
        .clipped()
    }
}

// MARK: - Lens info + pickers

private struct LensInfo: View {
    @ObservedObject var model: CameraModel

    var body: some View {
        let lowRes = model.megapixels < 2.0
        HStack(spacing: 6) {
            Text(model.lens.name)
                .foregroundStyle(.white)
            Text("·")
            Text(String(format: "crop %.1f×", model.zoom))
            Text("·")
            Text(String(format: "~%.1f MP", model.megapixels))
                .foregroundStyle(lowRes ? Color.orange : Color.white.opacity(0.6))
            if model.lens.focal < model.nativeFocal - 0.5 {
                Text("· szerzej się nie da")
                    .foregroundStyle(.orange)
            }
        }
        .font(.caption.monospacedDigit())
        .foregroundStyle(.white.opacity(0.6))
    }
}

private struct LensPicker: View {
    @ObservedObject var model: CameraModel

    var body: some View {
        HStack(spacing: 12) {
            ForEach(Array(LensProfile.all.enumerated()), id: \.element.id) { index, lens in
                let selected = index == model.lensIndex
                Button {
                    model.lensIndex = index
                } label: {
                    VStack(spacing: 0) {
                        Text("\(Int(lens.focal))")
                            .font(.system(size: 17, weight: .bold, design: .rounded))
                        Text("mm")
                            .font(.system(size: 9, weight: .medium))
                    }
                    .frame(width: 58, height: 44)
                    .foregroundStyle(selected ? Color.black : Color.white)
                    .background(selected ? accent : Color.white.opacity(0.1), in: RoundedRectangle(cornerRadius: 12))
                }
            }
        }
    }
}

private struct ApertureControl: View {
    @ObservedObject var model: CameraModel

    var body: some View {
        let stops = model.lens.apertures
        HStack(spacing: 12) {
            Image(systemName: "camera.aperture")
                .foregroundStyle(accent)
            Slider(
                value: Binding(
                    get: { Double(model.apertureIndex) },
                    set: { model.apertureIndex = Int($0.rounded()) }
                ),
                in: 0...Double(max(stops.count - 1, 1)),
                step: 1
            )
            .tint(accent)
            Text(LensProfile.format(aperture: model.aperture))
                .font(.system(size: 15, weight: .semibold, design: .monospaced))
                .foregroundStyle(.white)
                .frame(width: 58, alignment: .trailing)
        }
        .padding(.horizontal, 20)
    }
}

// MARK: - Bottom bar

private struct BottomBar: View {
    @ObservedObject var model: CameraModel

    var body: some View {
        HStack {
            Button {
                if let url = URL(string: "photos-redirect://") { UIApplication.shared.open(url) }
            } label: {
                Group {
                    if let img = model.lastPhoto {
                        Image(uiImage: img)
                            .resizable()
                            .scaledToFill()
                    } else {
                        Color.white.opacity(0.1)
                    }
                }
                .frame(width: 52, height: 52)
                .clipShape(RoundedRectangle(cornerRadius: 10))
            }

            Spacer()

            Button {
                model.capture()
            } label: {
                ZStack {
                    Circle().stroke(.white, lineWidth: 4).frame(width: 76, height: 76)
                    Circle().fill(model.isCapturing ? Color.gray : Color.white).frame(width: 62, height: 62)
                }
            }
            .disabled(model.isCapturing)

            Spacer()

            Button {
                model.flipCamera()
            } label: {
                Image(systemName: "arrow.triangle.2.circlepath.camera")
                    .font(.system(size: 22))
                    .foregroundStyle(.white)
                    .frame(width: 52, height: 52)
                    .background(Color.white.opacity(0.1), in: Circle())
            }
        }
        .padding(.horizontal, 28)
    }
}

// MARK: - Permission

private struct PermissionView: View {
    var body: some View {
        VStack(spacing: 16) {
            Image(systemName: "camera.fill")
                .font(.system(size: 40))
                .foregroundStyle(accent)
            Text("Phot potrzebuje dostępu do aparatu.")
                .foregroundStyle(.white)
            Button("Otwórz Ustawienia") {
                if let url = URL(string: UIApplication.openSettingsURLString) {
                    UIApplication.shared.open(url)
                }
            }
            .buttonStyle(.borderedProminent)
            .tint(accent)
            .foregroundStyle(.black)
        }
        .padding()
    }
}
