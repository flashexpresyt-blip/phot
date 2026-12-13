import Foundation

/// A simulated full-frame prime lens.
struct LensProfile: Identifiable, Equatable {
    let id: Int
    /// Focal length in mm (35 mm full-frame equivalent).
    let focal: Double
    /// Widest aperture (smallest f-number).
    let maxAperture: Double
    let name: String
    /// Corner darkening at the widest aperture (0...1).
    let vignette: Float
    /// Strength of "cat's eye" bokeh toward the frame edges (0...1).
    let catEye: Float
    /// Wide-open glow around highlights (0...1).
    let glow: Float
    /// Lateral chromatic aberration (fraction of the image).
    let chromatic: Float
    /// How strongly bright points bloom into bokeh balls.
    let bokehHighlight: Float

    static let all: [LensProfile] = [
        LensProfile(id: 35, focal: 35, maxAperture: 1.4, name: "35 mm f/1.4",
                    vignette: 0.45, catEye: 0.55, glow: 0.15, chromatic: 0.0040, bokehHighlight: 2.0),
        LensProfile(id: 50, focal: 50, maxAperture: 1.2, name: "50 mm f/1.2",
                    vignette: 0.38, catEye: 0.45, glow: 0.35, chromatic: 0.0030, bokehHighlight: 2.5),
        LensProfile(id: 85, focal: 85, maxAperture: 1.2, name: "85 mm f/1.2",
                    vignette: 0.30, catEye: 0.35, glow: 0.22, chromatic: 0.0020, bokehHighlight: 3.0),
        LensProfile(id: 135, focal: 135, maxAperture: 1.8, name: "135 mm f/1.8",
                    vignette: 0.20, catEye: 0.22, glow: 0.06, chromatic: 0.0012, bokehHighlight: 3.0),
    ]

    /// Standard 1/3-stop aperture scale.
    static let stops: [Double] = [1.2, 1.4, 1.6, 1.8, 2.0, 2.2, 2.5, 2.8, 3.2, 3.5, 4.0,
                                  4.5, 5.0, 5.6, 6.3, 7.1, 8.0, 9.0, 10, 11, 13, 14, 16]

    var apertures: [Double] { Self.stops.filter { $0 >= maxAperture - 0.001 } }

    /// Typical subject distance for half-body framing, in metres.
    var typicalSubjectDistance: Double { focal * 37.5 / 1000.0 }

    /// Radius of the blur disc for a background at infinity, as a fraction of image width,
    /// computed for a 36 mm wide full-frame sensor.
    func infinityBlurRadius(aperture n: Double) -> Double {
        let f = focal / 1000.0
        let s = max(typicalSubjectDistance, f * 2)
        let cocDiameter = (f * f) / (n * (s - f))
        return 0.5 * cocDiameter / 0.036
    }

    /// 1 at the widest aperture, falling toward 0 as the lens is stopped down.
    func openness(aperture n: Double) -> Float {
        Float(min(1.0, pow(maxAperture / n, 1.5)))
    }

    static func format(aperture: Double) -> String {
        aperture < 10 ? String(format: "f/%.1f", aperture) : String(format: "f/%.0f", aperture)
    }
}
