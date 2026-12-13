import CoreImage
import CoreVideo
import ImageIO
import Metal
import Photos
import UIKit
import UniformTypeIdentifiers

enum ImageIOHelpers {
    /// Applies EXIF orientation and returns an upright, Metal-compatible BGRA pixel buffer.
    static func uprightBuffer(_ pb: CVPixelBuffer, orientation: CGImagePropertyOrientation,
                              context: CIContext) -> CVPixelBuffer? {
        var image = CIImage(cvPixelBuffer: pb).oriented(orientation)
        image = image.transformed(by: CGAffineTransform(translationX: -image.extent.origin.x,
                                                        y: -image.extent.origin.y))
        let w = Int(image.extent.width.rounded())
        let h = Int(image.extent.height.rounded())
        var out: CVPixelBuffer?
        let attrs: [String: Any] = [
            kCVPixelBufferIOSurfacePropertiesKey as String: [String: Any](),
            kCVPixelBufferMetalCompatibilityKey as String: true,
        ]
        guard CVPixelBufferCreate(kCFAllocatorDefault, w, h, kCVPixelFormatType_32BGRA,
                                  attrs as CFDictionary, &out) == kCVReturnSuccess,
              let buffer = out else { return nil }
        context.render(image, to: buffer)
        return buffer
    }

    /// Copies an rgba8Unorm shared texture into a CGImage.
    static func cgImage(from texture: MTLTexture) -> CGImage? {
        let w = texture.width, h = texture.height, bpr = w * 4
        var bytes = [UInt8](repeating: 0, count: bpr * h)
        bytes.withUnsafeMutableBytes { raw in
            if let ptr = raw.baseAddress {
                texture.getBytes(ptr, bytesPerRow: bpr, from: MTLRegionMake2D(0, 0, w, h), mipmapLevel: 0)
            }
        }
        guard let provider = CGDataProvider(data: Data(bytes) as CFData),
              let space = CGColorSpace(name: CGColorSpace.sRGB) else { return nil }
        let info = CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue)
        return CGImage(width: w, height: h, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: bpr,
                       space: space, bitmapInfo: info, provider: provider, decode: nil,
                       shouldInterpolate: false, intent: .defaultIntent)
    }

    /// HEIC (or JPEG fallback) with EXIF describing the simulated lens.
    static func encode(_ image: CGImage, lens: LensProfile, aperture: Double) -> Data? {
        let exif: [String: Any] = [
            kCGImagePropertyExifFocalLenIn35mmFilm as String: Int(lens.focal),
            kCGImagePropertyExifFNumber as String: aperture,
            kCGImagePropertyExifLensModel as String: "Phot \(lens.name) (symulacja)",
        ]
        let props: [String: Any] = [
            kCGImageDestinationLossyCompressionQuality as String: 0.92,
            kCGImagePropertyExifDictionary as String: exif,
            kCGImagePropertyTIFFDictionary as String: [kCGImagePropertyTIFFSoftware as String: "Phot"],
        ]
        for type in [UTType.heic, UTType.jpeg] {
            let data = NSMutableData()
            guard let dest = CGImageDestinationCreateWithData(data, type.identifier as CFString, 1, nil) else { continue }
            CGImageDestinationAddImage(dest, image, props as CFDictionary)
            if CGImageDestinationFinalize(dest) { return data as Data }
        }
        return nil
    }

    static func saveToPhotos(_ data: Data, completion: @escaping (Bool, String?) -> Void) {
        PHPhotoLibrary.requestAuthorization(for: .addOnly) { status in
            guard status == .authorized || status == .limited else {
                completion(false, "Brak zgody na zapis w Zdjęciach (Ustawienia → Phot → Zdjęcia).")
                return
            }
            PHPhotoLibrary.shared().performChanges({
                let request = PHAssetCreationRequest.forAsset()
                request.addResource(with: .photo, data: data, options: nil)
            }, completionHandler: { ok, error in
                completion(ok, error?.localizedDescription)
            })
        }
    }
}
