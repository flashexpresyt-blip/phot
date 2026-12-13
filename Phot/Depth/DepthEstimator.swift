import CoreML
import CoreImage
import CoreVideo
import Foundation
import Vision

/// Relative disparity map: values 0...1, where 1 is nearest to the camera.
struct DepthMap {
    let width: Int
    let height: Int
    var values: [Float]

    /// Average value around a normalized point (0...1, top-left origin).
    func value(at p: CGPoint, radius: Int = 2) -> Float {
        let cx = min(max(Int(p.x * CGFloat(width)), 0), width - 1)
        let cy = min(max(Int(p.y * CGFloat(height)), 0), height - 1)
        var sum: Float = 0
        var n: Float = 0
        for y in max(0, cy - radius)...min(height - 1, cy + radius) {
            for x in max(0, cx - radius)...min(width - 1, cx + radius) {
                sum += values[y * width + x]
                n += 1
            }
        }
        return n > 0 ? sum / n : 0.5
    }

    /// Automatic focus target: the nearest dominant object in the middle of the frame.
    func autoFocusValue() -> Float {
        var samples: [Float] = []
        let x0 = width * 30 / 100, x1 = max(x0 + 1, width * 70 / 100)
        let y0 = height * 25 / 100, y1 = max(y0 + 1, height * 75 / 100)
        samples.reserveCapacity(((x1 - x0) / 2 + 1) * ((y1 - y0) / 2 + 1))
        for y in stride(from: y0, to: y1, by: 2) {
            for x in stride(from: x0, to: x1, by: 2) {
                samples.append(values[y * width + x])
            }
        }
        guard !samples.isEmpty else { return 0.5 }
        samples.sort()
        return samples[Int(Float(samples.count - 1) * 0.85)]
    }
}

/// Estimates depth from a single RGB image.
/// Scene mode uses the Depth Anything V2 Core ML model; Person mode uses Vision person segmentation.
final class DepthEstimator {
    enum Mode: String {
        case scene, person
    }

    static let modelName = "DepthAnythingV2SmallF16"

    private let queue = DispatchQueue(label: "phot.depth", qos: .userInitiated)
    private let busyLock = NSLock()
    private var busy = false

    // Accessed only on `queue`.
    private var model: MLModel?
    private var inputName = "image"
    private var outputName = "depth"
    private var defaultSize = (w: 518, h: 392)
    private var allowedSizes: [(w: Int, h: Int)] = []
    private var rangeW: ClosedRange<Int>?
    private var rangeH: ClosedRange<Int>?
    private var inputFormat: OSType = kCVPixelFormatType_32ARGB
    private var inputBuffer: CVPixelBuffer?
    private var smoothMin: Float?
    private var smoothMax: Float?
    private let previewSegmentation: VNGeneratePersonSegmentationRequest = {
        let r = VNGeneratePersonSegmentationRequest()
        r.qualityLevel = .balanced
        r.outputPixelFormat = kCVPixelFormatType_OneComponent8
        return r
    }()
    private let ciContext = CIContext(options: [.workingColorSpace: NSNull(), .outputColorSpace: NSNull()])

    // MARK: - Model loading

    /// Loads (and on first launch compiles) the depth model. Completion: true if available.
    func loadModel(completion: @escaping (Bool) -> Void) {
        Task.detached(priority: .userInitiated) {
            let loaded = await DepthEstimator.makeModel()
            if let loaded {
                self.queue.sync { self.install(loaded) }
            }
            completion(loaded != nil)
        }
    }

    private static func makeModel() async -> MLModel? {
        let fm = FileManager.default
        let config = MLModelConfiguration()
        config.computeUnits = .all

        // 1) Already compiled by Xcode into the app bundle.
        if let url = Bundle.main.url(forResource: modelName, withExtension: "mlmodelc"),
           let m = try? MLModel(contentsOf: url, configuration: config) {
            return m
        }

        guard let support = try? fm.url(for: .applicationSupportDirectory, in: .userDomainMask,
                                        appropriateFor: nil, create: true) else { return nil }
        let compiled = support.appendingPathComponent("\(modelName).mlmodelc")

        // 2) Compiled on an earlier launch.
        if fm.fileExists(atPath: compiled.path) {
            if let m = try? MLModel(contentsOf: compiled, configuration: config) { return m }
            try? fm.removeItem(at: compiled)
        }

        // 3) Compile the bundled .mlpackage once.
        let candidates = [
            Bundle.main.url(forResource: "Models", withExtension: nil)?.appendingPathComponent("\(modelName).mlpackage"),
            Bundle.main.url(forResource: modelName, withExtension: "mlpackage"),
        ]
        guard let package = candidates.compactMap({ $0 }).first(where: { fm.fileExists(atPath: $0.path) }) else {
            print("[Phot] Depth model not found in bundle")
            return nil
        }
        do {
            let temp = try await MLModel.compileModel(at: package)
            try? fm.removeItem(at: compiled)
            do {
                try fm.moveItem(at: temp, to: compiled)
            } catch {
                try fm.copyItem(at: temp, to: compiled)
            }
            return try MLModel(contentsOf: compiled, configuration: config)
        } catch {
            print("[Phot] Depth model compile failed: \(error)")
            return nil
        }
    }

    private func install(_ m: MLModel) {
        let desc = m.modelDescription
        if let input = desc.inputDescriptionsByName.first(where: { $0.value.type == .image }),
           let c = input.value.imageConstraint {
            inputName = input.key
            inputFormat = c.pixelFormatType
            defaultSize = (w: c.pixelsWide, h: c.pixelsHigh)
            let sc = c.sizeConstraint
            switch sc.type {
            case .enumerated:
                allowedSizes = sc.enumeratedImageSizes.map { (w: $0.pixelsWide, h: $0.pixelsHigh) }
            case .range:
                let rw = sc.pixelsWideRange, rh = sc.pixelsHighRange
                if rw.length > 0, rh.length > 0 {
                    rangeW = rw.location...(rw.location + rw.length - 1)
                    rangeH = rh.location...(rh.location + rh.length - 1)
                }
            default:
                break
            }
        }
        if let out = desc.outputDescriptionsByName.first(where: { $0.value.type == .image })
            ?? desc.outputDescriptionsByName.first(where: { $0.value.type == .multiArray }) {
            outputName = out.key
        }
        model = m
    }

    // MARK: - Public API

    /// Runs on a background queue; drops the frame if an estimate is already in flight.
    func submitPreview(_ pb: CVPixelBuffer, mode: Mode, completion: @escaping (DepthMap) -> Void) {
        busyLock.lock()
        if busy { busyLock.unlock(); return }
        busy = true
        busyLock.unlock()

        queue.async {
            let map = self.estimate(pb, mode: mode, still: false)
            self.busyLock.lock()
            self.busy = false
            self.busyLock.unlock()
            if let map { completion(map) }
        }
    }

    /// Full-quality estimate for a captured still. Blocks the caller; never call on the main thread.
    func estimateStill(_ pb: CVPixelBuffer, mode: Mode) -> DepthMap? {
        queue.sync { estimate(pb, mode: mode, still: true) }
    }

    func resetSmoothing() {
        queue.async {
            self.smoothMin = nil
            self.smoothMax = nil
        }
    }

    // MARK: - Estimation (on queue)

    private func estimate(_ pb: CVPixelBuffer, mode: Mode, still: Bool) -> DepthMap? {
        switch mode {
        case .scene:
            if let m = runScene(pb, still: still) { return m }
            return runPerson(pb, still: still)
        case .person:
            return runPerson(pb, still: still)
        }
    }

    private func chooseSize(aspect: Double) -> (w: Int, h: Int) {
        if !allowedSizes.isEmpty {
            return allowedSizes.min(by: {
                abs(log(Double($0.w) / Double($0.h) / aspect)) < abs(log(Double($1.w) / Double($1.h) / aspect))
            }) ?? defaultSize
        }
        if let rw = rangeW, let rh = rangeH {
            // Keep the default pixel count but match the frame's orientation.
            let portrait = (w: defaultSize.h, h: defaultSize.w)
            let wantPortrait = aspect < 1
            let pick = wantPortrait == (defaultSize.w < defaultSize.h) ? defaultSize : portrait
            if rw.contains(pick.w), rh.contains(pick.h) { return pick }
        }
        return defaultSize
    }

    private func inputBuffer(width: Int, height: Int) -> CVPixelBuffer? {
        if let b = inputBuffer, CVPixelBufferGetWidth(b) == width, CVPixelBufferGetHeight(b) == height {
            return b
        }
        var out: CVPixelBuffer?
        let attrs: [String: Any] = [kCVPixelBufferIOSurfacePropertiesKey as String: [String: Any]()]
        CVPixelBufferCreate(kCFAllocatorDefault, width, height, inputFormat, attrs as CFDictionary, &out)
        inputBuffer = out
        return out
    }

    private func runScene(_ pb: CVPixelBuffer, still: Bool) -> DepthMap? {
        guard let model else { return nil }
        let srcW = CGFloat(CVPixelBufferGetWidth(pb))
        let srcH = CGFloat(CVPixelBufferGetHeight(pb))
        let size = chooseSize(aspect: Double(srcW / srcH))
        guard let input = inputBuffer(width: size.w, height: size.h) else { return nil }

        let scaled = CIImage(cvPixelBuffer: pb)
            .transformed(by: CGAffineTransform(scaleX: CGFloat(size.w) / srcW, y: CGFloat(size.h) / srcH))
        ciContext.render(scaled, to: input)

        guard let provider = try? MLDictionaryFeatureProvider(dictionary: [inputName: MLFeatureValue(pixelBuffer: input)]),
              let result = try? model.prediction(from: provider),
              let value = result.featureValue(for: outputName) else { return nil }

        var map: DepthMap?
        if let img = value.imageBufferValue {
            map = Self.read(pixelBuffer: img, context: ciContext)
        } else if let arr = value.multiArrayValue {
            map = Self.read(multiArray: arr)
        }
        guard var depth = map else { return nil }
        normalize(&depth, smooth: !still)
        return depth
    }

    private func runPerson(_ pb: CVPixelBuffer, still: Bool) -> DepthMap? {
        let request: VNGeneratePersonSegmentationRequest
        if still {
            request = VNGeneratePersonSegmentationRequest()
            request.qualityLevel = .accurate
            request.outputPixelFormat = kCVPixelFormatType_OneComponent8
        } else {
            request = previewSegmentation
        }
        let handler = VNImageRequestHandler(cvPixelBuffer: pb, orientation: .up, options: [:])
        do { try handler.perform([request]) } catch { return nil }
        guard let mask = request.results?.first?.pixelBuffer,
              var map = Self.read(pixelBuffer: mask, context: ciContext) else { return nil }
        // Person = near (1), everything else = far background.
        for i in map.values.indices {
            map.values[i] = 0.05 + 0.95 * min(max(map.values[i], 0), 1)
        }
        return map
    }

    /// Maps raw disparity to 0.02...1 (1 = nearest). Preview uses temporal smoothing to avoid flicker.
    private func normalize(_ map: inout DepthMap, smooth: Bool) {
        var lo = Float.greatestFiniteMagnitude
        var hi = -Float.greatestFiniteMagnitude
        for v in map.values where v.isFinite {
            if v < lo { lo = v }
            if v > hi { hi = v }
        }
        guard hi > lo else {
            for i in map.values.indices { map.values[i] = 0.5 }
            return
        }
        if smooth {
            if let sLo = smoothMin, let sHi = smoothMax {
                lo = sLo + (lo - sLo) * 0.3
                hi = sHi + (hi - sHi) * 0.3
            }
            smoothMin = lo
            smoothMax = hi
        }
        let inv = 1 / max(hi - lo, 1e-6)
        for i in map.values.indices {
            let v = map.values[i]
            map.values[i] = v.isFinite ? 0.02 + 0.98 * min(max((v - lo) * inv, 0), 1) : 0.02
        }
    }

    // MARK: - Readers

    private static func read(pixelBuffer pb: CVPixelBuffer, context: CIContext) -> DepthMap? {
        let w = CVPixelBufferGetWidth(pb)
        let h = CVPixelBufferGetHeight(pb)
        let format = CVPixelBufferGetPixelFormatType(pb)
        var values = [Float](repeating: 0, count: w * h)

        CVPixelBufferLockBaseAddress(pb, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(pb) else { return nil }
        let bpr = CVPixelBufferGetBytesPerRow(pb)

        switch format {
        case kCVPixelFormatType_OneComponent8:
            for y in 0..<h {
                let row = base.advanced(by: y * bpr).assumingMemoryBound(to: UInt8.self)
                for x in 0..<w { values[y * w + x] = Float(row[x]) / 255 }
            }
        case kCVPixelFormatType_OneComponent16Half, kCVPixelFormatType_DepthFloat16, kCVPixelFormatType_DisparityFloat16:
            for y in 0..<h {
                let row = base.advanced(by: y * bpr).assumingMemoryBound(to: Float16.self)
                for x in 0..<w { values[y * w + x] = Float(row[x]) }
            }
        case kCVPixelFormatType_OneComponent32Float, kCVPixelFormatType_DepthFloat32, kCVPixelFormatType_DisparityFloat32:
            for y in 0..<h {
                let row = base.advanced(by: y * bpr).assumingMemoryBound(to: Float.self)
                for x in 0..<w { values[y * w + x] = row[x] }
            }
        default:
            // Any other format: let Core Image convert it to one float channel.
            let image = CIImage(cvPixelBuffer: pb)
            values.withUnsafeMutableBytes { raw in
                guard let ptr = raw.baseAddress else { return }
                context.render(image, toBitmap: ptr, rowBytes: w * 4,
                               bounds: CGRect(x: 0, y: 0, width: w, height: h),
                               format: .Rf, colorSpace: nil)
            }
        }
        return DepthMap(width: w, height: h, values: values)
    }

    private static func read(multiArray arr: MLMultiArray) -> DepthMap? {
        let shape = arr.shape.map { $0.intValue }
        let strides = arr.strides.map { $0.intValue }
        guard shape.count >= 2 else { return nil }
        let h = shape[shape.count - 2], w = shape[shape.count - 1]
        let sh = strides[strides.count - 2], sw = strides[strides.count - 1]
        var values = [Float](repeating: 0, count: w * h)
        switch arr.dataType {
        case .float32:
            let p = arr.dataPointer.bindMemory(to: Float.self, capacity: arr.count)
            for y in 0..<h { for x in 0..<w { values[y * w + x] = p[y * sh + x * sw] } }
        case .float16:
            let p = arr.dataPointer.bindMemory(to: Float16.self, capacity: arr.count)
            for y in 0..<h { for x in 0..<w { values[y * w + x] = Float(p[y * sh + x * sw]) } }
        case .double:
            let p = arr.dataPointer.bindMemory(to: Double.self, capacity: arr.count)
            for y in 0..<h { for x in 0..<w { values[y * w + x] = Float(p[y * sh + x * sw]) } }
        default:
            for y in 0..<h { for x in 0..<w { values[y * w + x] = arr[y * sh + x * sw].floatValue } }
        }
        return DepthMap(width: w, height: h, values: values)
    }
}
