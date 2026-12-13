import CoreVideo
import Metal
import QuartzCore

/// Must match `LensUniforms` in LensShaders.metal (20 floats, 80 bytes).
struct LensUniforms {
    var outWidth: Float = 0
    var outHeight: Float = 0
    var workWidth: Float = 0
    var workHeight: Float = 0

    var focusDisparity: Float = 0.8
    var blurRadius: Float = 0
    var maxBlurRadius: Float = 0.12
    var catEye: Float = 0

    var vignette: Float = 0
    var glow: Float = 0
    var chromatic: Float = 0
    var highlight: Float = 0

    var colorLook: Float = 1
    var tapCount: Float = 64
    var depthValid: Float = 0
    var pad0: Float = 0

    var uvScaleX: Float = 1
    var uvScaleY: Float = 1
    var uvOffsetX: Float = 0
    var uvOffsetY: Float = 0
}

struct RenderParams {
    var lens: LensProfile
    var aperture: Double
    var colorLook: Bool
    var taps: Int
    var maxWorkWidth: Int
}

/// Three compute passes: downsample + CoC, bokeh gather, full-res composite.
final class LensRenderer {
    let device: MTLDevice
    private let queue: MTLCommandQueue
    private let preparePSO: MTLComputePipelineState
    private let bokehPSO: MTLComputePipelineState
    private let compositePSO: MTLComputePipelineState
    private var textureCache: CVMetalTextureCache?
    private let dummyDepth: MTLTexture

    private var previewWork: MTLTexture?
    private var previewBlur: MTLTexture?

    init?() {
        guard let device = MTLCreateSystemDefaultDevice(),
              let queue = device.makeCommandQueue(),
              let library = device.makeDefaultLibrary(),
              let f1 = library.makeFunction(name: "prepareKernel"),
              let f2 = library.makeFunction(name: "bokehKernel"),
              let f3 = library.makeFunction(name: "compositeKernel"),
              let p1 = try? device.makeComputePipelineState(function: f1),
              let p2 = try? device.makeComputePipelineState(function: f2),
              let p3 = try? device.makeComputePipelineState(function: f3) else {
            return nil
        }
        let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .r16Float, width: 1, height: 1, mipmapped: false)
        d.usage = .shaderRead
        guard let dummy = device.makeTexture(descriptor: d) else { return nil }
        var one = Float16(1)
        dummy.replace(region: MTLRegionMake2D(0, 0, 1, 1), mipmapLevel: 0, withBytes: &one, bytesPerRow: 2)

        self.device = device
        self.queue = queue
        self.preparePSO = p1
        self.bokehPSO = p2
        self.compositePSO = p3
        self.dummyDepth = dummy

        var cache: CVMetalTextureCache?
        CVMetalTextureCacheCreate(kCFAllocatorDefault, nil, device, nil, &cache)
        self.textureCache = cache
    }

    // MARK: - Textures

    private func cvTexture(_ pb: CVPixelBuffer) -> CVMetalTexture? {
        guard let cache = textureCache else { return nil }
        var tex: CVMetalTexture?
        let status = CVMetalTextureCacheCreateTextureFromImage(
            kCFAllocatorDefault, cache, pb, nil, .bgra8Unorm,
            CVPixelBufferGetWidth(pb), CVPixelBufferGetHeight(pb), 0, &tex)
        return status == kCVReturnSuccess ? tex : nil
    }

    func makeDepthTexture(_ map: DepthMap) -> MTLTexture? {
        guard map.width > 0, map.height > 0 else { return nil }
        let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .r16Float, width: map.width,
                                                         height: map.height, mipmapped: false)
        d.usage = .shaderRead
        guard let tex = device.makeTexture(descriptor: d) else { return nil }
        let half = map.values.map { Float16($0) }
        half.withUnsafeBytes { raw in
            if let ptr = raw.baseAddress {
                tex.replace(region: MTLRegionMake2D(0, 0, map.width, map.height), mipmapLevel: 0,
                            withBytes: ptr, bytesPerRow: map.width * 2)
            }
        }
        return tex
    }

    private func makeTexture(width: Int, height: Int, format: MTLPixelFormat, shared: Bool = false) -> MTLTexture? {
        let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: format, width: width, height: height, mipmapped: false)
        d.usage = [.shaderRead, .shaderWrite]
        d.storageMode = shared ? .shared : .private
        return device.makeTexture(descriptor: d)
    }

    private func workSize(outWidth: Int, outHeight: Int, maxWidth: Int) -> (Int, Int) {
        let w = max(16, min(outWidth / 2, maxWidth))
        let h = max(16, Int((Double(w) * Double(outHeight) / Double(outWidth)).rounded()))
        return (w, h)
    }

    // MARK: - Uniforms

    private func makeUniforms(src: MTLTexture, outW: Int, outH: Int, workW: Int, workH: Int,
                              depthValid: Bool, focus: Float, params: RenderParams) -> LensUniforms {
        var u = LensUniforms()
        u.outWidth = Float(outW)
        u.outHeight = Float(outH)
        u.workWidth = Float(workW)
        u.workHeight = Float(workH)

        let lens = params.lens
        let n = params.aperture
        let open = lens.openness(aperture: n)
        u.focusDisparity = focus
        u.blurRadius = Float(lens.infinityBlurRadius(aperture: n))
        u.maxBlurRadius = 0.12
        u.catEye = lens.catEye * open
        u.vignette = lens.vignette * (0.35 + 0.65 * open)
        u.glow = lens.glow * open * open
        u.chromatic = lens.chromatic * (0.4 + 0.6 * open)
        u.highlight = lens.bokehHighlight
        u.colorLook = params.colorLook ? 1 : 0
        u.tapCount = Float(params.taps)
        u.depthValid = depthValid ? 1 : 0

        // Aspect-fill mapping from output to source.
        let srcAspect = Double(src.width) / Double(src.height)
        let outAspect = Double(outW) / Double(outH)
        if srcAspect > outAspect {
            u.uvScaleX = Float(outAspect / srcAspect)
            u.uvScaleY = 1
        } else {
            u.uvScaleX = 1
            u.uvScaleY = Float(srcAspect / outAspect)
        }
        u.uvOffsetX = (1 - u.uvScaleX) / 2
        u.uvOffsetY = (1 - u.uvScaleY) / 2
        return u
    }

    // MARK: - Encoding

    private func dispatch(_ enc: MTLComputeCommandEncoder, _ pso: MTLComputePipelineState,
                          textures: [MTLTexture], grid: MTLTexture, uniforms: inout LensUniforms) {
        enc.setComputePipelineState(pso)
        for (i, t) in textures.enumerated() { enc.setTexture(t, index: i) }
        enc.setBytes(&uniforms, length: MemoryLayout<LensUniforms>.stride, index: 0)
        let tw = pso.threadExecutionWidth
        let th = max(1, pso.maxTotalThreadsPerThreadgroup / tw)
        enc.dispatchThreads(MTLSize(width: grid.width, height: grid.height, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: tw, height: th, depth: 1))
    }

    private func encode(_ cb: MTLCommandBuffer, src: MTLTexture, depth: MTLTexture, work: MTLTexture,
                        blur: MTLTexture, out: MTLTexture, uniforms: inout LensUniforms) {
        guard let enc = cb.makeComputeCommandEncoder() else { return }
        dispatch(enc, preparePSO, textures: [src, depth, work], grid: work, uniforms: &uniforms)
        dispatch(enc, bokehPSO, textures: [work, blur], grid: blur, uniforms: &uniforms)
        dispatch(enc, compositePSO, textures: [src, depth, blur, out], grid: out, uniforms: &uniforms)
        enc.endEncoding()
    }

    // MARK: - Public

    /// Renders one viewfinder frame straight into the drawable.
    func renderPreview(pixelBuffer: CVPixelBuffer, depth: MTLTexture?, focus: Float,
                       params: RenderParams, drawable: CAMetalDrawable) {
        guard let cvTex = cvTexture(pixelBuffer),
              let src = CVMetalTextureGetTexture(cvTex),
              let cb = queue.makeCommandBuffer() else { return }
        let out = drawable.texture
        let (ww, wh) = workSize(outWidth: out.width, outHeight: out.height, maxWidth: params.maxWorkWidth)
        if previewWork?.width != ww || previewWork?.height != wh {
            previewWork = makeTexture(width: ww, height: wh, format: .rgba16Float)
            previewBlur = makeTexture(width: ww, height: wh, format: .rgba16Float)
        }
        guard let work = previewWork, let blur = previewBlur else { return }

        var u = makeUniforms(src: src, outW: out.width, outH: out.height, workW: ww, workH: wh,
                             depthValid: depth != nil, focus: focus, params: params)
        encode(cb, src: src, depth: depth ?? dummyDepth, work: work, blur: blur, out: out, uniforms: &u)
        cb.present(drawable)
        cb.addCompletedHandler { _ in
            _ = cvTex // keep the camera texture alive until the GPU is done
        }
        cb.commit()
    }

    /// Renders a full-resolution still. Blocks until the GPU finishes; call off the main thread.
    func renderStill(pixelBuffer: CVPixelBuffer, depth: MTLTexture?, focus: Float, params: RenderParams) -> MTLTexture? {
        guard let cvTex = cvTexture(pixelBuffer),
              let src = CVMetalTextureGetTexture(cvTex),
              let cb = queue.makeCommandBuffer() else { return nil }
        let outW = src.width, outH = src.height
        let (ww, wh) = workSize(outWidth: outW, outHeight: outH, maxWidth: params.maxWorkWidth)
        guard let out = makeTexture(width: outW, height: outH, format: .rgba8Unorm, shared: true),
              let work = makeTexture(width: ww, height: wh, format: .rgba16Float),
              let blur = makeTexture(width: ww, height: wh, format: .rgba16Float) else { return nil }

        var u = makeUniforms(src: src, outW: outW, outH: outH, workW: ww, workH: wh,
                             depthValid: depth != nil, focus: focus, params: params)
        encode(cb, src: src, depth: depth ?? dummyDepth, work: work, blur: blur, out: out, uniforms: &u)
        cb.commit()
        cb.waitUntilCompleted()
        withExtendedLifetime(cvTex) {}
        return cb.status == .completed ? out : nil
    }
}
