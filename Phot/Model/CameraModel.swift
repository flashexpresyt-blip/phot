import AVFoundation
import CoreImage
import MetalKit
import SwiftUI
import UIKit

/// Latest depth texture + smoothed focus plane, shared between the depth queue and the render loop.
final class DepthState {
    private let lock = NSLock()
    private var texture: MTLTexture?
    private var focus: Float = 0.8
    private var hasFocus = false

    func update(texture: MTLTexture, targetFocus: Float) {
        lock.lock()
        self.texture = texture
        focus = hasFocus ? focus + (targetFocus - focus) * 0.4 : targetFocus
        hasFocus = true
        lock.unlock()
    }

    func snapshot() -> (MTLTexture?, Float) {
        lock.lock(); defer { lock.unlock() }
        return (texture, focus)
    }

    func reset() {
        lock.lock()
        texture = nil
        hasFocus = false
        lock.unlock()
    }
}

final class CameraModel: ObservableObject {
    // UI state
    @Published var lensIndex: Int = 2 {
        didSet { if lensIndex != oldValue { lensChanged() } }
    }
    @Published var apertureIndex: Int = 0
    @Published var colorLook = true
    @Published var depthMode: DepthEstimator.Mode = .scene {
        didSet {
            setPipelineMode(depthMode)
            estimator.resetSmoothing()
        }
    }
    @Published var position: AVCaptureDevice.Position = .back
    @Published var focusPoint: CGPoint?          // normalized; nil = automatic
    @Published var isCapturing = false
    @Published var toast: String?
    @Published var statusText: String?
    @Published var lastPhoto: UIImage?
    @Published var cameraDenied = false
    @Published var zoom: Double = 1
    @Published var nativeFocal: Double = 26
    @Published var megapixels: Double = 12
    @Published var modelReady = false

    let camera = CameraController()
    let renderer = LensRenderer()
    let estimator = DepthEstimator()
    private let depthState = DepthState()
    private let processingQueue = DispatchQueue(label: "phot.processing", qos: .userInitiated)
    private let ciContext = CIContext(options: [.workingColorSpace: NSNull(), .outputColorSpace: NSNull()])

    // Values read off the main thread.
    private let pipeLock = NSLock()
    private var _pipelineMode: DepthEstimator.Mode = .scene
    private var _manualFocus: CGPoint?
    private var started = false
    private var toastWork: DispatchWorkItem?

    var lens: LensProfile { LensProfile.all[lensIndex] }

    var aperture: Double {
        let list = lens.apertures
        return list[min(max(apertureIndex, 0), list.count - 1)]
    }

    // MARK: - Lifecycle

    func start() {
        guard !started else { return }
        started = true

        if !modelReady { statusText = "Przygotowuję model głębi… (pierwsze uruchomienie trwa dłużej)" }
        estimator.loadModel { [weak self] ok in
            DispatchQueue.main.async {
                guard let self else { return }
                self.modelReady = ok
                self.statusText = nil
                if !ok {
                    self.depthMode = .person
                    self.showToast("Model głębi niedostępny – używam trybu Osoba")
                }
            }
        }

        AVCaptureDevice.requestAccess(for: .video) { [weak self] granted in
            DispatchQueue.main.async {
                guard let self else { return }
                guard granted else {
                    self.cameraDenied = true
                    return
                }
                self.camera.onFrame = { [weak self] pb in self?.handleFrame(pb) }
                self.configureCamera()
            }
        }
    }

    private func configureCamera() {
        depthState.reset()
        camera.configure(position: position) { [weak self] error in
            DispatchQueue.main.async {
                guard let self else { return }
                if let error { self.showToast(error.localizedDescription) }
                self.applyFocal()
            }
        }
    }

    // MARK: - Controls

    private func lensChanged() {
        apertureIndex = 0
        clearFocus()
        applyFocal()
    }

    private func applyFocal() {
        camera.setEquivalentFocal(lens.focal) { [weak self] zoom, native, mp in
            DispatchQueue.main.async {
                self?.zoom = zoom
                self?.nativeFocal = native
                self?.megapixels = mp
            }
        }
    }

    func flipCamera() {
        position = (position == .back) ? .front : .back
        clearFocus()
        estimator.resetSmoothing()
        configureCamera()
    }

    func toggleDepthMode() {
        if depthMode == .scene {
            depthMode = .person
        } else if modelReady {
            depthMode = .scene
        } else {
            showToast("Model głębi jeszcze się nie załadował")
        }
    }

    func setFocus(atNormalized p: CGPoint) {
        let clamped = CGPoint(x: min(max(p.x, 0), 1), y: min(max(p.y, 0), 1))
        focusPoint = clamped
        pipeLock.lock(); _manualFocus = clamped; pipeLock.unlock()
        camera.focus(atNormalized: clamped)
    }

    func clearFocus() {
        focusPoint = nil
        pipeLock.lock(); _manualFocus = nil; pipeLock.unlock()
        camera.resetFocus()
    }

    private func setPipelineMode(_ mode: DepthEstimator.Mode) {
        pipeLock.lock(); _pipelineMode = mode; pipeLock.unlock()
    }

    private func pipelineSnapshot() -> (DepthEstimator.Mode, CGPoint?) {
        pipeLock.lock(); defer { pipeLock.unlock() }
        return (_pipelineMode, _manualFocus)
    }

    func showToast(_ text: String) {
        toastWork?.cancel()
        toast = text
        let work = DispatchWorkItem { [weak self] in self?.toast = nil }
        toastWork = work
        DispatchQueue.main.asyncAfter(deadline: .now() + 2.5, execute: work)
    }

    // MARK: - Live pipeline

    private func handleFrame(_ pb: CVPixelBuffer) {
        let (mode, _) = pipelineSnapshot()
        estimator.submitPreview(pb, mode: mode) { [weak self] map in
            self?.depthArrived(map)
        }
    }

    private func depthArrived(_ map: DepthMap) {
        guard let renderer, let tex = renderer.makeDepthTexture(map) else { return }
        let (_, manual) = pipelineSnapshot()
        let target = manual.map { map.value(at: $0) } ?? map.autoFocusValue()
        depthState.update(texture: tex, targetFocus: target)
    }

    private func params(still: Bool) -> RenderParams {
        RenderParams(lens: lens, aperture: aperture, colorLook: colorLook,
                     taps: still ? 160 : 72, maxWorkWidth: still ? 1024 : 480)
    }

    /// Called by the MTKView every frame (main thread).
    func draw(in view: MTKView) {
        guard let renderer, let pb = camera.latestFrame, let drawable = view.currentDrawable else { return }
        let (depth, focus) = depthState.snapshot()
        renderer.renderPreview(pixelBuffer: pb, depth: depth, focus: focus, params: params(still: false), drawable: drawable)
    }

    // MARK: - Capture

    func capture() {
        guard !isCapturing, let renderer else { return }
        isCapturing = true
        let stillParams = self.params(still: true)
        let (mode, manual) = pipelineSnapshot()
        let lens = self.lens
        let aperture = self.aperture

        camera.capturePhoto { [weak self] result in
            guard let self else { return }
            switch result {
            case .failure(let error):
                DispatchQueue.main.async {
                    self.isCapturing = false
                    self.showToast(error.localizedDescription)
                }
            case .success(let (pb, orientation)):
                self.processingQueue.async {
                    let outcome = self.process(pb, orientation: orientation, mode: mode, manualFocus: manual,
                                               params: stillParams, renderer: renderer, lens: lens, aperture: aperture)
                    switch outcome {
                    case .failure(let message):
                        DispatchQueue.main.async {
                            self.isCapturing = false
                            self.showToast(message)
                        }
                    case .success(let (data, image)):
                        let thumb = UIImage(cgImage: image).preparingThumbnail(of: CGSize(width: 180, height: 240))
                        ImageIOHelpers.saveToPhotos(data) { ok, message in
                            DispatchQueue.main.async {
                                self.isCapturing = false
                                if ok {
                                    self.lastPhoto = thumb
                                    self.showToast("Zapisano w Zdjęciach")
                                } else {
                                    self.showToast(message ?? "Nie udało się zapisać zdjęcia")
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    private enum ProcessOutcome {
        case success((Data, CGImage))
        case failure(String)
    }

    private func process(_ pb: CVPixelBuffer, orientation: CGImagePropertyOrientation, mode: DepthEstimator.Mode,
                         manualFocus: CGPoint?, params: RenderParams, renderer: LensRenderer,
                         lens: LensProfile, aperture: Double) -> ProcessOutcome {
        guard let upright = ImageIOHelpers.uprightBuffer(pb, orientation: orientation, context: ciContext) else {
            return .failure("Nie udało się przygotować zdjęcia")
        }
        let map = estimator.estimateStill(upright, mode: mode)
        var focus: Float = 0.8
        var depthTexture: MTLTexture?
        if let map {
            focus = manualFocus.map { map.value(at: $0, radius: 4) } ?? map.autoFocusValue()
            depthTexture = renderer.makeDepthTexture(map)
        }
        guard let out = renderer.renderStill(pixelBuffer: upright, depth: depthTexture, focus: focus, params: params),
              let image = ImageIOHelpers.cgImage(from: out),
              let data = ImageIOHelpers.encode(image, lens: lens, aperture: aperture) else {
            return .failure("Nie udało się wyrenderować zdjęcia")
        }
        return .success((data, image))
    }
}
