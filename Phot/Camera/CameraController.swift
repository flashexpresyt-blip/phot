import AVFoundation
import CoreImage
import ImageIO

/// Owns the AVCaptureSession: live BGRA frames for the viewfinder and full-resolution stills.
final class CameraController: NSObject {
    enum CameraError: LocalizedError {
        case noCamera, cannotAddInput, noPixelBuffer, unsupportedFormat

        var errorDescription: String? {
            switch self {
            case .noCamera: return "Nie znaleziono aparatu."
            case .cannotAddInput: return "Nie można uruchomić aparatu."
            case .noPixelBuffer: return "Aparat nie zwrócił obrazu."
            case .unsupportedFormat: return "Ten aparat nie obsługuje wymaganego formatu zdjęć."
            }
        }
    }

    typealias PhotoResult = Result<(CVPixelBuffer, CGImagePropertyOrientation), Error>

    let session = AVCaptureSession()
    private let sessionQueue = DispatchQueue(label: "phot.camera.session")
    private let videoQueue = DispatchQueue(label: "phot.camera.video", qos: .userInteractive)
    private let videoOutput = AVCaptureVideoDataOutput()
    private let photoOutput = AVCapturePhotoOutput()
    private var input: AVCaptureDeviceInput?
    private var outputsAdded = false

    private let lock = NSLock()
    private var _latestFrame: CVPixelBuffer?
    private var _device: AVCaptureDevice?
    private var photoHandler: ((PhotoResult) -> Void)?

    /// Called on the video queue for every new frame.
    var onFrame: ((CVPixelBuffer) -> Void)?

    var latestFrame: CVPixelBuffer? {
        lock.lock(); defer { lock.unlock() }
        return _latestFrame
    }

    var device: AVCaptureDevice? {
        lock.lock(); defer { lock.unlock() }
        return _device
    }

    // MARK: - Setup

    func configure(position: AVCaptureDevice.Position, completion: @escaping (Error?) -> Void) {
        sessionQueue.async {
            var failure: Error?
            do {
                try self.configureSession(position: position)
            } catch {
                failure = error
            }
            if !self.session.isRunning { self.session.startRunning() }
            completion(failure)
        }
    }

    private func configureSession(position: AVCaptureDevice.Position) throws {
        session.beginConfiguration()
        if session.canSetSessionPreset(.photo) { session.sessionPreset = .photo }

        if let old = input {
            session.removeInput(old)
            input = nil
        }
        guard let dev = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: position) else {
            session.commitConfiguration()
            throw CameraError.noCamera
        }
        let newInput: AVCaptureDeviceInput
        do {
            newInput = try AVCaptureDeviceInput(device: dev)
        } catch {
            session.commitConfiguration()
            throw error
        }
        guard session.canAddInput(newInput) else {
            session.commitConfiguration()
            throw CameraError.cannotAddInput
        }
        session.addInput(newInput)
        input = newInput

        lock.lock()
        _device = dev
        _latestFrame = nil
        lock.unlock()

        if !outputsAdded {
            videoOutput.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA]
            videoOutput.alwaysDiscardsLateVideoFrames = true
            videoOutput.setSampleBufferDelegate(self, queue: videoQueue)
            if session.canAddOutput(videoOutput) { session.addOutput(videoOutput) }
            if session.canAddOutput(photoOutput) { session.addOutput(photoOutput) }
            outputsAdded = true
        }

        // Portrait orientation, mirrored selfie preview.
        let connections = [videoOutput.connection(with: .video), photoOutput.connection(with: .video)]
        for case let conn? in connections {
            if conn.isVideoRotationAngleSupported(90) { conn.videoRotationAngle = 90 }
            if conn.isVideoMirroringSupported {
                conn.automaticallyAdjustsVideoMirroring = false
                conn.isVideoMirrored = (position == .front)
            }
        }
        session.commitConfiguration()

        // Highest still resolution for the now-active format.
        photoOutput.maxPhotoQualityPrioritization = .quality
        let dims = dev.activeFormat.supportedMaxPhotoDimensions
        if let biggest = dims.max(by: { Int($0.width) * Int($0.height) < Int($1.width) * Int($1.height) }) {
            photoOutput.maxPhotoDimensions = biggest
        }

        if (try? dev.lockForConfiguration()) != nil {
            if dev.isFocusModeSupported(.continuousAutoFocus) { dev.focusMode = .continuousAutoFocus }
            if dev.isExposureModeSupported(.continuousAutoExposure) { dev.exposureMode = .continuousAutoExposure }
            dev.unlockForConfiguration()
        }
    }

    // MARK: - Focal length

    /// 35 mm-equivalent focal length of the camera at zoom 1 (diagonal, 4:3 sensor).
    static func equivalentFocal(of device: AVCaptureDevice) -> Double {
        let fov = Double(device.activeFormat.videoFieldOfView)
        guard fov > 1 else { return 26 }
        return 17.3 / tan(fov * .pi / 360.0)
    }

    /// Zooms so the frame matches the given full-frame focal length.
    /// Completion gets (zoom factor, native focal, still megapixels at that zoom).
    func setEquivalentFocal(_ mm: Double, completion: @escaping (Double, Double, Double) -> Void) {
        sessionQueue.async {
            guard let dev = self.device else { return }
            let native = Self.equivalentFocal(of: dev)
            let maxZoom = min(dev.activeFormat.videoMaxZoomFactor, dev.maxAvailableVideoZoomFactor, 16)
            let zoom = min(max(1, CGFloat(mm / native)), maxZoom)
            if (try? dev.lockForConfiguration()) != nil {
                dev.videoZoomFactor = zoom
                dev.unlockForConfiguration()
            }
            let dim = self.photoOutput.maxPhotoDimensions
            let sensorMP = Double(Int(dim.width) * Int(dim.height)) / 1_000_000
            completion(Double(zoom), native, sensorMP / Double(zoom * zoom))
        }
    }

    // MARK: - Focus

    /// Focuses the real lens at a point given in normalized viewfinder coordinates (portrait).
    func focus(atNormalized p: CGPoint) {
        sessionQueue.async {
            guard let dev = self.device else { return }
            let z = dev.videoZoomFactor
            let ux = 0.5 + (p.x - 0.5) / z
            let uy = 0.5 + (p.y - 0.5) / z
            let poi = dev.position == .front ? CGPoint(x: uy, y: ux) : CGPoint(x: uy, y: 1 - ux)
            guard (try? dev.lockForConfiguration()) != nil else { return }
            if dev.isFocusPointOfInterestSupported, dev.isFocusModeSupported(.autoFocus) {
                dev.focusPointOfInterest = poi
                dev.focusMode = .autoFocus
            }
            if dev.isExposurePointOfInterestSupported, dev.isExposureModeSupported(.continuousAutoExposure) {
                dev.exposurePointOfInterest = poi
                dev.exposureMode = .continuousAutoExposure
            }
            dev.unlockForConfiguration()
        }
    }

    func resetFocus() {
        sessionQueue.async {
            guard let dev = self.device, (try? dev.lockForConfiguration()) != nil else { return }
            let center = CGPoint(x: 0.5, y: 0.5)
            if dev.isFocusPointOfInterestSupported { dev.focusPointOfInterest = center }
            if dev.isFocusModeSupported(.continuousAutoFocus) { dev.focusMode = .continuousAutoFocus }
            if dev.isExposurePointOfInterestSupported { dev.exposurePointOfInterest = center }
            if dev.isExposureModeSupported(.continuousAutoExposure) { dev.exposureMode = .continuousAutoExposure }
            dev.unlockForConfiguration()
        }
    }

    // MARK: - Stills

    func capturePhoto(completion: @escaping (PhotoResult) -> Void) {
        sessionQueue.async {
            let format = kCVPixelFormatType_32BGRA
            guard self.photoOutput.availablePhotoPixelFormatTypes.contains(format) else {
                completion(.failure(CameraError.unsupportedFormat))
                return
            }
            let settings = AVCapturePhotoSettings(format: [kCVPixelBufferPixelFormatTypeKey as String: format])
            settings.maxPhotoDimensions = self.photoOutput.maxPhotoDimensions
            settings.photoQualityPrioritization = .balanced
            self.lock.lock()
            self.photoHandler = completion
            self.lock.unlock()
            self.photoOutput.capturePhoto(with: settings, delegate: self)
        }
    }
}

extension CameraController: AVCaptureVideoDataOutputSampleBufferDelegate {
    func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer, from connection: AVCaptureConnection) {
        guard let pb = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        lock.lock()
        _latestFrame = pb
        lock.unlock()
        onFrame?(pb)
    }
}

extension CameraController: AVCapturePhotoCaptureDelegate {
    func photoOutput(_ output: AVCapturePhotoOutput, didFinishProcessingPhoto photo: AVCapturePhoto, error: Error?) {
        lock.lock()
        let handler = photoHandler
        photoHandler = nil
        lock.unlock()

        if let error {
            handler?(.failure(error))
            return
        }
        guard let pb = photo.pixelBuffer else {
            handler?(.failure(CameraError.noPixelBuffer))
            return
        }
        let raw = (photo.metadata[kCGImagePropertyOrientation as String] as? NSNumber)?.uint32Value ?? 1
        handler?(.success((pb, CGImagePropertyOrientation(rawValue: raw) ?? .up)))
    }
}
