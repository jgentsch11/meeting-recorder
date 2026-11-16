// rec: records the microphone (me.wav) and system audio (them.wav) as 16 kHz mono
// 16-bit PCM, plus a capture.json sidecar. See README.md in this directory.
//
// Build: ./build.sh  (plain swiftc -O, Info.plist embedded at link time)
//
// Threading model
//   control queue  : start, stop, rebuilds, device-change listeners, stall watchdog
//   writer queue   : drains ring buffers every 50 ms, converts, writes WAV, silence watchdog
//   HAL IO thread  : system-audio IOProc; only downmixes into a preallocated ring buffer
//   AVAudioEngine  : mic tap block; same, only downmixes into a ring buffer
//
// Timeline: t0 is taken just before the mic starts. Every capture "segment" (one
// build of the mic engine or of the tap/aggregate/IOProc chain) records the host time
// of its first sample. When a segment starts, the track is padded with zeros up to
// that point, so leading offsets, rebuild gaps and device switches all become
// silence instead of missing time. On stop both tracks are padded to the same length.

import Foundation
import CoreAudio
import AudioToolbox
import AVFoundation
import Darwin
import Synchronization

let outRate = 16000.0

// MARK: - Time helpers

func nowHost() -> UInt64 { mach_absolute_time() }
func hostDeltaSeconds(_ from: UInt64, _ to: UInt64) -> Double {
    to >= from ? Double(AudioConvertHostTimeToNanos(to - from)) / 1e9
               : -Double(AudioConvertHostTimeToNanos(from - to)) / 1e9
}
func secondsToHost(_ s: Double) -> UInt64 { AudioConvertNanosToHostTime(UInt64(max(0, s) * 1e9)) }

// MARK: - Status lines and event log

final class Log: @unchecked Sendable {
    private let lock = NSLock()
    private var events: [[String: Any]] = []
    var t0: UInt64 = nowHost()

    private func fmt(_ v: Any) -> String {
        if let d = v as? Double { return String(format: "%.3f", d) }
        let s = "\(v)"
        return s.contains(" ") || s.isEmpty ? "\"\(s)\"" : s
    }

    /// Prints `kind[: detail] k=v ...` to stderr and (optionally) records it in capture.json.
    func emit(_ kind: String, _ detail: String = "", record: Bool = true, _ fields: [(String, Any)] = []) {
        var line = kind
        var parts: [String] = []
        if !detail.isEmpty { parts.append(detail) }
        parts += fields.map { "\($0.0)=\(fmt($0.1))" }
        if !parts.isEmpty { line += ": " + parts.joined(separator: " ") }
        lock.lock()
        fputs(line + "\n", stderr)
        if record {
            var e: [String: Any] = ["type": kind, "t_s": (hostDeltaSeconds(t0, nowHost()) * 1000).rounded() / 1000]
            if !detail.isEmpty { e["detail"] = detail }
            for (k, v) in fields { e[k] = v }
            events.append(e)
        }
        lock.unlock()
    }
    func snapshot() -> [[String: Any]] { lock.lock(); defer { lock.unlock() }; return events }
}
let log = Log()

struct RecError: Error, CustomStringConvertible {
    let description: String
    init(_ s: String) { description = s }
    init(_ what: String, _ status: OSStatus) { description = "\(what) failed (OSStatus \(status) \(fourCC(status)))" }
}
func fourCC(_ s: OSStatus) -> String {
    let u = UInt32(bitPattern: s)
    let bytes = [24, 16, 8, 0].map { UInt8((u >> UInt32($0)) & 0xFF) }
    if bytes.allSatisfy({ $0 >= 32 && $0 < 127 }) { return "'" + String(decoding: bytes, as: UTF8.self) + "'" }
    return ""
}

// MARK: - Lock-free single-producer/single-consumer ring of mono Float samples

final class Ring: @unchecked Sendable {
    let capacity: Int
    private let mask: Int
    private let buf: UnsafeMutablePointer<Float>
    private let head = Atomic<Int>(0)   // total frames written (producer)
    private let tail = Atomic<Int>(0)   // total frames read (consumer)
    let dropped = Atomic<Int>(0)        // frames lost to overflow

    init(minCapacity: Int) {
        var c = 1
        while c < minCapacity { c <<= 1 }
        capacity = c; mask = c - 1
        buf = .allocate(capacity: c)
        buf.initialize(repeating: 0, count: c)
    }
    deinit { buf.deallocate() }

    /// Producer side. No allocation, no locks.
    func push(_ src: UnsafePointer<Float>, _ count: Int) {
        let h = head.load(ordering: .relaxed)
        let t = tail.load(ordering: .acquiring)
        let n = min(count, capacity - (h - t))
        if n < count { dropped.add(count - n, ordering: .relaxed) }
        if n <= 0 { return }
        let start = h & mask
        let first = min(n, capacity - start)
        (buf + start).update(from: src, count: first)
        if n > first { buf.update(from: src + first, count: n - first) }
        head.store(h + n, ordering: .releasing)
    }

    var available: Int { head.load(ordering: .acquiring) - tail.load(ordering: .relaxed) }

    /// Consumer side.
    func pop(into dst: UnsafeMutablePointer<Float>, max: Int) -> Int {
        let t = tail.load(ordering: .relaxed)
        let h = head.load(ordering: .acquiring)
        let n = min(max, h - t)
        if n <= 0 { return 0 }
        let start = t & mask
        let first = min(n, capacity - start)
        dst.update(from: buf + start, count: first)
        if n > first { (dst + first).update(from: buf, count: n - first) }
        tail.store(t + n, ordering: .releasing)
        return n
    }
}

// MARK: - Segment: one build of a capture source

final class Segment: @unchecked Sendable {
    let id: Int
    let reason: String
    let sourceRate: Double
    let channels: Int
    let device: String
    let ring: Ring
    let createdHost = nowHost()
    let firstHost = Atomic<UInt64>(0)
    let lastPushHost = Atomic<UInt64>(0)
    let closed = Atomic<Bool>(false)

    // Producer scratch (preallocated, used only by the producer thread).
    private let scratchCap = 8192
    private let scratch: UnsafeMutablePointer<Float>

    // Writer-queue-only state.
    var begun = false
    var framesIn = 0
    var framesOut: Int64 = 0
    var startFrame: Int64 = 0
    var converter: AVAudioConverter?
    var inBuf: AVAudioPCMBuffer?
    var outBuf: AVAudioPCMBuffer?

    init(id: Int, reason: String, sourceRate: Double, channels: Int, device: String) {
        self.id = id; self.reason = reason; self.sourceRate = sourceRate
        self.channels = channels; self.device = device
        ring = Ring(minCapacity: Int(sourceRate * 8))
        scratch = .allocate(capacity: scratchCap)
        scratch.initialize(repeating: 0, count: scratchCap)
    }
    deinit { scratch.deallocate() }

    /// Called on the realtime IO thread / tap thread. Downmixes every channel of every
    /// buffer (interleaved or not) to mono and pushes into the ring. Float32 only.
    func ingest(_ abl: UnsafePointer<AudioBufferList>, frames: Int, hostTime: UInt64) {
        if closed.load(ordering: .relaxed) || frames <= 0 { return }
        if firstHost.load(ordering: .relaxed) == 0 {
            firstHost.store(hostTime == 0 ? 1 : hostTime, ordering: .releasing)
        }
        lastPushHost.store(nowHost(), ordering: .relaxed)
        let list = UnsafeMutableAudioBufferListPointer(UnsafeMutablePointer(mutating: abl))
        var done = 0
        while done < frames {
            let n = min(frames - done, scratchCap)
            scratch.update(repeating: 0, count: n)
            var totalCh = 0
            for b in list {
                guard let d = b.mData, b.mNumberChannels > 0 else { continue }
                let nc = Int(b.mNumberChannels)
                let avail = Int(b.mDataByteSize) / (4 * nc)
                if avail < done + n { continue }
                let p = d.assumingMemoryBound(to: Float.self)
                if nc == 1 {
                    for i in 0..<n { scratch[i] += p[done + i] }
                } else {
                    for i in 0..<n {
                        var s: Float = 0
                        let base = (done + i) * nc
                        for c in 0..<nc { s += p[base + c] }
                        scratch[i] += s
                    }
                }
                totalCh += nc
            }
            if totalCh > 1 {
                let g = 1 / Float(totalCh)
                for i in 0..<n { scratch[i] *= g }
            }
            ring.push(scratch, n)
            done += n
        }
    }

    var info: [String: Any] {
        ["id": id, "reason": reason, "source_rate": sourceRate, "source_channels": channels,
         "device": device, "first_sample_host_time": firstHost.load(ordering: .relaxed),
         "start_sample": startFrame, "source_frames": framesIn, "samples_written": framesOut]
    }
}

// MARK: - WAV writer: placeholder header, streamed data, header fixed on stop

final class WavWriter {
    let path: String
    private let fd: Int32
    private(set) var dataBytes: UInt64 = 0
    private var zeroBuf = [UInt8](repeating: 0, count: 32768)

    init(path: String, overwrite: Bool) throws {
        self.path = path
        let flags = O_WRONLY | O_CREAT | (overwrite ? O_TRUNC : O_EXCL)
        fd = open(path, flags, 0o644)
        if fd < 0 { throw RecError("cannot create \(path): \(String(cString: strerror(errno)))") }
        try writeAll(Self.header(dataBytes: 0))
    }

    static func header(dataBytes: UInt64) -> [UInt8] {
        let d = UInt32(min(dataBytes, UInt64(UInt32.max - 36)))
        var h: [UInt8] = []
        func u32(_ v: UInt32) { h += withUnsafeBytes(of: v.littleEndian, Array.init) }
        func u16(_ v: UInt16) { h += withUnsafeBytes(of: v.littleEndian, Array.init) }
        h += Array("RIFF".utf8); u32(36 + d); h += Array("WAVE".utf8)
        h += Array("fmt ".utf8); u32(16); u16(1); u16(1)           // PCM, mono
        u32(UInt32(outRate)); u32(UInt32(outRate) * 2); u16(2); u16(16)
        h += Array("data".utf8); u32(d)
        return h
    }

    private func writeAll(_ bytes: [UInt8]) throws {
        try bytes.withUnsafeBytes { try writeAll($0.baseAddress!, $0.count) }
    }
    private func writeAll(_ p: UnsafeRawPointer, _ n: Int) throws {
        var off = 0
        while off < n {
            let r = write(fd, p + off, n - off)
            if r < 0 { if errno == EINTR { continue }; throw RecError("write \(path): \(String(cString: strerror(errno)))") }
            off += r
        }
    }

    func append(_ p: UnsafeRawPointer, bytes: Int) throws {
        try writeAll(p, bytes); dataBytes += UInt64(bytes)
    }
    func appendZeros(frames: Int64) throws {
        var left = Int(frames) * 2
        while left > 0 {
            let n = min(left, zeroBuf.count)
            try zeroBuf.withUnsafeBytes { try append($0.baseAddress!, bytes: n) }
            left -= n
        }
    }
    /// Rewrites the RIFF and data sizes in place (cheap; done every 2 s and on stop).
    func updateHeader() {
        let h = Self.header(dataBytes: dataBytes)
        h.withUnsafeBytes { raw in
            _ = pwrite(fd, raw.baseAddress! + 4, 4, 4)
            _ = pwrite(fd, raw.baseAddress! + 40, 4, 40)
        }
    }
    func finish() { updateHeader(); fsync(fd); close(fd) }
}

// MARK: - Track: one output file

struct WatchdogConfig {
    var warnAfter = 20.0          // s of all-zero audio before a warning
    var firstRebuildAfter = 60.0  // s of all-zero audio before the first rebuild
    var rebuildEvery = 600.0      // further rebuild attempts while still silent
}

final class Track: @unchecked Sendable {
    let name: String
    let wav: WavWriter
    let rebuildOnSilence: Bool
    let wd: WatchdogConfig
    var onSilenceRebuild: (() -> Void)?

    // writer-queue-only
    var segments: [Segment] = []
    var finished: [[String: Any]] = []
    var written: Int64 = 0
    var leadPad: Int64 = -1
    var tailPad: Int64 = 0
    var firstSampleHost: UInt64 = 0
    var overflowFrames: Int64 = 0
    var everNonZero = false
    var zeroRun = 0.0
    var warned = false
    var nextRebuildAt: Double
    var silentEpisodes = 0
    var conversionErrors = 0
    private var tmp: UnsafeMutablePointer<Float>
    private let tmpCap = 8192

    init(name: String, path: String, overwrite: Bool, rebuildOnSilence: Bool, wd: WatchdogConfig) throws {
        self.name = name; self.rebuildOnSilence = rebuildOnSilence; self.wd = wd
        wav = try WavWriter(path: path, overwrite: overwrite)
        nextRebuildAt = wd.firstRebuildAfter
        tmp = .allocate(capacity: tmpCap)
    }

    func framesAt(_ host: UInt64, t0: UInt64) -> Int64 {
        Int64((hostDeltaSeconds(t0, host) * outRate).rounded())
    }

    private func writeZeros(_ n: Int64) {
        guard n > 0 else { return }
        do { try wav.appendZeros(frames: n); written += n }
        catch { log.emit("error", "\(error)", [("track", name)]) }
    }

    private func writeOut(_ seg: Segment, _ buf: AVAudioPCMBuffer) {
        let n = Int(buf.frameLength)
        guard n > 0, let d = buf.audioBufferList.pointee.mBuffers.mData else { return }
        do { try wav.append(d, bytes: n * 2); written += Int64(n); seg.framesOut += Int64(n) }
        catch { log.emit("error", "\(error)", [("track", name)]) }
    }

    private func begin(_ seg: Segment, t0: UInt64) {
        let fh = seg.firstHost.load(ordering: .acquiring)
        let expected = framesAt(fh, t0: t0)
        let pad = expected - written
        if leadPad < 0 {
            leadPad = max(0, pad)
            firstSampleHost = fh
            writeZeros(pad)
        } else if pad > 0 {
            let ms = Double(pad) / outRate * 1000
            log.emit("gap", "", [("track", name), ("at_s", Double(written) / outRate),
                                 ("pad_ms", ms.rounded()), ("reason", seg.reason)])
            writeZeros(pad)
        } else if pad < -Int64(outRate / 10) {
            log.emit("warning", "segment overlaps timeline", [("track", name),
                     ("overlap_ms", (Double(-pad) / outRate * 1000).rounded())])
        }
        seg.startFrame = written
        let inFmt = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: seg.sourceRate, channels: 1, interleaved: false)!
        let outFmt = AVAudioFormat(commonFormat: .pcmFormatInt16, sampleRate: outRate, channels: 1, interleaved: true)!
        let conv = AVAudioConverter(from: inFmt, to: outFmt)
        conv?.sampleRateConverterQuality = AVAudioQuality.high.rawValue
        seg.converter = conv
        seg.inBuf = AVAudioPCMBuffer(pcmFormat: inFmt, frameCapacity: AVAudioFrameCount(tmpCap))
        let outCap = Int((Double(tmpCap) * outRate / seg.sourceRate).rounded(.up)) * 2 + 1024
        seg.outBuf = AVAudioPCMBuffer(pcmFormat: outFmt, frameCapacity: AVAudioFrameCount(outCap))
        if conv == nil { log.emit("error", "cannot create converter", [("track", name), ("rate", seg.sourceRate)]) }
        seg.begun = true
    }

    private func convert(_ seg: Segment, endOfStream: Bool) {
        guard let conv = seg.converter, let inBuf = seg.inBuf, let outBuf = seg.outBuf else { return }
        var fed = endOfStream
        while true {
            outBuf.frameLength = 0
            var err: NSError?
            let st = conv.convert(to: outBuf, error: &err) { _, status in
                if endOfStream { status.pointee = .endOfStream; return nil }
                if fed { status.pointee = .noDataNow; return nil }
                fed = true; status.pointee = .haveData; return inBuf
            }
            if st == .error {
                conversionErrors += 1
                if conversionErrors <= 5 { log.emit("error", "conversion failed: \(err?.localizedDescription ?? "?")", [("track", name)]) }
                return
            }
            writeOut(seg, outBuf)
            if endOfStream { if st == .endOfStream || outBuf.frameLength == 0 { return } }
            else if st != .haveData || outBuf.frameLength < outBuf.frameCapacity { return }
        }
    }

    private func watch(_ p: UnsafeMutablePointer<Float>, _ n: Int, rate: Double) {
        var nonZero = false
        for i in 0..<n where p[i] != 0 { nonZero = true; break }
        if nonZero {
            if warned { log.emit("audio_resumed", "", [("track", name), ("after_silent_s", zeroRun.rounded())]) }
            everNonZero = true; zeroRun = 0; warned = false; nextRebuildAt = wd.firstRebuildAfter
            return
        }
        zeroRun += Double(n) / rate
        if !warned && zeroRun >= wd.warnAfter {
            warned = true; silentEpisodes += 1
            if everNonZero {
                log.emit("silent", "all-zero audio", [("track", name), ("silent_s", zeroRun.rounded())])
            } else {
                log.emit("silent", "permission?", [("track", name), ("silent_s", zeroRun.rounded()),
                         ("hint", name == "them" ? "System Audio Recording permission" : "Microphone permission")])
            }
        }
        if rebuildOnSilence && zeroRun >= nextRebuildAt {
            nextRebuildAt = zeroRun + wd.rebuildEvery
            onSilenceRebuild?()
        }
    }

    /// Drains ready data. Writer queue only.
    func service(t0: UInt64) {
        while let seg = segments.first {
            let wasClosed = seg.closed.load(ordering: .acquiring)
            if !seg.begun {
                if seg.firstHost.load(ordering: .acquiring) == 0 {
                    if wasClosed { finished.append(seg.info); segments.removeFirst(); continue }
                    return
                }
                begin(seg, t0: t0)
            }
            while true {
                let n = seg.ring.pop(into: tmp, max: tmpCap)
                if n == 0 { break }
                seg.framesIn += n
                watch(tmp, n, rate: seg.sourceRate)
                if let inBuf = seg.inBuf {
                    inBuf.floatChannelData![0].update(from: tmp, count: n)
                    inBuf.frameLength = AVAudioFrameCount(n)
                    convert(seg, endOfStream: false)
                }
            }
            let dropped = seg.ring.dropped.exchange(0, ordering: .relaxed)
            if dropped > 0 {
                let z = Int64((Double(dropped) * outRate / seg.sourceRate).rounded())
                overflowFrames += z
                log.emit("gap", "", [("track", name), ("at_s", Double(written) / outRate),
                                     ("pad_ms", (Double(z) / outRate * 1000).rounded()), ("reason", "ring_overflow")])
                writeZeros(z)
            }
            if wasClosed && seg.ring.available == 0 {
                convert(seg, endOfStream: true)
                finished.append(seg.info)
                segments.removeFirst()
                continue
            }
            return
        }
    }

    func padTo(_ target: Int64) {
        let n = target - written
        if n > 0 { tailPad = n; writeZeros(n) }
    }

    func info(t0: UInt64) -> [String: Any] {
        var d: [String: Any] = [
            "file": (wav.path as NSString).lastPathComponent, "sample_rate": Int(outRate), "channels": 1,
            "bits": 16, "samples": written, "duration_s": Double(written) / outRate,
            "lead_pad_samples": max(0, leadPad), "tail_pad_samples": tailPad,
            "overflow_pad_samples": overflowFrames, "ever_nonzero": everNonZero,
            "silent_episodes": silentEpisodes, "segments": finished + segments.map { $0.info }]
        if firstSampleHost != 0 {
            d["first_sample_host_time"] = firstSampleHost
            d["first_sample_offset_s"] = hostDeltaSeconds(t0, firstSampleHost)
        } else {
            d["first_sample_host_time"] = NSNull()
        }
        return d
    }
}

// MARK: - Core Audio property helpers

func addr(_ sel: AudioObjectPropertySelector, _ scope: AudioObjectPropertyScope = kAudioObjectPropertyScopeGlobal) -> AudioObjectPropertyAddress {
    AudioObjectPropertyAddress(mSelector: sel, mScope: scope, mElement: kAudioObjectPropertyElementMain)
}
func getValue<T: BitwiseCopyable>(_ obj: AudioObjectID, _ sel: AudioObjectPropertySelector, _ initial: T,
                 scope: AudioObjectPropertyScope = kAudioObjectPropertyScopeGlobal) throws -> T {
    var a = addr(sel, scope)
    var v = initial
    var size = UInt32(MemoryLayout<T>.size)
    let st = AudioObjectGetPropertyData(obj, &a, 0, nil, &size, &v)
    if st != noErr { throw RecError("get property \(fourCC(OSStatus(bitPattern: sel)))", st) }
    return v
}
func getString(_ obj: AudioObjectID, _ sel: AudioObjectPropertySelector) -> String? {
    var a = addr(sel)
    var v: Unmanaged<CFString>?
    var size = UInt32(MemoryLayout<Unmanaged<CFString>?>.size)
    let st = AudioObjectGetPropertyData(obj, &a, 0, nil, &size, &v)
    guard st == noErr, let s = v else { return nil }
    return s.takeRetainedValue() as String
}
func streamCount(_ dev: AudioObjectID, scope: AudioObjectPropertyScope) -> Int {
    var a = addr(kAudioDevicePropertyStreams, scope)
    var size: UInt32 = 0
    guard AudioObjectGetPropertyDataSize(dev, &a, 0, nil, &size) == noErr else { return 0 }
    return Int(size) / MemoryLayout<AudioStreamID>.size
}
func ownProcessObject() -> AudioObjectID {
    var a = addr(kAudioHardwarePropertyTranslatePIDToProcessObject)
    var pid = getpid()
    var obj = AudioObjectID(kAudioObjectUnknown)
    var size = UInt32(MemoryLayout<AudioObjectID>.size)
    let st = AudioObjectGetPropertyData(AudioObjectID(kAudioObjectSystemObject), &a,
                                        UInt32(MemoryLayout<pid_t>.size), &pid, &size, &obj)
    return st == noErr ? obj : AudioObjectID(kAudioObjectUnknown)
}

// MARK: - System audio: process tap -> private aggregate -> IOProc

final class SystemCapture: @unchecked Sendable {
    var tapOnly = false
    private var tapID = AudioObjectID(kAudioObjectUnknown)
    private var aggID = AudioObjectID(kAudioObjectUnknown)
    private var procID: AudioDeviceIOProcID?
    var segment: Segment?

    func build(id: Int, reason: String, register: (Segment) -> Void) throws {
        // 1. Tap of everything except this process.
        let me = ownProcessObject()
        let exclude: [AudioObjectID] = me == kAudioObjectUnknown ? [] : [me]
        let desc = CATapDescription(stereoGlobalTapButExcludeProcesses: exclude)
        desc.uuid = UUID()
        desc.name = "rec system tap"
        desc.isPrivate = true
        desc.muteBehavior = .unmuted
        var tap = AudioObjectID(kAudioObjectUnknown)
        var st = AudioHardwareCreateProcessTap(desc, &tap)
        if st != noErr { throw RecError("AudioHardwareCreateProcessTap", st) }
        tapID = tap
        do {
            let asbd = try getValue(tap, kAudioTapPropertyFormat, AudioStreamBasicDescription())
            guard asbd.mFormatID == kAudioFormatLinearPCM, asbd.mFormatFlags & kAudioFormatFlagIsFloat != 0,
                  asbd.mBitsPerChannel == 32 else {
                throw RecError("unexpected tap format id=\(asbd.mFormatID) flags=\(asbd.mFormatFlags) bits=\(asbd.mBitsPerChannel)")
            }

            // 2. Private aggregate device containing the tap (drift compensation on).
            let outDev = try getValue(AudioObjectID(kAudioObjectSystemObject), kAudioHardwarePropertyDefaultOutputDevice,
                                      AudioObjectID(kAudioObjectUnknown))
            let outUID = getString(outDev, kAudioDevicePropertyDeviceUID)
            let outName = getString(outDev, kAudioObjectPropertyName) ?? "?"
            // If the output device also has inputs (e.g. AirPods in call mode), adding it as a
            // sub-device would put its mic channels into the IOProc input; use a tap-only aggregate.
            let outHasInput = streamCount(outDev, scope: kAudioObjectPropertyScopeInput) > 0
            let useTapOnly = tapOnly || outUID == nil || outHasInput
            var dict: [String: Any] = [
                kAudioAggregateDeviceNameKey: "rec system capture",
                kAudioAggregateDeviceUIDKey: UUID().uuidString,
                kAudioAggregateDeviceIsPrivateKey: true,
                kAudioAggregateDeviceIsStackedKey: false,
                kAudioAggregateDeviceTapAutoStartKey: true,
                kAudioAggregateDeviceTapListKey: [[kAudioSubTapDriftCompensationKey: true,
                                                   kAudioSubTapUIDKey: desc.uuid.uuidString]],
            ]
            if useTapOnly {
                dict[kAudioAggregateDeviceSubDeviceListKey] = [] as [Any]
            } else {
                dict[kAudioAggregateDeviceMainSubDeviceKey] = outUID!
                dict[kAudioAggregateDeviceSubDeviceListKey] = [[kAudioSubDeviceUIDKey: outUID!]]
            }
            var agg = AudioObjectID(kAudioObjectUnknown)
            st = AudioHardwareCreateAggregateDevice(dict as CFDictionary, &agg)
            if st != noErr { throw RecError("AudioHardwareCreateAggregateDevice", st) }
            aggID = agg

            var rate = (try? getValue(agg, kAudioDevicePropertyNominalSampleRate, Float64(0))) ?? 0
            if rate <= 0 { rate = asbd.mSampleRate }
            if abs(rate - asbd.mSampleRate) > 1 {
                log.emit("warning", "aggregate rate differs from tap format", [("aggregate_rate", rate), ("tap_rate", asbd.mSampleRate)])
            }
            let seg = Segment(id: id, reason: reason, sourceRate: rate, channels: Int(asbd.mChannelsPerFrame),
                              device: outName + (useTapOnly ? " (tap-only)" : ""))
            register(seg)
            segment = seg

            // 3. IOProc on the HAL IO thread (nil queue): only downmix + ring push.
            var proc: AudioDeviceIOProcID?
            st = AudioDeviceCreateIOProcIDWithBlock(&proc, agg, nil) { _, inData, inTime, outData, _ in
                let t = inTime.pointee
                let host = t.mFlags.contains(.hostTimeValid) ? t.mHostTime : mach_absolute_time()
                let first = inData.pointee.mBuffers
                if inData.pointee.mNumberBuffers > 0, first.mNumberChannels > 0 {
                    let frames = Int(first.mDataByteSize) / (4 * Int(first.mNumberChannels))
                    seg.ingest(inData, frames: frames, hostTime: host)
                }
                for b in UnsafeMutableAudioBufferListPointer(outData) {
                    if let d = b.mData { memset(d, 0, Int(b.mDataByteSize)) }
                }
            }
            if st != noErr || proc == nil { throw RecError("AudioDeviceCreateIOProcIDWithBlock", st) }
            procID = proc

            // 4. Start.
            st = AudioDeviceStart(agg, proc)
            if st != noErr { throw RecError("AudioDeviceStart", st) }
            log.emit("source", "system", [("segment", id), ("device", seg.device), ("rate", rate),
                                          ("channels", Int(asbd.mChannelsPerFrame)), ("reason", reason)])
        } catch {
            teardown()
            throw error
        }
    }

    /// Reverse order: stop, destroy IOProc, destroy aggregate, destroy tap.
    func teardown() {
        if aggID != kAudioObjectUnknown, let p = procID {
            AudioDeviceStop(aggID, p)
            AudioDeviceDestroyIOProcID(aggID, p)
        }
        procID = nil
        if aggID != kAudioObjectUnknown { AudioHardwareDestroyAggregateDevice(aggID) }
        aggID = AudioObjectID(kAudioObjectUnknown)
        if tapID != kAudioObjectUnknown { AudioHardwareDestroyProcessTap(tapID) }
        tapID = AudioObjectID(kAudioObjectUnknown)
        segment?.closed.store(true, ordering: .releasing)
        segment = nil
    }
}

// MARK: - Microphone: AVAudioEngine input tap

final class MicCapture: @unchecked Sendable {
    private var engine: AVAudioEngine?
    private var observer: NSObjectProtocol?
    var segment: Segment?
    var onConfigChange: (() -> Void)?

    func build(id: Int, reason: String, register: (Segment) -> Void) throws {
        let e = AVAudioEngine()
        let input = e.inputNode
        if input.isVoiceProcessingEnabled { try input.setVoiceProcessingEnabled(false) }
        let fmt = input.outputFormat(forBus: 0)
        guard fmt.sampleRate > 0, fmt.channelCount > 0 else { throw RecError("no microphone input available") }
        guard fmt.commonFormat == .pcmFormatFloat32 else { throw RecError("unexpected mic format \(fmt)") }
        var devName = "?"
        if let dev = try? getValue(AudioObjectID(kAudioObjectSystemObject), kAudioHardwarePropertyDefaultInputDevice,
                                   AudioObjectID(kAudioObjectUnknown)) {
            devName = getString(dev, kAudioObjectPropertyName) ?? "?"
        }
        let seg = Segment(id: id, reason: reason, sourceRate: fmt.sampleRate, channels: Int(fmt.channelCount), device: devName)
        register(seg)
        segment = seg
        input.installTap(onBus: 0, bufferSize: 4096, format: fmt) { buf, when in
            let host = when.isHostTimeValid ? when.hostTime : mach_absolute_time()
            seg.ingest(buf.audioBufferList, frames: Int(buf.frameLength), hostTime: host)
        }
        observer = NotificationCenter.default.addObserver(forName: .AVAudioEngineConfigurationChange, object: e, queue: nil) { [weak self] _ in
            self?.onConfigChange?()
        }
        engine = e
        do {
            e.prepare()
            try e.start()
        } catch {
            teardown()
            throw RecError("AVAudioEngine.start: \(error.localizedDescription)")
        }
        log.emit("source", "mic", [("segment", id), ("device", devName), ("rate", fmt.sampleRate),
                                   ("channels", Int(fmt.channelCount)), ("reason", reason)])
    }

    func teardown() {
        if let o = observer { NotificationCenter.default.removeObserver(o) }
        observer = nil
        if let e = engine {
            e.inputNode.removeTap(onBus: 0)
            e.stop()
        }
        engine = nil
        segment?.closed.store(true, ordering: .releasing)
        segment = nil
    }
}

// MARK: - Recorder

enum Side: String { case mic, system }

final class Recorder: @unchecked Sendable {
    let outDir: String
    let control = DispatchQueue(label: "rec.control")
    let writerQ = DispatchQueue(label: "rec.writer", qos: .userInitiated)
    let me: Track
    let them: Track
    let mic = MicCapture()
    let sys = SystemCapture()
    var t0: UInt64 = 0
    var t0Unix: Double = 0
    var stopping = false
    var segmentCounter = 0
    var writerTimer: DispatchSourceTimer?
    var watchTimer: DispatchSourceTimer?
    var stopTimer: DispatchWorkItem?
    var signalSources: [DispatchSourceSignal] = []
    var pendingRebuild: [Side: String] = [:]
    var retryDelay: [Side: Double] = [.mic: 5, .system: 5]
    var stallBackoff: [Side: Double] = [.mic: 10, .system: 10]
    var nextStallAllowed: [Side: UInt64] = [:]
    var rebuildCount: [Side: Int] = [.mic: 0, .system: 0]
    var listeners: [(AudioObjectPropertyAddress, AudioObjectPropertyListenerBlock)] = []
    var micPermission = "unknown"
    var selftest = false
    var parentPid: pid_t?
    var parentSource: DispatchSourceProcess?

    init(outDir: String, overwrite: Bool, wd: WatchdogConfig) throws {
        self.outDir = outDir
        me = try Track(name: "me", path: outDir + "/me.wav", overwrite: overwrite, rebuildOnSilence: false, wd: wd)
        them = try Track(name: "them", path: outDir + "/them.wav", overwrite: overwrite, rebuildOnSilence: true, wd: wd)
    }

    func track(_ s: Side) -> Track { s == .mic ? me : them }

    // Segment registration happens before the source starts delivering.
    func register(_ s: Side) -> (Segment) -> Void {
        { seg in self.writerQ.sync { self.track(s).segments.append(seg) } }
    }
    func nextSegmentID() -> Int { segmentCounter += 1; return segmentCounter }

    func startWriter() {
        let t = DispatchSource.makeTimerSource(queue: writerQ)
        var ticks = 0
        t.schedule(deadline: .now() + .milliseconds(50), repeating: .milliseconds(50), leeway: .milliseconds(10))
        t.setEventHandler { [self] in
            me.service(t0: t0); them.service(t0: t0)
            ticks += 1
            if ticks % 40 == 0 { me.wav.updateHeader(); them.wav.updateHeader() }
        }
        t.resume()
        writerTimer = t
        them.onSilenceRebuild = { [weak self] in
            guard let self else { return }
            log.emit("watchdog", "system track silent, rebuilding tap", [("silent_s", self.them.zeroRun.rounded())])
            self.control.async { self.requestRebuild(.system, "watchdog_silence", delay: 0) }
        }
    }

    // MARK: start

    func start(seconds: Double?) {
        installSignals()
        installParentWatch()
        // The permission prompt can block for a while; keep the control queue (signals) free.
        DispatchQueue.global().async { [self] in
            let perm = checkMicPermission()
            control.async { [self] in
                micPermission = perm
                if !stopping { begin(seconds: seconds) }
            }
        }
    }

    private func begin(seconds: Double?) {
        do {
            t0 = nowHost(); t0Unix = Date().timeIntervalSince1970; log.t0 = t0
            if let s = seconds {
                let w = DispatchWorkItem { [self] in finish(reason: "seconds", code: 0) }
                stopTimer = w
                control.asyncAfter(deadline: .now() + s, execute: w)
            }
            startWriter()
            writeCaptureJSON(status: "recording", code: nil, reason: nil)
            // Mic first, so Bluetooth headsets settle into call mode before the tap exists.
            mic.onConfigChange = { [weak self] in self?.control.async { self?.requestRebuild(.mic, "engine_config_change") } }
            let micOK = buildSide(.mic, reason: "start")
            control.asyncAfter(deadline: .now() + 0.5) { [self] in
                if stopping { return }
                sys.tapOnly = tapOnlyFlag
                let sysOK = buildSide(.system, reason: "start")
                if !micOK && !sysOK {
                    log.emit("error", "no capture source could be started")
                    finish(reason: "error", code: 1)
                    return
                }
                installDeviceListeners()
                startStallWatch()
                log.emit("started", "", [("out", outDir), ("mic", micOK ? "ok" : "failed"),
                                         ("system", sysOK ? "ok" : "failed"), ("mic_permission", micPermission)])
            }
        }
    }
    var tapOnlyFlag = false

    func checkMicPermission() -> String {
        func name(_ s: AVAuthorizationStatus) -> String {
            switch s { case .authorized: "authorized"; case .denied: "denied"; case .restricted: "restricted"
                       case .notDetermined: "not_determined"; @unknown default: "unknown" }
        }
        var s = AVCaptureDevice.authorizationStatus(for: .audio)
        if s == .notDetermined {
            log.emit("permission", "requesting microphone access")
            let sem = DispatchSemaphore(value: 0)
            AVCaptureDevice.requestAccess(for: .audio) { _ in sem.signal() }
            _ = sem.wait(timeout: .now() + 120)
            s = AVCaptureDevice.authorizationStatus(for: .audio)
        }
        if s != .authorized {
            log.emit("warning", "microphone permission \(name(s)); me.wav will be silent", [("mic_permission", name(s))])
        }
        return name(s)
    }

    /// Control queue only. Returns true on success; on failure schedules a retry with backoff.
    @discardableResult
    func buildSide(_ side: Side, reason: String) -> Bool {
        do {
            let id = nextSegmentID()
            if side == .mic { try mic.build(id: id, reason: reason, register: register(.mic)) }
            else { try sys.build(id: id, reason: reason, register: register(.system)) }
            retryDelay[side] = 5
            return true
        } catch {
            let d = retryDelay[side]!
            log.emit("error", "\(side.rawValue): \(error)", [("retry_in_s", d)])
            retryDelay[side] = min(d * 2, 120)
            requestRebuild(side, "retry_after_error", delay: d)
            return false
        }
    }

    /// Debounced rebuild of one side. Control queue only.
    func requestRebuild(_ side: Side, _ reason: String, delay: Double = 0.5) {
        if stopping { return }
        if selftest { log.emit("rebuild", side.rawValue, [("reason", reason), ("skipped", "selftest")]); return }
        if pendingRebuild[side] != nil { return }
        pendingRebuild[side] = reason
        control.asyncAfter(deadline: .now() + delay) { [self] in
            guard let r = pendingRebuild.removeValue(forKey: side), !stopping else { return }
            rebuildCount[side]! += 1
            log.emit("rebuild", side.rawValue, [("reason", r), ("count", rebuildCount[side]!)])
            if side == .mic { mic.teardown() } else { sys.teardown() }
            buildSide(side, reason: r)
        }
    }

    func installDeviceListeners() {
        let pairs: [(AudioObjectPropertySelector, Side, String)] = [
            (kAudioHardwarePropertyDefaultOutputDevice, .system, "default_output_changed"),
            (kAudioHardwarePropertyDefaultInputDevice, .mic, "default_input_changed"),
        ]
        for (sel, side, reason) in pairs {
            var a = addr(sel)
            let block: AudioObjectPropertyListenerBlock = { [weak self] _, _ in self?.requestRebuild(side, reason) }
            let st = AudioObjectAddPropertyListenerBlock(AudioObjectID(kAudioObjectSystemObject), &a, control, block)
            if st == noErr { listeners.append((a, block)) }
            else { log.emit("warning", "cannot listen for \(reason)", [("status", st)]) }
        }
    }
    func removeDeviceListeners() {
        for (a, b) in listeners {
            var aa = a
            AudioObjectRemovePropertyListenerBlock(AudioObjectID(kAudioObjectSystemObject), &aa, control, b)
        }
        listeners.removeAll()
    }

    /// Rebuilds a side whose callbacks stopped arriving for 5 s (backoff 10 s .. 300 s).
    func startStallWatch() {
        let t = DispatchSource.makeTimerSource(queue: control)
        t.schedule(deadline: .now() + 1, repeating: 1)
        t.setEventHandler { [self] in
            let now = nowHost()
            for side in [Side.mic, Side.system] {
                guard let seg = side == .mic ? mic.segment : sys.segment, pendingRebuild[side] == nil else { continue }
                let last = seg.lastPushHost.load(ordering: .relaxed)
                let ref = last == 0 ? seg.createdHost : last
                if hostDeltaSeconds(ref, now) < 5 {
                    if last != 0 { stallBackoff[side] = 10 }
                    continue
                }
                if let allowed = nextStallAllowed[side], now < allowed { continue }
                let b = stallBackoff[side]!
                nextStallAllowed[side] = now + secondsToHost(b)
                stallBackoff[side] = min(b * 2, 300)
                log.emit("watchdog", "\(side.rawValue) callbacks stalled", [("idle_s", hostDeltaSeconds(ref, now).rounded())])
                requestRebuild(side, "stalled", delay: 0)
            }
        }
        t.resume()
        watchTimer = t
    }

    func installSignals() {
        for sig in [SIGINT, SIGTERM] {
            signal(sig, SIG_IGN)
            let s = DispatchSource.makeSignalSource(signal: sig, queue: control)
            s.setEventHandler { [self] in finish(reason: sig == SIGINT ? "SIGINT" : "SIGTERM", code: 0) }
            s.resume()
            signalSources.append(s)
        }
    }

    /// With --parent-pid: stops through finish() (like SIGINT) when the parent process exits,
    /// e.g. when the app was force-killed and could not send SIGINT. kqueue EVFILT_PROC/NOTE_EXIT
    /// via a dispatch process source, plus an explicit liveness check after arming it, since a
    /// source for an already-dead pid may never fire.
    func installParentWatch() {
        guard let pid = parentPid else { return }
        let s = DispatchSource.makeProcessSource(identifier: pid, eventMask: .exit, queue: control)
        s.setEventHandler { [self] in
            log.emit("parent_exited", "", [("pid", Int(pid))])
            finish(reason: "parent_exited", code: 0)
        }
        s.resume()
        parentSource = s
        control.async { [self] in
            if kill(pid, 0) != 0 && errno == ESRCH {
                log.emit("parent_exited", "not running at startup", [("pid", Int(pid))])
                finish(reason: "parent_exited", code: 0)
            }
        }
    }

    // MARK: stop

    /// Control queue only. Tears down capture, drains, pads both tracks to the same length,
    /// fixes WAV headers, writes capture.json, exits.
    func finish(reason: String, code: Int32, stopHost: UInt64? = nil) {
        if stopping { return }
        stopping = true
        let stopAt = stopHost ?? nowHost()
        if t0 == 0 { t0 = stopAt; t0Unix = Date().timeIntervalSince1970; log.t0 = t0 }   // stopped before capture began
        parentSource?.cancel()
        // Hard deadline in case a Core Audio call hangs; files stay recoverable.
        DispatchQueue.global().asyncAfter(deadline: .now() + 15) {
            log.emit("error", "stop timed out; headers may need repair (check_tracks.py --repair)")
            exit(3)
        }
        stopTimer?.cancel()
        watchTimer?.cancel()
        removeDeviceListeners()
        sys.teardown()
        mic.teardown()
        writerQ.sync {
            writerTimer?.cancel()
            for t in [me, them] {
                for s in t.segments { s.closed.store(true, ordering: .releasing) }
                t.service(t0: t0)
            }
            let target = max(me.framesAt(stopAt, t0: t0), me.written, them.written)
            me.padTo(target); them.padTo(target)
            me.wav.finish(); them.wav.finish()
        }
        writeCaptureJSON(status: code == 0 ? "clean" : "error", code: code, reason: reason)
        log.emit("stopped", "", record: false, [("reason", reason), ("me_samples", me.written),
                 ("them_samples", them.written), ("duration_s", Double(me.written) / outRate), ("exit", code)])
        exit(code)
    }

    func writeCaptureJSON(status: String, code: Int32?, reason: String?) {
        var tracks: [String: Any] = [:]
        var samples: Int64 = 0
        writerQ.sync {
            tracks = ["me": me.info(t0: t0), "them": them.info(t0: t0)]
            samples = max(me.written, them.written)
        }
        var d: [String: Any] = [
            "version": 1, "status": status, "t0_host_time": t0, "t0_unix": t0Unix,
            "host_time_note": "mach_absolute_time ticks; offsets are seconds relative to t0",
            "sample_rate": Int(outRate), "tracks": tracks, "events": log.snapshot(),
            "rebuilds": ["mic": rebuildCount[.mic]!, "system": rebuildCount[.system]!],
            "mic_permission": micPermission, "selftest": selftest,
        ]
        d["exit_code"] = code.map { Int($0) } ?? NSNull()
        d["stop_reason"] = reason ?? NSNull()
        d["parent_pid"] = parentPid.map { Int($0) } ?? NSNull()
        // Wall-clock time of t0 (sample 0 of both WAVs), local offset, millisecond precision.
        if t0Unix > 0 {
            let f = ISO8601DateFormatter()
            f.timeZone = .current
            f.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
            d["started_at"] = f.string(from: Date(timeIntervalSince1970: t0Unix))
        } else {
            d["started_at"] = NSNull()
        }
        // Length of the (padded, equal-length) tracks; 0 while status is "recording".
        d["duration_s"] = Double(samples) / outRate
        guard let data = try? JSONSerialization.data(withJSONObject: d, options: [.prettyPrinted, .sortedKeys]) else {
            log.emit("error", "cannot encode capture.json"); return
        }
        let path = outDir + "/capture.json"
        let tmp = path + ".tmp"
        do {
            try data.write(to: URL(fileURLWithPath: tmp))
            if rename(tmp, path) != 0 { throw RecError("rename: \(String(cString: strerror(errno)))") }
        } catch { log.emit("error", "cannot write capture.json: \(error)") }
    }

    // MARK: selftest (no audio devices, no permission prompts)

    /// Pushes synthetic buffers through the same Segment -> ring -> converter -> WAV path,
    /// with synthetic host times, then stops through the normal finish() path.
    ///   them: 0-2 s zeros, 2-5 s 440 Hz @48 kHz stereo interleaved, [1 s rebuild gap],
    ///         6-8 s 660 Hz @44.1 kHz stereo interleaved
    ///   me:   0.3-9 s 1 kHz @48 kHz 2-ch deinterleaved (lead pad 0.3 s)
    ///   stop at 9 s -> them gets a 1 s tail pad.  With crash=true, exits hard at ~4 s.
    ///   With --parent-pid, the selftest runs in real time (9 s) so the parent can exit mid-run.
    func runSelftest(crash: Bool) {
        selftest = true
        installParentWatch()
        let stepMicros: UInt32 = parentPid == nil ? 500 : 10_000
        control.async { [self] in
            t0 = nowHost(); t0Unix = Date().timeIntervalSince1970; log.t0 = t0
            startWriter()
            writeCaptureJSON(status: "recording", code: nil, reason: nil)
            log.emit("started", "", [("out", outDir), ("mode", crash ? "selftest-crash" : "selftest")])
            let base = t0
            Thread.detachNewThread { [self] in
                func make(rate: Double, interleaved: Bool) -> AVAudioPCMBuffer {
                    let f = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: rate, channels: 2, interleaved: interleaved)!
                    return AVAudioPCMBuffer(pcmFormat: f, frameCapacity: AVAudioFrameCount(rate / 100))!
                }
                struct Src { let seg: Segment; let buf: AVAudioPCMBuffer; let from: Double; let to: Double; let freq: Double; let amp: Float; let silentUntil: Double; var pos = 0 }
                func fill(_ s: Src) {
                    let n = Int(s.buf.frameCapacity); s.buf.frameLength = AVAudioFrameCount(n)
                    let rate = s.seg.sourceRate
                    let abl = UnsafeMutableAudioBufferListPointer(s.buf.mutableAudioBufferList)
                    for b in abl {
                        let nc = Int(b.mNumberChannels); let p = b.mData!.assumingMemoryBound(to: Float.self)
                        for i in 0..<n {
                            let t = s.from + Double(s.pos + i) / rate
                            let v: Float = t < s.silentUntil ? 0 : s.amp * Float(sin(2 * .pi * s.freq * t))
                            for c in 0..<nc { p[i * nc + c] = v }
                        }
                    }
                }
                var r1 = 0, r2 = 0, r3 = 0
                writerQ.sync {}
                control.sync { r1 = nextSegmentID(); r2 = nextSegmentID(); r3 = nextSegmentID() }
                let s1 = Segment(id: r1, reason: "start", sourceRate: 48000, channels: 2, device: "synthetic")
                let s2 = Segment(id: r2, reason: "selftest_rebuild", sourceRate: 44100, channels: 2, device: "synthetic")
                let m1 = Segment(id: r3, reason: "start", sourceRate: 48000, channels: 2, device: "synthetic")
                register(.system)(s1); register(.system)(s2); register(.mic)(m1)
                var srcs = [Src(seg: s1, buf: make(rate: 48000, interleaved: true), from: 0, to: 5, freq: 440, amp: 0.5, silentUntil: 2),
                            Src(seg: m1, buf: make(rate: 48000, interleaved: false), from: 0.3, to: 9, freq: 1000, amp: 0.3, silentUntil: 0),
                            Src(seg: s2, buf: make(rate: 44100, interleaved: true), from: 6, to: 8, freq: 660, amp: 0.5, silentUntil: 0)]
                var clock = 0.0
                while clock < 9 {
                    for i in srcs.indices {
                        let s = srcs[i]
                        let rate = s.seg.sourceRate
                        let tStart = s.from + Double(s.pos) / rate
                        if tStart >= s.to || tStart > clock + 0.01 { continue }
                        if s.from > clock { continue }
                        fill(s)
                        s.seg.ingest(s.buf.audioBufferList, frames: Int(s.buf.frameLength), hostTime: base + secondsToHost(tStart))
                        srcs[i].pos += Int(s.buf.frameLength)
                        if s.from + Double(srcs[i].pos) / rate >= s.to { s.seg.closed.store(true, ordering: .releasing) }
                    }
                    clock += 0.01
                    usleep(stepMicros)   // ~20x real time, or real time with --parent-pid
                    if crash && clock >= 4 {
                        writerQ.sync { me.service(t0: t0); them.service(t0: t0) }
                        log.emit("selftest", "simulating crash (no header fix-up)")
                        _exit(9)
                    }
                }
                for s in srcs { s.seg.closed.store(true, ordering: .releasing) }
                control.async { self.finish(reason: "selftest", code: 0, stopHost: base + secondsToHost(9)) }
            }
        }
    }
}

// MARK: - CLI

let usage = """
usage: rec --out <dir> [--seconds N] [--overwrite] [--tap-only] [--parent-pid PID]

Records the microphone to <dir>/me.wav and system audio to <dir>/them.wav
(16 kHz mono 16-bit PCM) plus <dir>/capture.json, until SIGINT/SIGTERM or N seconds.

  --out <dir>    output directory (created if missing)
  --seconds N    stop after N seconds
  --overwrite    replace existing me.wav/them.wav (default: refuse)
  --tap-only     never add the output device as an aggregate sub-device
  --parent-pid PID  stop cleanly (stop_reason parent_exited) when process PID exits
  --help         show this help

Status lines on stderr: started, stopped, error: ..., warning: ..., gap: ...,
rebuild: ..., silent: ..., source: ..., watchdog: ...
Exit codes: 0 clean stop, 1 runtime error, 2 usage error, 3 stop timed out.
"""

func fail(_ msg: String, _ code: Int32 = 2) -> Never {
    fputs("error: \(msg)\n", stderr)
    exit(code)
}

signal(SIGPIPE, SIG_IGN)   // a parent closing our stderr pipe must not kill the recording
var args = Array(CommandLine.arguments.dropFirst())
var outDir: String?
var seconds: Double?
var overwrite = false
var tapOnly = false
var selftest: String?
var parentPid: pid_t?
while !args.isEmpty {
    let a = args.removeFirst()
    switch a {
    case "-h", "--help": print(usage); exit(0)
    case "--out":
        guard !args.isEmpty else { fail("--out needs a directory") }
        outDir = args.removeFirst()
    case "--seconds":
        guard !args.isEmpty, let v = Double(args.removeFirst()), v > 0, v.isFinite else { fail("--seconds needs a positive number") }
        seconds = v
    case "--overwrite": overwrite = true
    case "--tap-only": tapOnly = true
    case "--parent-pid":
        guard !args.isEmpty, let v = Int32(args.removeFirst()), v > 0 else { fail("--parent-pid needs a positive pid") }
        parentPid = v
    case "--selftest": selftest = "normal"
    case "--selftest-crash": selftest = "crash"
    default: fail("unknown argument \(a)\n\(usage)")
    }
}
guard let out = outDir else { fail("--out is required\n\(usage)") }
let outPath = URL(fileURLWithPath: out, isDirectory: true).standardizedFileURL.path
do {
    try FileManager.default.createDirectory(atPath: outPath, withIntermediateDirectories: true)
} catch { fail("cannot create \(outPath): \(error.localizedDescription)") }
var isDir: ObjCBool = false
guard FileManager.default.fileExists(atPath: outPath, isDirectory: &isDir), isDir.boolValue,
      access(outPath, W_OK) == 0 else { fail("\(outPath) is not a writable directory") }
if !overwrite {
    for f in ["me.wav", "them.wav"] where FileManager.default.fileExists(atPath: outPath + "/" + f) {
        fail("\(outPath)/\(f) exists (use --overwrite)")
    }
}

var wd = WatchdogConfig()
if selftest != nil { wd = WatchdogConfig(warnAfter: 1, firstRebuildAfter: 1.5, rebuildEvery: 600) }
let recorder: Recorder
do { recorder = try Recorder(outDir: outPath, overwrite: overwrite, wd: wd) }
catch { fail("\(error)", 1) }
recorder.parentPid = parentPid

if let mode = selftest {
    recorder.runSelftest(crash: mode == "crash")
} else {
    recorder.tapOnlyFlag = tapOnly
    recorder.start(seconds: seconds)
}
dispatchMain()
