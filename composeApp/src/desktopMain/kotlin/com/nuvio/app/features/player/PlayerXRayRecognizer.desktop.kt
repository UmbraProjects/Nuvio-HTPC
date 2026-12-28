package com.nuvio.app.features.player

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtLoggingLevel
import ai.onnxruntime.OrtSession
import co.touchlab.kermit.Logger
import com.nuvio.app.core.build.PackagedResources
import com.nuvio.app.core.storage.DesktopStorage
import com.nuvio.app.features.details.MetaPerson
import com.nuvio.app.features.home.components.OnnxRuntimeNatives
import com.nuvio.app.features.home.components.areaResample
import java.io.DataInputStream
import java.io.DataOutputStream
import java.net.HttpURLConnection
import java.net.URI
import java.nio.FloatBuffer
import java.nio.file.Files
import java.nio.file.Path
import java.nio.file.StandardCopyOption
import java.security.MessageDigest
import java.util.concurrent.locks.ReentrantLock
import kotlin.io.path.exists
import kotlin.io.path.inputStream
import kotlin.io.path.outputStream
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.math.sqrt
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitAll
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.sync.Semaphore
import kotlinx.coroutines.sync.withPermit
import kotlinx.coroutines.withContext
import org.jetbrains.skia.Bitmap
import org.jetbrains.skia.ColorAlphaType
import org.jetbrains.skia.ColorType
import org.jetbrains.skia.Image
import org.jetbrains.skia.ImageInfo

private val xrayLog = Logger.withTag("PlayerXRay")

/** A face detected by YuNet in source-image pixel coordinates, with 5 facial landmarks. */
internal data class DetectedFace(
    val score: Float,
    val x: Float,
    val y: Float,
    val width: Float,
    val height: Float,
    /** Five (x, y) pairs in source-image pixels: left eye, right eye, nose, left mouth, right mouth. */
    val landmarks: FloatArray,
)

/**
 * Desktop X-Ray face recognition: reuses `backdrop-framing/yunet.onnx` (with 5-point landmark
 * decoding) and `face-recognition/sface.onnx` (OpenCV Zoo SFace, Apache-2.0) on ONNX Runtime.
 *
 * Models load lazily on first pause and unload via [releaseIdleModels] so uninterrupted playback
 * pays zero CPU or RAM cost.
 */
internal actual object PlayerXRayRecognizer {
    actual val isSupported: Boolean = true

    /** Serialises ONNX inference so pause scans never pile up or compete for cores. */
    private val inferenceDispatcher = Dispatchers.Default.limitedParallelism(1)
    private val portraitFetchSemaphore = Semaphore(PortraitFetchConcurrency)

    private val sessionLock = Any()
    private var activeSessionKey: String = ""
    private val sessionSelfEnrolled = HashMap<String, MutableList<FloatArray>>()

    private val embeddingMemory = object : LinkedHashMap<String, FloatArray?>(128, 0.75f, true) {
        override fun removeEldestEntry(eldest: MutableMap.MutableEntry<String, FloatArray?>?) =
            size > MemoryEmbeddingEntries
    }

    /** Loads ONNX Runtime, YuNet and SFace once (result cached). Useful for tests / self-checks. */
    fun modelsAvailable(): Boolean = XRayModels.modelsAvailable()

    internal fun areModelsLoaded(): Boolean = XRayModels.isLoaded()

    fun releaseIdleModels(
        nowMs: Long = XRayModels.clockMs(),
        idleMs: Long = DefaultModelIdleMs,
    ): Boolean = XRayModels.releaseIfIdle(nowMs = nowMs, idleMs = idleMs)

    actual fun resetSession(sessionKey: String) {
        synchronized(sessionLock) {
            if (activeSessionKey == sessionKey) return
            activeSessionKey = sessionKey
            sessionSelfEnrolled.clear()
        }
    }

    actual suspend fun identifyCastInFrame(
        sessionKey: String,
        frame: CapturedVideoFrame,
        cast: List<MetaPerson>,
    ): List<XRayCastMatch> {
        if (cast.isEmpty() || frame.width <= 0 || frame.height <= 0) return emptyList()
        resetSession(sessionKey)

        val startedNs = System.nanoTime()
        // 1) Detect & embed faces in the paused frame first (with adaptive low-light gamma lift
        //    and tilted-head fallback). If there are no visible faces, skip portrait network work.
        val frameFaces = withContext(inferenceDispatcher) {
            extractPausedFrameEmbeddings(frame.rgba, frame.width, frame.height, maxFaces = MaxFrameFaces)
        }
        if (frameFaces.isEmpty()) {
            xrayLog.d { "No faces detected in ${frame.width}x${frame.height} paused frame" }
            return emptyList()
        }

        // 2) Resolve reference embeddings for the cast gallery (memory -> disk -> network + ONNX).
        val castGallery = buildCastGallery(sessionKey, cast)
        if (castGallery.isEmpty()) return emptyList()

        // 3) Closed-set 1-to-1 matching between detected faces and cast gallery.
        val matches = matchFaceEmbeddingsToCast(
            faceEmbeddings = frameFaces.map { it.second },
            castGallery = castGallery,
        )

        // 4) In-session self-enrollment: when a face matches strongly, remember its in-episode
        //    appearance (lighting, costume, beard, angle) for later pauses in the same session.
        if (matches.isNotEmpty()) {
            val bestByCast = matches.associateBy { it.key }
            for ((_, embedding) in frameFaces) {
                var topKey: String? = null
                var topScore = Float.NEGATIVE_INFINITY
                var secondScore = Float.NEGATIVE_INFINITY
                for ((key, refs) in castGallery) {
                    var best = Float.NEGATIVE_INFINITY
                    for (ref in refs) {
                        val s = cosineSimilarityUnit(embedding, ref)
                        if (s > best) best = s
                    }
                    if (best > topScore) {
                        secondScore = topScore
                        topScore = best
                        topKey = key
                    } else if (best > secondScore) {
                        secondScore = best
                    }
                }
                if (
                    topKey != null &&
                    topKey in bestByCast &&
                    topScore >= SelfEnrollMinScore &&
                    (secondScore == Float.NEGATIVE_INFINITY || topScore - secondScore >= SelfEnrollMinMargin)
                ) {
                    enrollInSession(sessionKey, topKey, embedding)
                }
            }
        }

        val elapsedMs = (System.nanoTime() - startedNs) / 1_000_000L
        xrayLog.d {
            val nameByKey = cast.associate { xrayCastKey(it) to it.name }
            val topSummary = frameFaces
                .map { (_, emb) ->
                    castGallery.entries
                        .map { (k, refs) -> (nameByKey[k] ?: k) to refs.maxOf { cosineSimilarityUnit(emb, it) } }
                        .sortedByDescending { it.second }
                        .take(2)
                }
                .sortedByDescending { it.firstOrNull()?.second ?: Float.NEGATIVE_INFINITY }
                .take(6)
                .joinToString("; ") { top ->
                    top.joinToString(", ") { (n, s) -> "$n:${"%.2f".format(java.util.Locale.ROOT, s)}" }
                }
            "X-Ray scan: ${frameFaces.size} face(s) in ${frame.width}x${frame.height}, " +
                "${castGallery.size} cast in gallery -> ${matches.size} match(es) in ${elapsedMs}ms [$topSummary]"
        }
        return matches
    }

    /**
     * Paused movie-frame face extractor: handles dim/low-key cinema lighting (adaptive gamma lift)
     * and tilted/lying-down heads (rotated-frame retry & upright re-alignment).
     */
    internal fun extractPausedFrameEmbeddings(
        rgba: ByteArray,
        width: Int,
        height: Int,
        maxFaces: Int = MaxFrameFaces,
    ): List<Pair<DetectedFace, FloatArray>> {
        val frameLuma = meanLuma(rgba, width, height)
        val isDarkFrame = frameLuma < DarkFrameLumaThreshold
        var liftedCache: ByteArray? = null
        fun lifted(): ByteArray = liftedCache ?: liftGammaRgba(rgba, DarkFrameGamma).also { liftedCache = it }

        // Pass 1: upright raw frame, plus gamma-lifted pass when dark or when raw finds nothing.
        val rawFaces = XRayModels.detectFaces(rgba, width, height, maxFaces, PausedFrameScoreThreshold)
        var sourceRgba = rgba
        var uprightFaces = rawFaces
        if (isDarkFrame || rawFaces.isEmpty()) {
            val liftedRgba = lifted()
            val liftedFaces = XRayModels.detectFaces(liftedRgba, width, height, maxFaces, PausedFrameScoreThreshold)
            if (liftedFaces.size > rawFaces.size ||
                (liftedFaces.isNotEmpty() && isDarkFrame &&
                    (rawFaces.isEmpty() || liftedFaces.maxOf { it.score } >= rawFaces.maxOf { it.score } - 0.05f))
            ) {
                sourceRgba = liftedRgba
                uprightFaces = liftedFaces
            }
        }

        // Pass 2a: if upright found faces, check if the best face is low-confidence (< 0.80) or
        // tilted (> 18°). YuNet can barely trigger on a 30–45° tilted head with skewed landmarks
        // that ruin SFace alignment; checking rotated copies finds the crisp upright orientation.
        if (uprightFaces.isNotEmpty()) {
            val primary = uprightFaces.maxByOrNull { it.width * it.height * it.score }!!
            val rollDeg = faceRollDegrees(primary.landmarks)
            if (primary.score < ConfidentUprightFaceScore || abs(rollDeg) > TiltedFaceRealignDeg) {
                val angles = buildList {
                    if (abs(rollDeg) > TiltedFaceRealignDeg) add((-rollDeg).coerceIn(-45.0, 45.0))
                    TiltedFallbackAnglesDeg.forEach { angle ->
                        if (none { abs(it - angle) < 10.0 }) add(angle)
                    }
                }
                var bestRotRgba: ByteArray? = null
                var bestRotFaces: List<DetectedFace> = emptyList()
                var bestRotScore = primary.score + 0.08f
                for (angle in angles) {
                    val rotated = rotateRgbaBilinear(sourceRgba, width, height, angle)
                    val rotFaces = XRayModels.detectFaces(rotated, width, height, maxFaces, PausedFrameScoreThreshold)
                    val topScore = rotFaces.maxOfOrNull { it.score } ?: 0f
                    if (topScore > bestRotScore) {
                        bestRotScore = topScore
                        bestRotRgba = rotated
                        bestRotFaces = rotFaces
                    }
                }
                if (bestRotRgba != null && bestRotFaces.isNotEmpty()) {
                    val rotEmbs = XRayModels.embedDetectedFaces(bestRotRgba, width, height, bestRotFaces)
                    if (rotEmbs.isNotEmpty()) return rotEmbs
                }
            }
            // For faces in shadow on an otherwise well-lit frame, embed from the gamma-lifted copy.
            val results = ArrayList<Pair<DetectedFace, FloatArray>>(uprightFaces.size)
            for (face in uprightFaces) {
                val faceSource = if (sourceRgba === rgba && boxMeanLuma(rgba, width, height, face) < DarkFaceLumaThreshold) {
                    lifted()
                } else {
                    sourceRgba
                }
                val emb = XRayModels.embedDetectedFaces(faceSource, width, height, listOf(face)).firstOrNull()
                if (emb != null) results += emb
            }
            if (results.isNotEmpty()) return results
        }

        // Pass 2b: tilted-head fallback when upright passes found zero faces (e.g. lying in bed).
        val fallbackBase = if (isDarkFrame) lifted() else rgba
        for (deg in TiltedFallbackAnglesDeg) {
            val rotated = rotateRgbaBilinear(fallbackBase, width, height, deg)
            val rotFaces = XRayModels.detectFaces(rotated, width, height, maxFaces, PausedFrameScoreThreshold)
            if (rotFaces.isNotEmpty()) {
                val embs = XRayModels.embedDetectedFaces(rotated, width, height, rotFaces)
                if (embs.isNotEmpty()) return embs
            }
        }
        // If frame wasn't globally dark, try lifted + tilted once (e.g. dark tilted face on bright wall).
        if (!isDarkFrame) {
            val liftedRgba = lifted()
            for (deg in TiltedFallbackAnglesDeg) {
                val rotated = rotateRgbaBilinear(liftedRgba, width, height, deg)
                val rotFaces = XRayModels.detectFaces(rotated, width, height, maxFaces, PausedFrameScoreThreshold)
                if (rotFaces.isNotEmpty()) {
                    val embs = XRayModels.embedDetectedFaces(rotated, width, height, rotFaces)
                    if (embs.isNotEmpty()) return embs
                }
            }
        }
        return emptyList()
    }

    /**
     * Runs YuNet + 5-point alignment + SFace on raw RGBA_8888 pixels. Exposed internally for tests.
     */
    internal fun extractFaceEmbeddings(
        rgba: ByteArray,
        width: Int,
        height: Int,
        maxFaces: Int = MaxFrameFaces,
    ): List<Pair<DetectedFace, FloatArray>> = XRayModels.extractEmbeddings(rgba, width, height, maxFaces)

    /**
     * Detects faces with 5-point landmarks on raw RGBA_8888 pixels. Exposed internally for tests.
     */
    internal fun detectFacesWithLandmarks(
        rgba: ByteArray,
        width: Int,
        height: Int,
        maxFaces: Int = MaxFrameFaces,
    ): List<DetectedFace> = XRayModels.detectFaces(rgba, width, height, maxFaces)

    private fun enrollInSession(sessionKey: String, castKey: String, embedding: FloatArray) {
        synchronized(sessionLock) {
            if (activeSessionKey != sessionKey) return
            val list = sessionSelfEnrolled.getOrPut(castKey) { ArrayList(MaxSelfEnrolledPerActor) }
            // Don't add near-identical duplicates from re-pausing on the same shot.
            if (list.any { cosineSimilarityUnit(it, embedding) > 0.88f }) return
            if (list.size >= MaxSelfEnrolledPerActor) list.removeAt(0)
            list += embedding
        }
    }

    private suspend fun buildCastGallery(
        sessionKey: String,
        cast: List<MetaPerson>,
    ): Map<String, List<FloatArray>> {
        // Collect candidate reference image URLs per cast member (actor photo + TVDB character portrait).
        val urlsByCast = LinkedHashMap<String, List<String>>()
        for (person in cast) {
            val urls = buildList(2) {
                person.photo?.trim()?.takeIf { it.startsWith("http://") || it.startsWith("https://") }?.let(::add)
                person.characterImage?.trim()?.takeIf { it.startsWith("http://") || it.startsWith("https://") }
                    ?.takeIf { it !in this }
                    ?.let(::add)
            }
            if (urls.isNotEmpty()) {
                urlsByCast[xrayCastKey(person)] = urls
            }
        }
        if (urlsByCast.isEmpty()) return emptyMap()

        val allUrls = urlsByCast.values.flatten().distinct()
        val resolvedByUrl = HashMap<String, FloatArray?>(allUrls.size)
        val uncachedUrls = ArrayList<String>()

        for (url in allUrls) {
            val hit = synchronized(embeddingMemory) {
                if (embeddingMemory.containsKey(url)) true to embeddingMemory[url] else false to null
            }
            if (hit.first) {
                resolvedByUrl[url] = hit.second
            } else {
                uncachedUrls += url
            }
        }

        // Check disk cache before touching the network.
        val missingUrls = ArrayList<String>()
        if (uncachedUrls.isNotEmpty()) {
            withContext(Dispatchers.IO) {
                for (url in uncachedUrls) {
                    val diskEntry = XRayEmbeddingDiskCache.read(url)
                    if (diskEntry != null) {
                        resolvedByUrl[url] = diskEntry.embedding
                        synchronized(embeddingMemory) { embeddingMemory[url] = diskEntry.embedding }
                    } else {
                        missingUrls += url
                    }
                }
            }
        }

        // Fetch and embed any portraits not yet cached on disk.
        if (missingUrls.isNotEmpty()) {
            val fetched = coroutineScope {
                missingUrls.map { url ->
                    async(Dispatchers.IO) {
                        portraitFetchSemaphore.withPermit {
                            url to downloadImageBytes(url)
                        }
                    }
                }.awaitAll()
            }
            for ((url, bytes) in fetched) {
                if (bytes == null) continue
                val embedding = withContext(inferenceDispatcher) {
                    embedPortraitBytes(bytes)
                }
                resolvedByUrl[url] = embedding
                synchronized(embeddingMemory) { embeddingMemory[url] = embedding }
                withContext(Dispatchers.IO) {
                    XRayEmbeddingDiskCache.write(url, embedding)
                }
            }
        }

        val gallery = LinkedHashMap<String, List<FloatArray>>(urlsByCast.size)
        val enrolledSnapshot = synchronized(sessionLock) {
            if (activeSessionKey == sessionKey) {
                sessionSelfEnrolled.mapValues { it.value.toList() }
            } else {
                emptyMap()
            }
        }
        for ((castKey, urls) in urlsByCast) {
            val refs = ArrayList<FloatArray>(urls.size + MaxSelfEnrolledPerActor)
            for (url in urls) {
                resolvedByUrl[url]?.let { refs += it }
            }
            enrolledSnapshot[castKey]?.let { refs.addAll(it) }
            if (refs.isNotEmpty()) {
                gallery[castKey] = refs
            }
        }
        return gallery
    }

    internal fun embedPortraitBytes(encodedBytes: ByteArray): FloatArray? {
        val skiaImage = runCatching { Image.makeFromEncoded(encodedBytes) }.getOrNull() ?: return null
        val bitmap = Bitmap()
        try {
            val w = skiaImage.width
            val h = skiaImage.height
            if (w <= 0 || h <= 0) return null
            val info = ImageInfo(w, h, ColorType.RGBA_8888, ColorAlphaType.UNPREMUL)
            if (!bitmap.allocPixels(info)) return null
            if (!skiaImage.readPixels(bitmap)) return null
            val rgba = bitmap.readPixels(info, w * 4, 0, 0) ?: return null
            // Portraits have one primary face; pick the largest/highest-confidence detected face.
            val faces = extractFaceEmbeddings(rgba, w, h, maxFaces = 3)
            if (faces.isEmpty()) return null
            return faces.maxByOrNull { (face, _) -> face.width * face.height * face.score }?.second
        } finally {
            runCatching { bitmap.close() }
            runCatching { skiaImage.close() }
        }
    }

    private fun downloadImageBytes(url: String): ByteArray? = runCatching {
        val connection = (URI.create(url).toURL().openConnection() as HttpURLConnection).apply {
            connectTimeout = PortraitConnectTimeoutMs
            readTimeout = PortraitReadTimeoutMs
            instanceFollowRedirects = true
            setRequestProperty("User-Agent", "NuvioDesktop/1.0")
        }
        try {
            if (connection.responseCode !in 200..299) return@runCatching null
            connection.inputStream.use { input ->
                val buffer = java.io.ByteArrayOutputStream()
                val chunk = ByteArray(16 * 1024)
                var total = 0
                while (true) {
                    val read = input.read(chunk)
                    if (read <= 0) break
                    total += read
                    if (total > MaxPortraitBytes) return@runCatching null
                    buffer.write(chunk, 0, read)
                }
                buffer.toByteArray()
            }
        } finally {
            connection.disconnect()
        }
    }.getOrNull()

    internal const val DefaultModelIdleMs = 20_000L
    private const val MemoryEmbeddingEntries = 256
    private const val MaxFrameFaces = 10
    private const val MaxSelfEnrolledPerActor = 2
    private const val SelfEnrollMinScore = 0.52f
    private const val SelfEnrollMinMargin = 0.12f
    private const val PortraitFetchConcurrency = 4
    private const val PortraitConnectTimeoutMs = 5_000
    private const val PortraitReadTimeoutMs = 5_000
    private const val MaxPortraitBytes = 4 * 1024 * 1024
}

/**
 * Lazily loaded YuNet + SFace ONNX sessions, independent of U2-Netp saliency so pausing playback
 * never allocates saliency tensors.
 */
private class XRayModels private constructor(
    private val environment: OrtEnvironment,
    private val detector: OrtSession,
    private val recognizer: OrtSession,
) {
    fun detectFaces(
        rgba: ByteArray,
        width: Int,
        height: Int,
        maxFaces: Int,
        scoreThreshold: Float = FaceScoreThreshold,
    ): List<DetectedFace> {
        val side = YuNetInputSize
        val scale = side.toFloat() / max(width, height)
        val scaledWidth = (width * scale).roundToInt().coerceIn(1, side)
        val scaledHeight = (height * scale).roundToInt().coerceIn(1, side)
        val rgb = areaResample(rgba, width, height, scaledWidth, scaledHeight)
        val plane = side * side
        val input = FloatArray(3 * plane)
        // YuNet expects BGR 0..255 padded bottom/right to 640x640.
        for (y in 0 until scaledHeight) {
            for (x in 0 until scaledWidth) {
                val source = (y * scaledWidth + x) * 3
                val target = y * side + x
                input[target] = rgb[source + 2]
                input[plane + target] = rgb[source + 1]
                input[2 * plane + target] = rgb[source]
            }
        }

        val candidates = ArrayList<DetectedFace>()
        OnnxTensor.createTensor(
            environment,
            FloatBuffer.wrap(input),
            longArrayOf(1, 3, side.toLong(), side.toLong()),
        ).use { tensor ->
            detector.run(mapOf(detector.inputNames.first() to tensor)).use { result ->
                fun output(name: String): FloatBuffer = (result.get(name).get() as OnnxTensor).floatBuffer
                for (stride in YuNetStrides) {
                    val columns = side / stride
                    val cls = output("cls_$stride")
                    val obj = output("obj_$stride")
                    val box = output("bbox_$stride")
                    val kps = output("kps_$stride")
                    val anchors = cls.remaining()
                    for (index in 0 until anchors) {
                        val score = sqrt(cls.get(index).coerceIn(0f, 1f) * obj.get(index).coerceIn(0f, 1f))
                        if (score < scoreThreshold) continue
                        val row = index / columns
                        val column = index % columns
                        val cx = (column + box.get(index * 4)) * stride
                        val cy = (row + box.get(index * 4 + 1)) * stride
                        val bw = exp(box.get(index * 4 + 2)) * stride
                        val bh = exp(box.get(index * 4 + 3)) * stride
                        if (bw < MinFaceSizeInDetector || bh < MinFaceSizeInDetector) continue

                        val landmarks = FloatArray(10)
                        val kpsBase = index * 10
                        for (k in 0 until 5) {
                            val kx = (column + kps.get(kpsBase + k * 2)) * stride
                            val ky = (row + kps.get(kpsBase + k * 2 + 1)) * stride
                            landmarks[k * 2] = kx / scale
                            landmarks[k * 2 + 1] = ky / scale
                        }
                        candidates += DetectedFace(
                            score = score,
                            x = (cx - bw / 2f) / scale,
                            y = (cy - bh / 2f) / scale,
                            width = bw / scale,
                            height = bh / scale,
                            landmarks = landmarks,
                        )
                    }
                }
            }
        }

        candidates.sortByDescending { it.score }
        val kept = ArrayList<DetectedFace>(min(candidates.size, maxFaces))
        for (candidate in candidates) {
            if (kept.all { faceIou(it, candidate) <= FaceNmsThreshold }) {
                kept += candidate
                if (kept.size >= maxFaces) break
            }
        }
        return kept
    }

    fun embedDetectedFaces(
        rgba: ByteArray,
        width: Int,
        height: Int,
        faces: List<DetectedFace>,
    ): List<Pair<DetectedFace, FloatArray>> {
        if (faces.isEmpty()) return emptyList()
        val inputName = recognizer.inputNames.first()
        val shape = longArrayOf(1, 3, SFaceInputSize.toLong(), SFaceInputSize.toLong())
        fun runSingle(tensorData: FloatArray): FloatArray? {
            val raw = OnnxTensor.createTensor(environment, FloatBuffer.wrap(tensorData), shape).use { tensor ->
                recognizer.run(mapOf(inputName to tensor)).use { result ->
                    val buffer = (result.get(0) as OnnxTensor).floatBuffer
                    FloatArray(buffer.remaining()).also { buffer.get(it) }
                }
            }
            return l2Normalize(raw)
        }
        val results = ArrayList<Pair<DetectedFace, FloatArray>>(faces.size)
        for (face in faces) {
            val alignedInput = alignFaceToSFaceTensor(rgba, width, height, face.landmarks) ?: continue
            val orig = runSingle(alignedInput) ?: continue
            // Horizontal-flip test-time augmentation: averaging the original and mirrored aligned
            // face embeddings improves off-angle and 3/4-profile matching against frontal headshots.
            val flipped = runSingle(flipSFaceTensorHorizontal(alignedInput))
            val unit = if (flipped != null && flipped.size == orig.size) {
                val avg = FloatArray(orig.size) { orig[it] + flipped[it] }
                l2Normalize(avg) ?: orig
            } else {
                orig
            }
            results += face to unit
        }
        return results
    }

    fun extractEmbeddings(
        rgba: ByteArray,
        width: Int,
        height: Int,
        maxFaces: Int,
        scoreThreshold: Float = FaceScoreThreshold,
    ): List<Pair<DetectedFace, FloatArray>> {
        val faces = detectFaces(rgba, width, height, maxFaces, scoreThreshold)
        return embedDetectedFaces(rgba, width, height, faces)
    }

    fun close() {
        runCatching { detector.close() }
        runCatching { recognizer.close() }
    }

    companion object {
        private val sessionLock = ReentrantLock()
        @Volatile private var loaded: XRayModels? = null
        @Volatile private var failed = false
        @Volatile private var lastUsedAtMs = 0L
        @Volatile internal var clockMs: () -> Long = System::currentTimeMillis

        fun isLoaded(): Boolean = loaded != null

        fun modelsAvailable(): Boolean {
            sessionLock.lock()
            try {
                getLocked() ?: return false
                lastUsedAtMs = clockMs()
                return true
            } finally {
                sessionLock.unlock()
            }
        }

        fun detectFaces(
            rgba: ByteArray,
            width: Int,
            height: Int,
            maxFaces: Int,
            scoreThreshold: Float = FaceScoreThreshold,
        ): List<DetectedFace> {
            sessionLock.lock()
            try {
                val models = getLocked() ?: return emptyList()
                return try {
                    models.detectFaces(rgba, width, height, maxFaces, scoreThreshold)
                } finally {
                    lastUsedAtMs = clockMs()
                }
            } finally {
                sessionLock.unlock()
            }
        }

        fun embedDetectedFaces(
            rgba: ByteArray,
            width: Int,
            height: Int,
            faces: List<DetectedFace>,
        ): List<Pair<DetectedFace, FloatArray>> {
            sessionLock.lock()
            try {
                val models = getLocked() ?: return emptyList()
                return try {
                    models.embedDetectedFaces(rgba, width, height, faces)
                } finally {
                    lastUsedAtMs = clockMs()
                }
            } finally {
                sessionLock.unlock()
            }
        }

        fun extractEmbeddings(
            rgba: ByteArray,
            width: Int,
            height: Int,
            maxFaces: Int,
            scoreThreshold: Float = FaceScoreThreshold,
        ): List<Pair<DetectedFace, FloatArray>> {
            sessionLock.lock()
            try {
                val models = getLocked() ?: return emptyList()
                return try {
                    models.extractEmbeddings(rgba, width, height, maxFaces, scoreThreshold)
                } finally {
                    lastUsedAtMs = clockMs()
                }
            } finally {
                sessionLock.unlock()
            }
        }

        fun releaseIfIdle(nowMs: Long, idleMs: Long): Boolean {
            if (loaded == null) return false
            if (idleMs > 0L && nowMs - lastUsedAtMs < idleMs) return false
            if (!sessionLock.tryLock()) return false
            val toClose = try {
                val current = loaded ?: return false
                if (idleMs > 0L && nowMs - lastUsedAtMs < idleMs) return false
                loaded = null
                current
            } finally {
                sessionLock.unlock()
            }
            toClose.close()
            xrayLog.i { "Released idle X-Ray face recognition ONNX sessions" }
            return true
        }

        private fun getLocked(): XRayModels? {
            loaded?.let { return it }
            if (failed) return null
            return runCatching { load() }
                .onFailure {
                    failed = true
                    xrayLog.w(it) { "X-Ray face recognition models unavailable" }
                }
                .getOrNull()
                ?.also {
                    loaded = it
                    lastUsedAtMs = clockMs()
                }
        }

        private fun load(): XRayModels {
            OnnxRuntimeNatives.install()
            val environment = OrtEnvironment.getEnvironment()
            fun session(resourcePath: String): OrtSession {
                val bytes = checkNotNull(PackagedResources.open(resourcePath)) {
                    "Missing model resource $resourcePath"
                }.use { it.readBytes() }
                return OrtSession.SessionOptions().use { options ->
                    options.setIntraOpNumThreads(2)
                    options.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                    // Suppress harmless initializer-in-graph-inputs warnings from SFace's ONNX export.
                    options.setSessionLogLevel(OrtLoggingLevel.ORT_LOGGING_LEVEL_ERROR)
                    // Match HeroBackdropFramer: keep ONNX Runtime from retaining huge CPU arena slabs.
                    options.setCPUArenaAllocator(false)
                    options.setMemoryPatternOptimization(false)
                    environment.createSession(bytes, options)
                }
            }
            val detector = session("backdrop-framing/yunet.onnx")
            val recognizer = try {
                session("face-recognition/sface.onnx")
            } catch (error: Throwable) {
                runCatching { detector.close() }
                throw error
            }
            return XRayModels(environment, detector, recognizer)
        }
    }
}

/**
 * Estimates a proper 2D similarity transform (uniform scale, rotation, translation) mapping
 * [srcLandmarks] (5 `(x, y)` pairs) onto OpenCV `FaceRecognizerSF`'s canonical 112x112 coordinates,
 * then bilinearly warps [rgba] into an NCHW `[1, 3, 112, 112]` float32 RGB (0..255) tensor.
 *
 * Matches `cv::FaceRecognizerSF::alignCrop` + `blobFromImage(aligned, 1.0, (112,112), (0,0,0), swapRB=true)`.
 */
internal fun alignFaceToSFaceTensor(
    rgba: ByteArray,
    width: Int,
    height: Int,
    srcLandmarks: FloatArray,
): FloatArray? {
    if (srcLandmarks.size < 10 || width <= 0 || height <= 0) return null

    var mx = 0.0
    var my = 0.0
    var mu = 0.0
    var mv = 0.0
    for (i in 0 until 5) {
        mx += srcLandmarks[i * 2]
        my += srcLandmarks[i * 2 + 1]
        mu += SFaceTemplate[i * 2]
        mv += SFaceTemplate[i * 2 + 1]
    }
    mx /= 5.0
    my /= 5.0
    mu /= 5.0
    mv /= 5.0

    var denom = 0.0
    var numA = 0.0
    var numB = 0.0
    for (i in 0 until 5) {
        val dx = srcLandmarks[i * 2] - mx
        val dy = srcLandmarks[i * 2 + 1] - my
        val du = SFaceTemplate[i * 2] - mu
        val dv = SFaceTemplate[i * 2 + 1] - mv
        denom += dx * dx + dy * dy
        numA += dx * du + dy * dv
        numB += dx * dv - dy * du
    }
    if (denom < 1e-6) return null

    val a = numA / denom
    val b = numB / denom
    val det = a * a + b * b
    if (det < 1e-10) return null
    val tx = mu - (a * mx - b * my)
    val ty = mv - (b * mx + a * my)

    val invA = a / det
    val invB = b / det
    val side = SFaceInputSize
    val plane = side * side
    val out = FloatArray(3 * plane)
    val maxX = width - 1
    val maxY = height - 1

    for (v in 0 until side) {
        val dv = v - ty
        val rowOffset = v * side
        for (u in 0 until side) {
            val du = u - tx
            val sx = invA * du + invB * dv
            val sy = -invB * du + invA * dv
            val ix = floor(sx).toInt()
            val iy = floor(sy).toInt()
            val fx = (sx - ix).toFloat()
            val fy = (sy - iy).toFloat()
            val x0 = ix.coerceIn(0, maxX)
            val y0 = iy.coerceIn(0, maxY)
            val x1 = (ix + 1).coerceIn(0, maxX)
            val y1 = (iy + 1).coerceIn(0, maxY)

            val w00 = (1f - fx) * (1f - fy)
            val w10 = fx * (1f - fy)
            val w01 = (1f - fx) * fy
            val w11 = fx * fy

            val p00 = (y0 * width + x0) * 4
            val p10 = (y0 * width + x1) * 4
            val p01 = (y1 * width + x0) * 4
            val p11 = (y1 * width + x1) * 4

            val r = (rgba[p00].toInt() and 0xFF) * w00 +
                (rgba[p10].toInt() and 0xFF) * w10 +
                (rgba[p01].toInt() and 0xFF) * w01 +
                (rgba[p11].toInt() and 0xFF) * w11
            val g = (rgba[p00 + 1].toInt() and 0xFF) * w00 +
                (rgba[p10 + 1].toInt() and 0xFF) * w10 +
                (rgba[p01 + 1].toInt() and 0xFF) * w01 +
                (rgba[p11 + 1].toInt() and 0xFF) * w11
            val bl = (rgba[p00 + 2].toInt() and 0xFF) * w00 +
                (rgba[p10 + 2].toInt() and 0xFF) * w10 +
                (rgba[p01 + 2].toInt() and 0xFF) * w01 +
                (rgba[p11 + 2].toInt() and 0xFF) * w11

            val dst = rowOffset + u
            out[dst] = r
            out[plane + dst] = g
            out[2 * plane + dst] = bl
        }
    }
    return out
}

internal fun flipSFaceTensorHorizontal(tensor: FloatArray): FloatArray {
    val side = SFaceInputSize
    val plane = side * side
    val out = FloatArray(tensor.size)
    for (c in 0 until 3) {
        val base = c * plane
        for (y in 0 until side) {
            val row = base + y * side
            for (x in 0 until side) {
                out[row + x] = tensor[row + (side - 1 - x)]
            }
        }
    }
    return out
}

internal fun l2Normalize(vector: FloatArray): FloatArray? {
    var sumSq = 0.0
    for (v in vector) sumSq += v.toDouble() * v.toDouble()
    val norm = sqrt(sumSq)
    if (norm < 1e-8 || !norm.isFinite()) return null
    val inv = (1.0 / norm).toFloat()
    return FloatArray(vector.size) { vector[it] * inv }
}

private fun faceIou(a: DetectedFace, b: DetectedFace): Float {
    val overlapW = (min(a.x + a.width, b.x + b.width) - max(a.x, b.x)).coerceAtLeast(0f)
    val overlapH = (min(a.y + a.height, b.y + b.height) - max(a.y, b.y)).coerceAtLeast(0f)
    val overlap = overlapW * overlapH
    val union = a.width * a.height + b.width * b.height - overlap
    return if (union > 0f) overlap / union else 0f
}

/**
 * Tiny binary disk cache of portrait embeddings (`517 bytes` per cached portrait URL, including
 * negative hits when a portrait has no detectable face so we never re-fetch it).
 */
private object XRayEmbeddingDiskCache {
    private const val Version = 2

    data class Entry(val embedding: FloatArray?)

    private val directory: Path by lazy {
        DesktopStorage.rootDir.resolve("cache").resolve("xray-faces").also { Files.createDirectories(it) }
    }

    fun read(url: String): Entry? = runCatching {
        val file = directory.resolve(fileName(url))
        if (!file.exists()) return null
        DataInputStream(file.inputStream().buffered()).use { input ->
            if (input.readInt() != Version) return null
            val hasFace = input.readByte().toInt() != 0
            if (!hasFace) return Entry(null)
            val dim = input.readInt()
            if (dim <= 0 || dim > 2048) return null
            val vec = FloatArray(dim) { input.readFloat() }
            Entry(vec)
        }
    }.getOrNull()

    fun write(url: String, embedding: FloatArray?) {
        runCatching {
            val target = directory.resolve(fileName(url))
            val partial = directory.resolve("${fileName(url)}.part")
            DataOutputStream(partial.outputStream().buffered()).use { out ->
                out.writeInt(Version)
                if (embedding == null) {
                    out.writeByte(0)
                } else {
                    out.writeByte(1)
                    out.writeInt(embedding.size)
                    for (v in embedding) out.writeFloat(v)
                }
            }
            Files.move(partial, target, StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE)
        }
    }

    private fun fileName(url: String): String {
        val digest = MessageDigest.getInstance("SHA-256").digest(url.toByteArray())
        return buildString(digest.size * 2 + 4) {
            for (byte in digest) {
                val n = byte.toInt() and 0xFF
                append(HexChars[n ushr 4])
                append(HexChars[n and 0x0F])
            }
            append(".bin")
        }
    }

    private const val HexChars = "0123456789abcdef"
}

private fun meanLuma(rgba: ByteArray, width: Int, height: Int): Float {
    val totalPixels = width * height
    if (totalPixels <= 0) return 128f
    val step = max(1, totalPixels / 2048)
    var sum = 0.0
    var count = 0
    var idx = 0
    while (idx < totalPixels) {
        val p = idx * 4
        val r = rgba[p].toInt() and 0xFF
        val g = rgba[p + 1].toInt() and 0xFF
        val b = rgba[p + 2].toInt() and 0xFF
        sum += 0.299 * r + 0.587 * g + 0.114 * b
        count++
        idx += step
    }
    return if (count > 0) (sum / count).toFloat() else 128f
}

private fun boxMeanLuma(rgba: ByteArray, width: Int, height: Int, face: DetectedFace): Float {
    val x0 = face.x.toInt().coerceIn(0, width - 1)
    val y0 = face.y.toInt().coerceIn(0, height - 1)
    val x1 = (face.x + face.width).toInt().coerceIn(x0 + 1, width)
    val y1 = (face.y + face.height).toInt().coerceIn(y0 + 1, height)
    val stepX = max(1, (x1 - x0) / 16)
    val stepY = max(1, (y1 - y0) / 16)
    var sum = 0.0
    var count = 0
    var y = y0
    while (y < y1) {
        var x = x0
        val row = y * width
        while (x < x1) {
            val p = (row + x) * 4
            sum += 0.299 * (rgba[p].toInt() and 0xFF) +
                0.587 * (rgba[p + 1].toInt() and 0xFF) +
                0.114 * (rgba[p + 2].toInt() and 0xFF)
            count++
            x += stepX
        }
        y += stepY
    }
    return if (count > 0) (sum / count).toFloat() else 128f
}

private fun liftGammaRgba(rgba: ByteArray, gamma: Double): ByteArray {
    val lut = ByteArray(256) { i -> ((i / 255.0).pow(gamma) * 255.0).roundToInt().coerceIn(0, 255).toByte() }
    val out = ByteArray(rgba.size)
    var i = 0
    while (i + 3 < rgba.size) {
        out[i] = lut[rgba[i].toInt() and 0xFF]
        out[i + 1] = lut[rgba[i + 1].toInt() and 0xFF]
        out[i + 2] = lut[rgba[i + 2].toInt() and 0xFF]
        out[i + 3] = 0xFF.toByte()
        i += 4
    }
    return out
}

/** Eye-line roll angle in degrees (+ = clockwise tilt in image space). */
private fun faceRollDegrees(landmarks: FloatArray): Double {
    if (landmarks.size < 4) return 0.0
    val dx = (landmarks[2] - landmarks[0]).toDouble()
    val dy = (landmarks[3] - landmarks[1]).toDouble()
    return Math.toDegrees(atan2(dy, dx))
}

/** Rotates [rgba] around its centre by [degrees] (positive = clockwise) into a same-size frame. */
private fun rotateRgbaBilinear(rgba: ByteArray, width: Int, height: Int, degrees: Double): ByteArray {
    val rad = Math.toRadians(degrees)
    val c = cos(rad)
    val s = sin(rad)
    val cx = width * 0.5
    val cy = height * 0.5
    val maxX = width - 1
    val maxY = height - 1
    val out = ByteArray(width * height * 4)
    for (y in 0 until height) {
        val dy = y - cy
        val dstRow = y * width
        for (x in 0 until width) {
            val dx = x - cx
            val sx = c * dx + s * dy + cx
            val sy = -s * dx + c * dy + cy
            val dst = (dstRow + x) * 4
            if (sx >= 0.0 && sx <= maxX && sy >= 0.0 && sy <= maxY) {
                val ix = floor(sx).toInt()
                val iy = floor(sy).toInt()
                val fx = (sx - ix).toFloat()
                val fy = (sy - iy).toFloat()
                val x1 = min(ix + 1, maxX)
                val y1 = min(iy + 1, maxY)
                val w00 = (1f - fx) * (1f - fy)
                val w10 = fx * (1f - fy)
                val w01 = (1f - fx) * fy
                val w11 = fx * fy
                val p00 = (iy * width + ix) * 4
                val p10 = (iy * width + x1) * 4
                val p01 = (y1 * width + ix) * 4
                val p11 = (y1 * width + x1) * 4
                out[dst] = ((rgba[p00].toInt() and 0xFF) * w00 + (rgba[p10].toInt() and 0xFF) * w10 +
                    (rgba[p01].toInt() and 0xFF) * w01 + (rgba[p11].toInt() and 0xFF) * w11).roundToInt().toByte()
                out[dst + 1] = ((rgba[p00 + 1].toInt() and 0xFF) * w00 + (rgba[p10 + 1].toInt() and 0xFF) * w10 +
                    (rgba[p01 + 1].toInt() and 0xFF) * w01 + (rgba[p11 + 1].toInt() and 0xFF) * w11).roundToInt().toByte()
                out[dst + 2] = ((rgba[p00 + 2].toInt() and 0xFF) * w00 + (rgba[p10 + 2].toInt() and 0xFF) * w10 +
                    (rgba[p01 + 2].toInt() and 0xFF) * w01 + (rgba[p11 + 2].toInt() and 0xFF) * w11).roundToInt().toByte()
                out[dst + 3] = 0xFF.toByte()
            } else {
                out[dst + 3] = 0xFF.toByte()
            }
        }
    }
    return out
}

private const val YuNetInputSize = 640
private val YuNetStrides = intArrayOf(8, 16, 32)
private const val FaceScoreThreshold = 0.55f
private const val PausedFrameScoreThreshold = 0.42f
private const val FaceNmsThreshold = 0.30f
private const val MinFaceSizeInDetector = 12f
private const val SFaceInputSize = 112
private const val DarkFrameLumaThreshold = 90f
private const val DarkFaceLumaThreshold = 82f
private const val DarkFrameGamma = 0.55
private const val ConfidentUprightFaceScore = 0.80f
private const val TiltedFaceRealignDeg = 18.0
private val TiltedFallbackAnglesDeg = doubleArrayOf(-35.0, 35.0)

/** OpenCV `FaceRecognizerSF::alignCrop` 5-point canonical template in 112x112 coordinates. */
private val SFaceTemplate = doubleArrayOf(
    38.2946, 51.6963, // Left eye (viewer's left)
    73.5318, 51.5014, // Right eye (viewer's right)
    56.0252, 71.7366, // Nose tip
    41.5493, 92.3655, // Left mouth corner
    70.7299, 92.2041, // Right mouth corner
)
