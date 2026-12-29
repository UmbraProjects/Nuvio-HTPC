package com.nuvio.app.features.player.desktop

import com.nuvio.app.features.player.CapturedVideoFrame
import kotlin.math.abs
import kotlin.math.roundToInt
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeoutOrNull
import org.jetbrains.skia.Bitmap
import org.jetbrains.skia.ColorAlphaType
import org.jetbrains.skia.ColorType
import org.jetbrains.skia.ImageInfo

/**
 * Single frames from other seconds of a stream, taken by a second, silent player nobody sees: the software player of
 * the hover trailers (SoftwareTrailerPlayer in player_bridge.cpp), opened paused. The video on screen doesn't move.
 */
internal object SideFrameGrabber {
    private const val FIRST_FRAME_TIMEOUT_MS = 10_000L
    private const val NEXT_FRAME_TIMEOUT_MS = 6_000L

    /** After a seek the player may draw the old picture once more before the new one. */
    private const val SETTLE_MS = 150L

    /** Further away than this it isn't that second: past the end, or a host that can't seek. */
    private const val MAX_OFF_MS = 1_000L
    private const val POLL_MS = 15L
    private const val STATE_FAILED = 3

    /** The bridge renders no larger than this; asking for more would never give a frame of the size asked for. */
    private const val MAX_WIDTH = 1920.0
    private const val MAX_HEIGHT = 1080.0

    /** One frame for each of [positionsMs], about [width] x [height]. Null where none came in time. */
    suspend fun grab(
        url: String,
        headerLines: List<String>,
        positionsMs: List<Long>,
        width: Int,
        height: Int,
    ): List<CapturedVideoFrame?> = withContext(Dispatchers.IO) {
        val none = positionsMs.map { null }
        if (positionsMs.isEmpty() || width < 16 || height < 16) return@withContext none
        val scale = minOf(1.0, MAX_WIDTH / width, MAX_HEIGHT / height)
        val info = ImageInfo(
            (width * scale).roundToInt(),
            (height * scale).roundToInt(),
            ColorType.BGRA_8888,
            ColorAlphaType.OPAQUE,
        )
        val player = try {
            NativePlayerBridge.swTrailerCreate(url, options(headerLines, positionsMs.first()).toTypedArray())
        } catch (_: UnsatisfiedLinkError) {
            0L // a bridge without it, as on macOS
        }
        if (player == 0L) return@withContext none
        val bitmap = Bitmap()
        try {
            if (!bitmap.allocPixels(info)) return@withContext none
            val address = bitmap.peekPixels()?.addr ?: return@withContext none
            NativePlayerBridge.swTrailerSetSize(player, info.width, info.height)
            var serial = 0L
            suspend fun newer(timeoutMs: Long): Boolean = withTimeoutOrNull(timeoutMs) {
                while (true) {
                    val copied = NativePlayerBridge.swTrailerCopyFrame(
                        player, address, info.width, info.height, bitmap.rowBytes.toLong(), serial,
                    )
                    if (copied > 0L) {
                        serial = copied
                        break
                    }
                    if (NativePlayerBridge.swTrailerState(player) == STATE_FAILED) return@withTimeoutOrNull false
                    delay(POLL_MS)
                }
                true
            } ?: false
            var gone = false // a stream that didn't give one frame in time won't give the next
            positionsMs.mapIndexed { index, positionMs ->
                if (gone) return@mapIndexed null
                if (index > 0) NativePlayerBridge.swTrailerSetProperty(player, "time-pos", seconds(positionMs))
                gone = !newer(if (index == 0) FIRST_FRAME_TIMEOUT_MS else NEXT_FRAME_TIMEOUT_MS)
                if (gone) return@mapIndexed null
                newer(SETTLE_MS)
                if (abs(NativePlayerBridge.swTrailerPositionMs(player) - positionMs) > MAX_OFF_MS) return@mapIndexed null
                bitmap.notifyPixelsChanged()
                val rgba = ImageInfo(info.width, info.height, ColorType.RGBA_8888, ColorAlphaType.OPAQUE)
                bitmap.readPixels(rgba, info.width * 4)?.let { CapturedVideoFrame(info.width, info.height, it) }
            }
        } finally {
            NativePlayerBridge.swTrailerDestroy(player)
            bitmap.close()
        }
    }

    internal fun options(headerLines: List<String>, firstPositionMs: Long): List<String> = buildList {
        add("start=${seconds(firstPositionMs)}")
        add("pause=yes")
        add("hr-seek=yes")
        add("aid=no")
        // The whole picture; the trailers fill their card instead.
        add("panscan=0")
        // These frames and nothing past them.
        add("cache=no")
        add("demuxer-readahead-secs=1")
        add("demuxer-max-bytes=32MiB")
        if (headerLines.isNotEmpty()) {
            // mpv's list syntax: entries split on commas, except after a backslash.
            add("http-header-fields=" + headerLines.joinToString(",") { it.replace(",", "\\,") })
        }
    }

    private fun seconds(positionMs: Long): String = (positionMs.coerceAtLeast(0L) / 1000.0).toString()
}
