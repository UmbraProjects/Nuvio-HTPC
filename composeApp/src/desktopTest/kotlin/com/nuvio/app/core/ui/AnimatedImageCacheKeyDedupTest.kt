package com.nuvio.app.core.ui

import androidx.compose.ui.graphics.ImageBitmap
import coil3.ImageLoader
import coil3.PlatformContext
import coil3.decode.DataSource
import coil3.decode.ImageSource
import coil3.fetch.SourceFetchResult
import coil3.request.Options
import java.nio.file.Files
import kotlinx.coroutines.runBlocking
import okio.Buffer
import okio.FileSystem
import okio.Path.Companion.toOkioPath
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertSame

/**
 * Animated artwork used to be decoded twice and held twice in [DecodedAnimationCache] whenever a
 * first load arrived without a backing file (for example a fresh network fetch, keyed by its
 * content hash) and the next scroll served the same bytes from the disk cache (keyed by
 * `diskCacheKey|size` or `path|size`).
 *
 * These tests pin both halves of the fix:
 *  - requests with an explicit `diskCacheKey` already compute `diskCacheKey|size` after reading
 *    the body, so the subsequent disk-cache read hits the zero-read fast path immediately;
 *  - requests without an explicit `diskCacheKey` promote their content-hash entry to `path|size`
 *    on the first disk-cache read instead of re-decoding and doubling memory usage.
 */
class AnimatedImageCacheKeyDedupTest {

    private fun fakeAnimation(sizePx: Int = 4, frames: Int = 2): SkiaAnimatedImage =
        SkiaAnimatedImage(
            width = sizePx,
            height = sizePx,
            frames = List(frames) { ImageBitmap(sizePx, sizePx) },
            frameDurationsMs = IntArray(frames) { 100 },
        )

    private fun syntheticTwoFrameGif(): ByteArray = byteArrayOf(
        // GIF89a header
        0x47, 0x49, 0x46, 0x38, 0x39, 0x61,
        // Logical screen descriptor: 2x2, 2-color GCT
        0x02, 0x00, 0x02, 0x00, 0x80.toByte(), 0x00, 0x00,
        // Global color table: red, blue
        0xFF.toByte(), 0x00, 0x00, 0x00, 0x00, 0xFF.toByte(),
        // Frame 1: Graphic Control Extension (100 ms) + Image Descriptor + LZW data (4x color 0)
        0x21, 0xF9.toByte(), 0x04, 0x00, 0x0A, 0x00, 0x00, 0x00,
        0x2C, 0x00, 0x00, 0x00, 0x00, 0x02, 0x00, 0x02, 0x00, 0x00,
        0x02, 0x03, 0x04, 0x80.toByte(), 0x02, 0x00,
        // Frame 2: Graphic Control Extension (100 ms) + Image Descriptor + LZW data (4x color 1)
        0x21, 0xF9.toByte(), 0x04, 0x00, 0x0A, 0x00, 0x00, 0x00,
        0x2C, 0x00, 0x00, 0x00, 0x00, 0x02, 0x00, 0x02, 0x00, 0x00,
        0x02, 0x03, 0x4C, 0x92.toByte(), 0x02, 0x00,
        // Trailer
        0x3B,
    )

    @Test
    fun `promote moves an entry without duplicating count or bytes`() {
        val cache = DecodedAnimationCache(ceilingBytes = 128L * 1024 * 1024, availableMemory = { null })
        val image = fakeAnimation(sizePx = 8, frames = 3)
        cache.put("1024:deadbeef", image)

        val promoted = cache.promote(fromKey = "1024:deadbeef", toKey = "/cache/item.1|1024")

        assertSame(image, promoted)
        assertNull(cache.get("1024:deadbeef"))
        assertSame(image, cache.get("/cache/item.1|1024"))
        assertEquals(1, cache.entryCount())
        assertEquals(image.size, cache.sizeBytes())
    }

    @Test
    fun `promote returns null when source key is missing`() {
        val cache = DecodedAnimationCache(ceilingBytes = 128L * 1024 * 1024, availableMemory = { null })
        assertNull(cache.promote(fromKey = "missing", toKey = "target"))
        assertEquals(0, cache.entryCount())
        assertEquals(0L, cache.sizeBytes())
    }

    @Test
    fun `promote replacing an existing target key keeps byte accounting exact`() {
        val cache = DecodedAnimationCache(ceilingBytes = 128L * 1024 * 1024, availableMemory = { null })
        val fromImage = fakeAnimation(sizePx = 8, frames = 2)
        val oldTarget = fakeAnimation(sizePx = 16, frames = 2)
        cache.put("content-key", fromImage)
        cache.put("stable-key", oldTarget)

        val promoted = cache.promote(fromKey = "content-key", toKey = "stable-key")

        assertSame(fromImage, promoted)
        assertEquals(1, cache.entryCount())
        assertEquals(fromImage.size, cache.sizeBytes())
    }

    @Test
    fun `network load followed by disk load with diskCacheKey reuses the single cached animation`() =
        runBlocking {
            val gif = syntheticTwoFrameGif()
            val cache = DecodedAnimationCache(ceilingBytes = 128L * 1024 * 1024, availableMemory = { null })
            val factory = AnimatedSkiaImageDecoder.Factory(cache)
            val loader = ImageLoader.Builder(PlatformContext.INSTANCE).build()
            val options = Options(
                context = PlatformContext.INSTANCE,
                diskCacheKey = "https://example.invalid/collection.gif",
            )

            val tempFile = Files.createTempFile("nuvio-anim-dedup-", ".gif")
            try {
                Files.write(tempFile, gif)

                // 1. First load: in-memory source (no backing file, like a fresh network fetch).
                val firstImage = ImageSource(
                    source = Buffer().write(gif),
                    fileSystem = FileSystem.SYSTEM,
                ).use { memorySource ->
                    val firstDecoder = factory.create(
                        result = SourceFetchResult(memorySource, "image/gif", DataSource.NETWORK),
                        options = options,
                        imageLoader = loader,
                    )
                    assertNotNull(firstDecoder, "expected animated decoder for 2-frame GIF")
                    firstDecoder.decode()!!.image as SkiaAnimatedImage
                }

                assertEquals(1, cache.entryCount())
                assertSame(
                    firstImage,
                    cache.get(stableIdentityForBytes(options.diskCacheKey, gif.size.toLong())!!),
                )

                // 2. Second load: same bytes from disk cache.
                val secondImage = ImageSource(
                    file = tempFile.toOkioPath(),
                    fileSystem = FileSystem.SYSTEM,
                ).use { fileSource ->
                    val secondDecoder = factory.create(
                        result = SourceFetchResult(fileSource, "image/gif", DataSource.DISK),
                        options = options,
                        imageLoader = loader,
                    )
                    assertNotNull(secondDecoder)
                    secondDecoder.decode()!!.image as SkiaAnimatedImage
                }

                assertSame(firstImage, secondImage, "disk load must reuse the already-decoded animation")
                assertEquals(1, cache.entryCount(), "must not store a duplicate cache entry")
                assertEquals(firstImage.size, cache.sizeBytes())
            } finally {
                Files.deleteIfExists(tempFile)
            }
        }

    @Test
    fun `network load followed by disk load without diskCacheKey promotes instead of duplicating`() =
        runBlocking {
            val gif = syntheticTwoFrameGif()
            val cache = DecodedAnimationCache(ceilingBytes = 128L * 1024 * 1024, availableMemory = { null })
            val factory = AnimatedSkiaImageDecoder.Factory(cache)
            val loader = ImageLoader.Builder(PlatformContext.INSTANCE).build()
            val options = Options(context = PlatformContext.INSTANCE, diskCacheKey = null)

            val tempFile = Files.createTempFile("nuvio-anim-promote-", ".gif")
            try {
                Files.write(tempFile, gif)

                // 1. First load: in-memory source with no diskCacheKey -> cached under content hash.
                val firstImage = ImageSource(
                    source = Buffer().write(gif),
                    fileSystem = FileSystem.SYSTEM,
                ).use { memorySource ->
                    val firstDecoder = factory.create(
                        result = SourceFetchResult(memorySource, "image/gif", DataSource.NETWORK),
                        options = options,
                        imageLoader = loader,
                    )
                    assertNotNull(firstDecoder)
                    firstDecoder.decode()!!.image as SkiaAnimatedImage
                }
                assertEquals(1, cache.entryCount())

                // 2. Second load: disk-backed source -> promotes content-hash entry to path|size.
                val filePath = tempFile.toOkioPath()
                val secondImage = ImageSource(
                    file = filePath,
                    fileSystem = FileSystem.SYSTEM,
                ).use { fileSource ->
                    val secondDecoder = factory.create(
                        result = SourceFetchResult(fileSource, "image/gif", DataSource.DISK),
                        options = options,
                        imageLoader = loader,
                    )
                    assertNotNull(secondDecoder)
                    secondDecoder.decode()!!.image as SkiaAnimatedImage
                }

                assertSame(firstImage, secondImage, "disk load must promote and reuse the existing animation")
                assertEquals(1, cache.entryCount(), "promotion must not leave a duplicate entry behind")
                assertEquals(firstImage.size, cache.sizeBytes())
                assertSame(firstImage, cache.get("$filePath|${gif.size}"))
            } finally {
                Files.deleteIfExists(tempFile)
            }
        }
}
