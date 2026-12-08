package com.nuvio.app.features.iptv

import kotlinx.coroutines.runBlocking
import kotlin.test.AfterTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue

class IptvCrossPlaylistFailoverTest {

    private val addonA = IptvPlaylist(id = "addon-a", type = IptvPlaylistType.Addon, name = "Addon A", url = "http://a.test/manifest.json")
    private val addonB = IptvPlaylist(id = "addon-b", type = IptvPlaylistType.Addon, name = "Addon B", url = "http://b.test/manifest.json")
    private val addonC = IptvPlaylist(id = "addon-c", type = IptvPlaylistType.Addon, name = "Addon C", url = "http://c.test/manifest.json")

    private val chA = IptvChannel(uid = 1, key = "ch-a", num = 1, name = "Sports One FHD", categoryId = "sports")
    private val chB = IptvChannel(uid = 2, key = "ch-b", num = 2, name = "Sports One HD", categoryId = "sports")
    private val chC = IptvChannel(uid = 3, key = "ch-c", num = 3, name = "Sports One [2]", categoryId = "sports")

    @AfterTest
    fun tearDown() {
        IptvPlaybackSession.clear()
        IptvSourceCooldown.clear()
    }

    @Test
    fun `cooldown deprioritizes failed sources and expires after window`() {
        val srcA = IptvChannelSource(addonA, chA)
        val srcB = IptvChannelSource(addonB, chB)
        val srcC = IptvChannelSource(addonC, chC)
        val t0 = 1_000_000L

        IptvSourceCooldown.markFailed(srcA, nowMs = t0)
        assertTrue(IptvSourceCooldown.isCoolingDown(srcA, nowMs = t0 + 60_000L))
        assertEquals(
            listOf(srcB, srcC, srcA),
            IptvSourceCooldown.order(listOf(srcA, srcB, srcC), nowMs = t0 + 60_000L),
        )

        // After cooldown expires, original order is restored.
        val afterExpiry = t0 + IptvSourceCooldown.DEFAULT_COOLDOWN_MS + 1L
        assertFalse(IptvSourceCooldown.isCoolingDown(srcA, nowMs = afterExpiry))
        assertEquals(
            listOf(srcA, srcB, srcC),
            IptvSourceCooldown.order(listOf(srcA, srcB, srcC), nowMs = afterExpiry),
        )

        // markHealthy clears cooldown immediately.
        IptvSourceCooldown.markFailed(srcB, nowMs = afterExpiry)
        IptvSourceCooldown.markHealthy(srcB)
        assertFalse(IptvSourceCooldown.isCoolingDown(srcB, nowMs = afterExpiry))
    }

    @Test
    fun `resolveFirstPlayableSource skips empty add-on sources lazily and cools them down`() = runBlocking {
        val srcA = IptvChannelSource(addonA, chA)
        val srcB = IptvChannelSource(addonB, chB)
        val srcC = IptvChannelSource(addonC, chC)
        val calls = mutableListOf<String>()
        val t0 = 2_000_000L

        val resolved = IptvPlaybackSession.resolveFirstPlayableSource(
            sources = listOf(srcA, srcB, srcC),
            nowMs = t0,
        ) { playlist, _, _ ->
            calls += playlist.id
            when (playlist.id) {
                "addon-a" -> emptyList()
                "addon-b" -> listOf(IptvStreamCandidate("http://b.test/live.m3u8", IptvStreamFormat.HLS))
                else -> listOf(IptvStreamCandidate("http://c.test/live.m3u8", IptvStreamFormat.HLS))
            }
        }

        assertNotNull(resolved)
        assertEquals(srcB, resolved.source)
        // Lazy resolution: Addon C was never queried because Addon B succeeded.
        assertEquals(listOf("addon-a", "addon-b"), calls)
        assertTrue(IptvSourceCooldown.isCoolingDown(srcA, nowMs = t0 + 1_000L))
        assertFalse(IptvSourceCooldown.isCoolingDown(srcB, nowMs = t0 + 1_000L))
    }

    @Test
    fun `nextAlternateSource fails over across add-on playlists on demand and remembers failures`() = runBlocking {
        val contentB = IptvPlaylistContent.build(addonB, listOf(IptvCategory("sports", "Sports")), listOf(chB))
        val contentC = IptvPlaylistContent.build(addonC, listOf(IptvCategory("sports", "Sports")), listOf(chC))
        val t0 = 3_000_000L

        val queue = IptvPlaybackSession.buildSourceQueue(
            playlist = addonA,
            channel = chA,
            otherContents = listOf(contentB, contentC),
            nowMs = t0,
        )
        assertEquals(listOf("addon-a", "addon-b", "addon-c"), queue.map { it.playlist.id })

        val launch = assertNotNull(
            IptvPlaybackSession.launchFor(
                playlist = addonA,
                channel = chA,
                candidates = listOf(
                    IptvStreamCandidate("http://a.test/403.m3u8", IptvStreamFormat.HLS, headers = mapOf("Referer" to "http://a.test")),
                ),
                activeSource = queue.first(),
                alternateSources = queue,
            ),
        )
        assertTrue(IptvPlaybackSession.hasPendingAlternateSources())
        assertTrue(IptvPlaybackSession.hasAlternates())

        val resolvedPlaylists = mutableListOf<String>()
        val next = IptvPlaybackSession.nextAlternateSource(
            failedUrl = launch.sourceUrl,
            nowMs = t0 + 5_000L,
        ) { playlist, _, _ ->
            resolvedPlaylists += playlist.id
            when (playlist.id) {
                // Addon B returns no streams -> skipped automatically to Addon C
                "addon-b" -> emptyList()
                "addon-c" -> listOf(
                    IptvStreamCandidate("http://c.test/ok.m3u8", IptvStreamFormat.HLS, headers = mapOf("Referer" to "http://c.test")),
                )
                else -> emptyList()
            }
        }

        assertNotNull(next)
        assertEquals("http://c.test/ok.m3u8", next.url)
        assertEquals(listOf("addon-b", "addon-c"), resolvedPlaylists)
        assertEquals("addon-c", IptvPlaybackSession.active.value?.activeSource?.playlist?.id)
        assertEquals("http://c.test", IptvPlaybackSession.headersFor(next.url)?.get("Referer"))
        assertFalse(IptvPlaybackSession.hasPendingAlternateSources())

        // Both Addon A (playback failure) and Addon B (no links) are now in cooldown; next open starts on Addon C.
        val nextQueue = IptvPlaybackSession.buildSourceQueue(
            playlist = addonA,
            channel = chA,
            otherContents = listOf(contentB, contentC),
            nowMs = t0 + 10_000L,
        )
        assertEquals(listOf("addon-c", "addon-a", "addon-b"), nextQueue.map { it.playlist.id })

        // No more untried copies left.
        assertNull(IptvPlaybackSession.nextAlternateSource(failedUrl = next.url, nowMs = t0 + 15_000L) { _, _, _ -> emptyList() })
    }

    @Test
    fun `sources picker exposes alternate copies and switches on demand`() = runBlocking {
        val srcA = IptvChannelSource(addonA, chA)
        val srcB = IptvChannelSource(addonB, chB)
        assertNotNull(
            IptvPlaybackSession.launchFor(
                playlist = addonA,
                channel = chA,
                candidates = listOf(IptvStreamCandidate("http://a.test/live.m3u8", IptvStreamFormat.HLS)),
                activeSource = srcA,
                alternateSources = listOf(srcA, srcB),
            ),
        )

        assertTrue(IptvPlaybackSession.hasSourceChoices())
        assertEquals(listOf(srcB), IptvPlaybackSession.otherAlternateSources())

        val picked = IptvPlaybackSession.selectAlternateSource(srcB) { _, _, _ ->
            listOf(IptvStreamCandidate("http://b.test/manual.m3u8", IptvStreamFormat.HLS))
        }
        assertNotNull(picked)
        assertEquals("http://b.test/manual.m3u8", picked.url)
        assertEquals(srcB, IptvPlaybackSession.active.value?.activeSource)
        assertEquals(listOf(srcA), IptvPlaybackSession.otherAlternateSources())
    }
}
