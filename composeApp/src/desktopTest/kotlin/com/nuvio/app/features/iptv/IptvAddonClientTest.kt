package com.nuvio.app.features.iptv

import com.nuvio.app.features.addons.AddonCatalog
import com.nuvio.app.features.addons.AddonExtraProperty
import com.nuvio.app.features.addons.AddonManifest
import com.nuvio.app.features.addons.ManagedAddon
import java.time.Instant
import kotlin.test.AfterTest
import kotlin.test.BeforeTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertNotNull
import kotlin.test.assertTrue
import kotlinx.coroutines.runBlocking
import okhttp3.mockwebserver.Dispatcher
import okhttp3.mockwebserver.MockResponse
import okhttp3.mockwebserver.MockWebServer
import okhttp3.mockwebserver.RecordedRequest

class IptvAddonClientTest {

    private lateinit var server: MockWebServer

    @BeforeTest
    fun start() {
        IptvAddonClient.clearCache()
        server = MockWebServer()
        val now = System.currentTimeMillis()
        val startIso = Instant.ofEpochMilli(now - 600_000L).toString()
        val endIso = Instant.ofEpochMilli(now + 1_200_000L).toString()
        server.dispatcher = object : Dispatcher() {
            override fun dispatch(request: RecordedRequest): MockResponse {
                val path = request.requestUrl?.encodedPath.orEmpty()
                return when {
                    path == "/manifest.json" -> MockResponse().setBody(
                        """
                        {
                          "id": "org.test.tv",
                          "name": "Test TV Addon",
                          "behaviorHints": { "epgProvider": true },
                          "catalogs": [
                            {
                              "type": "tv",
                              "id": "live-channels",
                              "name": "⚡ Live Channels (tv)",
                              "extra": [
                                { "name": "genre", "options": ["News", "Sports"] },
                                { "name": "date" }
                              ]
                            }
                          ]
                        }
                        """.trimIndent(),
                    )
                    path.startsWith("/catalog/tv/live-channels/genre=News") -> MockResponse().setBody(
                        """
                        {
                          "metas": [
                            { "id": "ch.news1", "type": "tv", "name": "News One", "logo": "https://img.example/n1.png" }
                          ]
                        }
                        """.trimIndent(),
                    )
                    path.startsWith("/catalog/tv/live-channels/genre=Sports") -> MockResponse().setBody(
                        """
                        {
                          "metas": [
                            { "id": "ch.sport1", "type": "tv", "name": "Sport One", "poster": "https://img.example/s1.png" }
                          ]
                        }
                        """.trimIndent(),
                    )
                    path.startsWith("/catalog/tv/live-channels/date=") -> MockResponse().setBody(
                        """
                        {
                          "metasDetailed": [
                            {
                              "id": "ch.news1",
                              "name": "News One",
                              "videos": [
                                {
                                  "title": "Evening Bulletin",
                                  "overview": "Top stories",
                                  "startTime": "$startIso",
                                  "endTime": "$endIso"
                                }
                              ]
                            }
                          ]
                        }
                        """.trimIndent(),
                    )
                    path == "/stream/tv/ch.news1.json" -> MockResponse().setBody(
                        """
                        {
                          "streams": [
                            { "name": "Support us on Ko-fi", "url": "https://ko-fi.com/test" },
                            { "name": "HD", "url": "https://cdn.example/news1/index.m3u8" },
                            { "name": "Backup", "url": "https://cdn.example/news1/stream.ts" }
                          ]
                        }
                        """.trimIndent(),
                    )
                    else -> MockResponse().setResponseCode(404)
                }
            }
        }
        server.start()
    }

    @AfterTest
    fun stop() {
        IptvAddonClient.clearCache()
        server.shutdown()
    }

    @Test
    fun channelListsFiltersNonLiveAndRequiredSearchCatalogs() {
        val manifest = AddonManifest(
            id = "test",
            name = "My Addon",
            description = "",
            version = "1.0.0",
            resources = emptyList(),
            types = listOf("tv", "movie"),
            catalogs = listOf(
                AddonCatalog(type = "tv", id = "live", name = "⚡ Live TV (tv)"),
                AddonCatalog(type = "tv", id = "replays", name = "Sports Replays"),
                AddonCatalog(type = "movie", id = "movies", name = "Movies"),
                AddonCatalog(
                    type = "tv",
                    id = "search-only",
                    name = "Search TV",
                    extra = listOf(AddonExtraProperty(name = "search", isRequired = true)),
                ),
            ),
            transportUrl = "https://example.com/manifest.json",
        )
        val choices = IptvAddonClient.channelLists(
            listOf(ManagedAddon(manifestUrl = manifest.transportUrl, manifest = manifest, enabled = true)),
        )
        assertEquals(1, choices.size)
        assertEquals("live", choices.single().catalog.id)
        assertEquals("Live TV", choices.single().listName)
    }

    @Test
    fun loadsAddonChannelsStreamsAndNativeEpg() = runBlocking {
        val playlist = IptvPlaylist(
            id = "addon-1",
            type = IptvPlaylistType.Addon,
            name = "Test TV",
            url = server.url("/manifest.json").toString(),
            addonType = "tv",
            addonCatalog = "live-channels",
        )

        val content = IptvSources.loadPlaylist(playlist)
        assertEquals(2, content.channels.size)
        assertEquals(listOf("News", "Sports"), content.categories.map { it.name })
        assertNotNull(content.guideUrl)
        assertTrue(IptvAddonUrls.isEpgUrl(content.guideUrl))

        val news = content.channels.first { it.key == "ch.news1" }
        assertTrue(IptvPlaybackSession.needsLink(playlist, news))
        assertFalse(IptvAddonUrls.decodeRef(news.url) == null)

        val candidates = IptvAddonClient.streamCandidates(playlist, news)
        assertEquals(2, candidates.size)
        assertEquals("https://cdn.example/news1/index.m3u8", candidates[0].url)
        assertEquals(IptvStreamFormat.HLS, candidates[0].format)
        assertEquals("https://cdn.example/news1/stream.ts", candidates[1].url)
        assertEquals(IptvStreamFormat.TS, candidates[1].format)

        val guide = IptvSources.loadGuide(content.guideUrl!!, content.channels)
        val entries = guide.entriesFor(news)
        assertEquals(1, entries.size)
        assertEquals("Evening Bulletin", entries.single().title)
    }
}
