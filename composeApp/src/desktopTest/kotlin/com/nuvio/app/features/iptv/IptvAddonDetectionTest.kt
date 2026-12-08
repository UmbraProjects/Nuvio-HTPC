package com.nuvio.app.features.iptv

import com.nuvio.app.features.addons.AddonCatalog
import java.time.Instant
import java.time.ZoneOffset
import java.time.format.DateTimeFormatter
import java.util.Locale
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

/** Generic add-on channel detection: inline description EPG, multilingual schedule catalogs, and On Now classification. */
class IptvAddonDetectionTest {

    private lateinit var server: MockWebServer

    @BeforeTest
    fun start() {
        IptvAddonClient.clearCache()
        val now = System.currentTimeMillis()
        val clock = DateTimeFormatter.ofPattern("HH:mm", Locale.ROOT).withZone(ZoneOffset.UTC)
        val startStr = clock.format(Instant.ofEpochMilli(now - 20 * 60_000L))
        val endStr = clock.format(Instant.ofEpochMilli(now + 100 * 60_000L))
        val liveClock = DateTimeFormatter.ofPattern("HH:mm", Locale.ROOT).withZone(java.time.ZoneId.systemDefault())
            .format(Instant.ofEpochMilli(now - 10 * 60_000L))

        server = MockWebServer()
        server.dispatcher = object : Dispatcher() {
            override fun dispatch(request: RecordedRequest): MockResponse = when (request.requestUrl?.encodedPath.orEmpty()) {
                "/manifest.json" -> MockResponse().setBody(
                    """
                    {
                      "id": "community.generic.livetv",
                      "name": "Generic Live TV",
                      "types": ["tv", "channel"],
                      "resources": ["catalog", "meta", "stream"],
                      "catalogs": [
                        { "type": "tv", "id": "support_project", "name": "Apoie o Projeto" },
                        { "type": "tv", "id": "movies_live", "name": "Filmes e Séries 🎬" },
                        { "type": "channel", "id": "match_agenda", "name": "Agenda Esportiva" }
                      ]
                    }
                    """.trimIndent(),
                )
                "/catalog/tv/movies_live.json" -> MockResponse().setBody(
                    """
                    { "metas": [
                      {
                        "id": "ch:cinema1",
                        "type": "tv",
                        "name": "Cinema One",
                        "genres": ["🎬 Filmes e Séries 🎬"],
                        "description": "🔴 Agora: Sample Feature Film ($startStr–$endStr)\n⏭ A seguir: Late Night Movie ($endStr)"
                      }
                    ] }
                    """.trimIndent(),
                )
                "/catalog/channel/match_agenda.json" -> MockResponse().setBody(
                    """
                    { "metas": [
                      {
                        "id": "ev:team-a-x-team-b",
                        "type": "channel",
                        "name": "[AO VIVO - $liveClock] Alpha FC x Beta United (Cup)",
                        "genres": ["Esportes", "AO VIVO"],
                        "description": "Cup match live now."
                      }
                    ] }
                    """.trimIndent(),
                )
                else -> MockResponse().setResponseCode(404)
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
    fun inlineDescriptionGuideAndScheduleEventsPopulateGuideAndFilterSupportCatalogs() = runBlocking {
        assertFalse(IptvAddonClient.isChannelList(AddonCatalog(type = "tv", id = "support_project", name = "Apoie o Projeto")))
        assertEquals("Filmes e Séries", IptvAddonClient.cleanName("🎬 Filmes e Séries 🎬"))

        val playlist = IptvPlaylist(
            id = "generic-addon",
            type = IptvPlaylistType.Addon,
            name = "Generic Live TV",
            url = server.url("/manifest.json").toString(),
            addonType = IptvAddonUrls.ALL_LISTS,
            addonCatalog = IptvAddonUrls.ALL_LISTS,
        )
        val content = IptvSources.loadPlaylist(playlist)
        assertEquals(2, content.channels.size)
        assertTrue(IptvAddonEvents.hasEvents(content))

        val guideUrl = assertNotNull(content.guideUrl)
        assertTrue(IptvAddonUrls.isInlineEpgUrl(guideUrl))

        val guide = IptvSources.loadGuide(guideUrl, content.channels)
        val movieEntries = guide.programmes["ch:cinema1"].orEmpty()
        assertEquals(2, movieEntries.size)
        assertEquals("Sample Feature Film", movieEntries[0].title)
        assertEquals(IptvProgrammeKind.FILM, movieEntries[0].kind)
        assertEquals("Late Night Movie", movieEntries[1].title)

        val matchEntries = guide.programmes["ev:team-a-x-team-b"].orEmpty()
        assertEquals(1, matchEntries.size)
        assertEquals("Alpha FC x Beta United (Cup)", matchEntries[0].title)
        assertEquals(IptvProgrammeKind.SPORT, matchEntries[0].kind)
    }

    @Test
    fun inlineGuideParsesEnglishPortugueseSpanishAndMidnightWrap() {
        val now = Instant.parse("2026-12-08T23:30:00Z").toEpochMilli()
        val entries = IptvAddonInlineGuide.parseDescription(
            "Now: Midnight Express (23:10-01:20)\nNext: Early Show (01:20)",
            kind = IptvProgrammeKind.FILM,
            now = now,
            zone = ZoneOffset.UTC,
        )
        assertEquals(2, entries.size)
        assertEquals("Midnight Express", entries[0].title)
        assertEquals(Instant.parse("2026-12-08T23:10:00Z").toEpochMilli(), entries[0].startMs)
        assertEquals(Instant.parse("2026-12-09T01:20:00Z").toEpochMilli(), entries[0].endMs)
        assertEquals("Early Show", entries[1].title)
        assertEquals(Instant.parse("2026-12-09T01:20:00Z").toEpochMilli(), entries[1].startMs)
    }

    @Test
    fun multilingualProgrammeKindAndOnNowClassification() {
        assertEquals(IptvProgrammeKind.FILM, IptvProgrammeKind.of("Filmes e Séries"))
        assertEquals(IptvProgrammeKind.SPORT, IptvProgrammeKind.of("Esportes"))
        assertEquals(IptvProgrammeKind.NEWS, IptvProgrammeKind.of("Notícias"))
        assertEquals(IptvProgrammeKind.KIDS, IptvProgrammeKind.of("Infantil & Desenhos"))

        val now = 1_700_000_000_000L
        val filmCh = IptvMergedChannel(listOf(IptvChannel(1, "k1", 1, "Telecine Action", null, "c1", "http://x/1")))
        val filmEntry = IptvEpgEntry("Heat", now - 600_000L, now + 6_000_000L)
        assertTrue(IptvOnNow.isFilm(filmEntry, IptvChannelNow(filmCh, listOf(filmEntry), categoryName = "Filmes e Séries")))

        val sportCh = IptvMergedChannel(listOf(IptvChannel(2, "k2", 2, "SporTV 2", null, "c2", "http://x/2")))
        val sportEntry = IptvEpgEntry("Alpha x Beta", now - 600_000L, now + 3_600_000L)
        assertTrue(IptvOnNow.isSport(sportEntry, IptvChannelNow(sportCh, listOf(sportEntry), categoryName = "Esportes")))
        assertTrue(IptvOnNow.looksLikeEvent("Alpha x Beta"))
        assertTrue(IptvOnNow.looksLikeEvent("Ao Vivo: Final"))
    }
}
