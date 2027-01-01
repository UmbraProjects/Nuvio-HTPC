package com.nuvio.app.features.player

import com.nuvio.app.features.details.MetaPerson
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue
import kotlinx.coroutines.runBlocking
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.boolean
import kotlinx.serialization.json.double
import kotlinx.serialization.json.int
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive

class PlayerXRayApiClientTest {

    private val sampleTitle = XRayApiTitle(
        imdb = "tt0460649",
        tmdb = 1100,
        season = 1,
        episode = 2,
        lengthSeconds = 1320.0,
    )

    private val primary = "https://primary.test/api/k"
    private val backup = "https://backup.test/api/k"

    private fun String.asBody(): JsonObject = Json.parseToJsonElement(this).jsonObject

    @Test
    fun parseServerUrlsNormalizesAndDeduplicates() {
        val parsed = parseXRayServerUrls(
            " https://primary.test/api/k/ , , https://backup.test/api/k , https://primary.test/api/k , ftp://ignored ",
        )
        assertEquals(listOf(primary, backup), parsed)
        assertTrue(parseXRayServerUrls("").isEmpty())
    }

    @Test
    fun resolveEffectiveXRayModeFallsBackToLocalWhenUnconfigured() {
        assertEquals(
            DesktopPauseOverlayXRayMode.Local,
            resolveEffectiveXRayMode(DesktopPauseOverlayXRayMode.Online, onlineConfigured = false),
        )
        assertEquals(
            DesktopPauseOverlayXRayMode.Online,
            resolveEffectiveXRayMode(DesktopPauseOverlayXRayMode.Online, onlineConfigured = true),
        )
        assertEquals(
            DesktopPauseOverlayXRayMode.Off,
            resolveEffectiveXRayMode(DesktopPauseOverlayXRayMode.Off, onlineConfigured = true),
        )
    }

    @Test
    fun castSendsTheTitleAndReadsWhoPlaysInIt() = runBlocking {
        val requests = mutableListOf<Pair<String, String>>()
        val client = XRayApiClient(
            servers = listOf(primary),
            postRaw = { url, body ->
                requests += url to body
                200 to """{"title": "t", "people": [{"name": "Josh Radnor", "role": "Ted Mosby", "photo": "https://img/ted.jpg", "ids": {}}], "spots": [], "voices": false}"""
            },
        )
        val cast = assertNotNull(client.cast(sampleTitle))
        assertEquals(listOf("Josh Radnor"), cast.people.map { it.name })
        assertFalse(cast.voices)
        val body = requests.single().also { assertEquals("$primary/cast", it.first) }.second.asBody()
        assertEquals("tt0460649", body["ids"]!!.jsonObject["Imdb"]!!.jsonPrimitive.content)
        assertEquals("1100", body["ids"]!!.jsonObject["Tmdb"]!!.jsonPrimitive.content)
        assertEquals(1, body["season"]!!.jsonPrimitive.int)
        assertEquals(2, body["episode"]!!.jsonPrimitive.int)
        assertEquals(1320.0, body["length"]!!.jsonPrimitive.double)
    }

    /** What happens on every pause in Online mode: no frame goes out, even if the server would like one. */
    @Test
    fun askingWithoutAPressSendsNothingOfTheVideo() = runBlocking {
        val requests = mutableListOf<String>()
        val client = XRayApiClient(
            servers = listOf(primary),
            postRaw = { _, body ->
                requests += body
                200 to """{"heading": "In this scene", "cards": [{"name": "Josh Radnor", "picture": "https://img/ted.jpg"}], "next": {"pictures": [300.0], "width": 1600}}"""
            },
        )
        val answer = assertNotNull(client.ask(sampleTitle, 300.0, "pt-BR"))
        assertEquals(listOf("Josh Radnor"), answer.cards.map { it.name })
        assertEquals(listOf(300.0), answer.next?.pictures)
        val body = requests.single().asBody()
        assertEquals(setOf("ids", "season", "episode", "length", "at", "language", "real"), body.keys)
        assertEquals(300.0, body["at"]!!.jsonPrimitive.double)
        assertEquals("pt-BR", body["language"]!!.jsonPrimitive.content)
        assertTrue(body["real"]!!.jsonPrimitive.boolean)
    }

    @Test
    fun followDoesWhatTheServerSaysNext() = runBlocking {
        val next = listOf(
            """, "next": {"pictures": [300.0], "width": 1600}""",
            """, "next": {"pictures": [296.0, 304.0], "width": 1280, "wait": 0.05}""",
            """, "next": {"wait": 0.05}""",
            "",
        )
        val requests = mutableListOf<JsonObject>()
        val client = XRayApiClient(
            servers = listOf(primary),
            postRaw = { _, body ->
                requests += body.asBody()
                200 to """{"heading": "answer ${requests.size}", "cards": []${next[requests.size - 1]}}"""
            },
        )
        val asked = mutableListOf<Pair<List<Double>, Int>>()
        val shown = mutableListOf<String>()
        val pictures = mutableListOf<XRayApiPicture>()
        val startedAt = System.nanoTime()
        val answered = client.follow(
            title = sampleTitle,
            second = 300.0,
            language = "en",
            pictures = pictures,
            takePictures = { seconds, width ->
                asked += seconds to width
                // The player can't take the one from 304 s.
                seconds.map { XRayApiPicture(it, if (it == 304.0) null else byteArrayOf(1, 2, 3, 4)) }
            },
            show = { shown += it.heading },
        )
        assertTrue(answered)
        assertTrue(System.nanoTime() - startedAt >= 100_000_000L, "it waits as long as the server says")
        assertEquals(listOf(listOf(300.0) to 1600, listOf(296.0, 304.0) to 1280), asked)
        assertEquals(listOf("answer 1", "answer 2", "answer 3", "answer 4"), shown)
        assertFalse("pictures" in requests[0])
        assertEquals(1, requests[1]["pictures"]!!.jsonArray.size)
        val sent = requests[3]["pictures"]!!.jsonArray.map { it.jsonObject }
        assertEquals(listOf(300.0, 296.0, 304.0), sent.map { it["at"]!!.jsonPrimitive.double })
        assertEquals("AQIDBA==", sent[0]["image"]!!.jsonPrimitive.content)
        assertFalse("image" in sent[2], "the server hears that there is no frame from 304 s")
        assertEquals(3, pictures.size)
    }

    @Test
    fun followTakesNoFrameWhenTheServerNeedsNone() = runBlocking {
        var questions = 0
        val client = XRayApiClient(
            servers = listOf(primary),
            postRaw = { _, _ ->
                questions++
                200 to """{"heading": "In this scene", "cards": [{"name": "Josh Radnor", "picture": ""}]}"""
            },
        )
        val answered = client.follow(
            title = sampleTitle,
            second = 300.0,
            language = "en",
            takePictures = { _, _ -> error("nobody asked for a frame") },
            show = {},
        )
        assertTrue(answered)
        assertEquals(1, questions)
    }

    @Test
    fun followEndsWhateverTheServerSays() = runBlocking {
        var questions = 0
        var says = """{"pictures": [1.0, 2.0]}"""
        val client = XRayApiClient(
            servers = listOf(primary),
            postRaw = { _, _ ->
                questions++
                200 to """{"cards": [], "next": $says}"""
            },
        )
        val pictures = mutableListOf<XRayApiPicture>()
        suspend fun follow() = client.follow(
            title = sampleTitle,
            second = 1.0,
            language = "en",
            pictures = pictures,
            takePictures = { seconds, _ -> seconds.map { XRayApiPicture(it, byteArrayOf(1)) } },
            show = {},
        )
        assertTrue(follow())
        assertEquals(5, pictures.size)
        questions = 0
        says = """{"wait": 0.001}"""
        assertTrue(follow())
        assertEquals(20, questions)
    }

    @Test
    fun aServerFromBeforeVersion13IsSkippedButKept() = runBlocking {
        val calledUrls = mutableListOf<String>()
        val client = XRayApiClient(
            servers = listOf(primary, backup),
            postRaw = { url, _ ->
                calledUrls += url
                when (url) {
                    "$primary/look" -> 404 to """{"error": "unknown title"}"""
                    "$backup/look" -> 200 to """{"heading": "In this scene", "cards": []}"""
                    else -> 200 to """{"people": []}"""
                }
            },
        )
        assertEquals(backup, assertNotNull(client.ask(sampleTitle, 42.0, "en")).server)
        assertEquals(listOf("$primary/look", "$backup/look"), calledUrls)
        // It isn't down, so the cast still comes from it.
        calledUrls.clear()
        assertNotNull(client.cast(sampleTitle))
        assertEquals(listOf("$primary/cast"), calledUrls)
    }

    @Test
    fun aServerThatIsDownRestsForAMinute() = runBlocking {
        var clockMs = 10_000L
        var primaryHealthy = false
        val calledUrls = mutableListOf<String>()
        val client = XRayApiClient(
            servers = listOf(primary, backup),
            now = { clockMs },
            postRaw = { url, _ ->
                calledUrls += url
                if (url.startsWith(primary) && !primaryHealthy) 503 to "busy" else 200 to """{"cards": []}"""
            },
        )
        assertEquals(backup, client.ask(sampleTitle, 1.0, "en")?.server)
        calledUrls.clear()
        primaryHealthy = true
        clockMs += 30_000L
        assertEquals(backup, client.ask(sampleTitle, 1.0, "en")?.server)
        assertEquals(listOf("$backup/look"), calledUrls)
        calledUrls.clear()
        clockMs += 31_000L
        assertEquals(primary, client.ask(sampleTitle, 1.0, "en")?.server)
        assertEquals(listOf("$primary/look"), calledUrls)
    }

    @Test
    fun bothServersDownAsksNobodyForAMinute() = runBlocking {
        var clockMs = 1_000L
        val calledUrls = mutableListOf<String>()
        val client = XRayApiClient(
            servers = listOf(primary, backup),
            now = { clockMs },
            postRaw = { url, _ ->
                calledUrls += url
                503 to "down"
            },
        )
        assertNull(client.cast(sampleTitle))
        assertEquals(2, calledUrls.size)
        calledUrls.clear()
        clockMs += 5_000L
        assertNull(client.cast(sampleTitle))
        assertNull(client.ask(sampleTitle, 1.0, "en"))
        assertTrue(calledUrls.isEmpty())
    }

    @Test
    fun rateLimited429DoesNotHammerTheBackup() = runBlocking {
        val calledUrls = mutableListOf<String>()
        val client = XRayApiClient(
            servers = listOf(primary, backup),
            postRaw = { url, _ ->
                calledUrls += url
                429 to """{"error": "too often"}"""
            },
        )
        assertNull(client.cast(sampleTitle))
        assertNull(client.ask(sampleTitle, 10.0, "en"))
        assertEquals(listOf("$primary/cast", "$primary/look"), calledUrls)
    }

    @Test
    fun an200ThatIsNoAnswerFailsOver() = runBlocking {
        val client = XRayApiClient(
            servers = listOf(primary, backup),
            postRaw = { url, _ ->
                if (url.startsWith(primary)) 200 to "<html>proxy error</html>" else 200 to """{"cards": []}"""
            },
        )
        assertEquals(backup, client.ask(sampleTitle, 42.0, "en")?.server)
    }

    private val doubtful = """
        {
          "heading": "In this scene",
          "cards": [
            {"picture": "https://img/scott.jpg", "name": "Scott Wilson", "line": "Hershel Greene", "ids": {"Tmdb": "6914"},
             "box": [1, 2, 3, 4], "page": "", "something": {"new": true}, "note": null,
             "buttons": [{"name": "That's not them", "send": {"report": "aa"}}]},
            {"picture": "/look?face=01", "name": "Sarah Wayne Callies?", "line": "Lori Grimes",
             "open": {"heading": "Could be", "picture": "/look?face=02", "cards": [
               {"picture": "https://img/sarah.jpg", "name": "Sarah Wayne Callies", "line": "Lori Grimes", "ids": {"Tmdb": "30084"}},
               {"picture": "\\\\host\\share\\x.png", "name": "Lynn Collins", "line": ""}]},
             "buttons": [{"name": "None of them", "send": {"report": "bb"}}]},
            {"picture": "file://host/x.png", "name": "Chandler Riggs", "line": "Carl Grimes"},
            {"picture": "https://img/nobody.jpg", "name": " "}
          ],
          "credit": "Cast: TMDB, TVmaze",
          "people": [], "voices": false
        }
    """.trimIndent()

    @Test
    fun cardsKeepWhatTheAppKnowsAndDropWhatItDoesNot() = runBlocking {
        val client = XRayApiClient(servers = listOf(primary), postRaw = { _, _ -> 200 to doubtful })
        val answer = assertNotNull(client.ask(sampleTitle, 42.0, "en"))
        assertNull(answer.next)
        assertEquals(listOf("Scott Wilson", "Sarah Wayne Callies?", "Chandler Riggs"), answer.cards.map { it.name })
        assertEquals(listOf(true, true, false), answer.cards.map { it.opens })
        // Its own pictures are on the server that said it, and a share address never reaches the overlay.
        assertEquals("$primary/look?face=01", answer.cards[1].picture)
        assertEquals("$primary/look?face=02", answer.cards[1].open?.picture)
        assertEquals("", answer.cards[1].open?.cards?.get(1)?.picture)
        assertEquals("", answer.cards[2].picture)
        assertEquals("None of them", answer.button(1)?.name)
        assertNull(answer.button(7))
    }

    @Test
    fun aPressedButtonGoesBackToTheServerThatMadeIt() = runBlocking {
        val requests = mutableListOf<Pair<String, JsonObject>>()
        var primaryIsOld = true
        val client = XRayApiClient(
            servers = listOf(primary, backup),
            postRaw = { url, body ->
                requests += url to body.asBody()
                if (url.startsWith(primary) && primaryIsOld) 404 to "" else 200 to doubtful
            },
        )
        val answer = assertNotNull(client.ask(sampleTitle, 42.0, "en"))
        requests.clear()
        primaryIsOld = false
        client.follow(
            title = sampleTitle,
            second = 42.0,
            language = "en",
            pictures = mutableListOf(XRayApiPicture(42.0, byteArrayOf(1))),
            send = answer.button(0)?.send,
            first = answer.server,
            takePictures = { _, _ -> error("it has the frame already") },
            show = {},
        )
        val (url, body) = requests.single()
        assertEquals("$backup/look", url)
        assertEquals("aa", body["report"]!!.jsonPrimitive.content)
        assertEquals(1, body["pictures"]!!.jsonArray.size)
    }

    @Test
    fun thePanelGetsTheCardsAndNumbersForTheirButtons() = runBlocking {
        val client = XRayApiClient(servers = listOf(primary), postRaw = { _, _ -> 200 to doubtful })
        val answer = assertNotNull(client.ask(sampleTitle, 42.0, "en"))
        val panel = assertNotNull(answer.panelJson()).asBody()
        assertEquals("Cast: TMDB, TVmaze", panel["credit"]!!.jsonPrimitive.content)
        val cards = panel["cards"]!!.jsonArray.map { it.jsonObject }
        assertEquals(3, cards.size)
        val button = cards[1]["buttons"]!!.jsonArray.single().jsonObject
        assertEquals("None of them", button["name"]!!.jsonPrimitive.content)
        assertEquals("bb", answer.button(button["id"]!!.jsonPrimitive.int)?.send?.get("report")?.jsonPrimitive?.content)
        assertFalse("send" in button, "what goes back to the server stays out of the overlay")
        val open = cards[1]["open"]!!.jsonObject
        assertEquals("Could be", open["heading"]!!.jsonPrimitive.content)
        assertEquals(2, open["cards"]!!.jsonArray.size)
        // Names only: the cast row shows them, and there is no panel to open.
        assertNull(XRayApiAnswer(cards = listOf(XRayApiCard(name = "Josh Radnor"))).panelJson())
    }

    @Test
    fun onlineCardsDeduplicateAgainstLocalCastAndIncludeDeepServerActors() {
        val localCast = listOf(
            MetaPerson(name = "Josh Radnor", role = "Ted Mosby", photo = "https://local/ted.jpg", tmdbId = 55),
            MetaPerson(name = "Cobie Smulders", role = null, photo = null, tmdbId = 77),
            MetaPerson(name = "Heo Jun-ho", role = "Ahn Hyeon", photo = null, tmdbId = 88),
        )
        val cards = listOf(
            // Matches the local actor by name; the local portrait and TMDB id stay.
            XRayApiCard(name = "Josh Radnor", line = "Ted", picture = "https://srv/ted.jpg"),
            // The same person under another spelling: the TMDB id tells.
            XRayApiCard(name = "Huh Joon-ho", line = "Ahn Hyeon", picture = "https://srv/heo.jpg", ids = mapOf("Tmdb" to "88")),
            // A face it isn't sure about is a card of its own.
            XRayApiCard(name = "Cobie Smulders?", line = "Robin", picture = "https://srv/look?face=01"),
            // Deeper cast member absent from the local pool: must still surface in scene!
            XRayApiCard(name = "Lyndsy Fonseca", line = "Daughter", picture = "https://srv/daughter.jpg", ids = mapOf("Tmdb" to "116882")),
        )

        val (matches, people) = mapXRayCardsToSceneMatches(cards, localCast)
        assertEquals(listOf("tmdb:55", "tmdb:88", "name:cobie smulders?", "tmdb:116882"), matches.map { it.key })
        assertEquals(listOf(0, 1, 2, 3), matches.map { it.card })

        val merged = mergeXRayCastCandidates(
            titleCast = localCast,
            episodeCast = emptyList(),
            episodeGuestStars = people,
            maxCandidates = 30,
        )
        val items = buildPauseOverlayCastItems(
            titleCast = localCast,
            candidatePool = merged,
            sceneMatches = matches,
            limit = 6,
        )
        assertEquals(
            listOf("Josh Radnor", "Heo Jun-ho", "Cobie Smulders?", "Lyndsy Fonseca", "Cobie Smulders"),
            items.map { it.name },
        )
        assertEquals(listOf(true, true, true, true, false), items.map { it.inScene })
        assertEquals(listOf(0, 1, 2, 3, -1), items.map { it.card })
        assertEquals("https://local/ted.jpg", items[0].photo)
        assertEquals("https://srv/heo.jpg", items[1].photo)
        assertEquals("https://srv/daughter.jpg", items[3].photo)
    }

    @Test
    fun encodeFrameToJpegProducesValidJpegBytes() {
        val width = 64
        val height = 36
        val rgba = ByteArray(width * height * 4) { idx ->
            when (idx % 4) {
                0 -> 0x90.toByte()
                1 -> 0x60.toByte()
                2 -> 0x40.toByte()
                else -> 0xFF.toByte()
            }
        }
        val jpeg = PlayerXRayRecognizer.encodeFrameToJpeg(CapturedVideoFrame(width, height, rgba))
        assertNotNull(jpeg)
        assertTrue(jpeg.size > 100, "Expected non-trivial JPEG payload, got ${jpeg.size} bytes")
        assertEquals(0xFF.toByte(), jpeg[0])
        assertEquals(0xD8.toByte(), jpeg[1])
    }

    @Test
    fun ensembleEpisodeDoesNotTruncateOnlineExtraCastMatches() {
        val ensembleEpisodeCast = (1..30).map { idx ->
            MetaPerson(name = "Regular $idx", role = "Role $idx", tmdbId = 100 + idx)
        }
        val extraActor = MetaPerson(name = "Guest Cameo", role = "Cameo", photo = "https://srv/cameo.jpg")
        val candidates = mergeXRayCastCandidates(
            titleCast = ensembleEpisodeCast,
            episodeCast = listOf(extraActor) + ensembleEpisodeCast,
            episodeGuestStars = emptyList(),
            maxCandidates = maxOf(28, 28 + 1),
        )
        val items = buildPauseOverlayCastItems(
            titleCast = ensembleEpisodeCast,
            candidatePool = candidates,
            sceneMatches = listOf(XRayCastMatch(key = xrayCastKey(extraActor), score = 1.0f)),
            limit = 6,
        )
        assertEquals("Guest Cameo", items.first().name)
        assertTrue(items.first().inScene)
    }
}
