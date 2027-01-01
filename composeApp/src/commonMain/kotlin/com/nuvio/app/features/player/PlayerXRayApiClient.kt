package com.nuvio.app.features.player

import com.nuvio.app.features.addons.httpRequestRaw
import com.nuvio.app.features.details.MetaPerson
import kotlin.io.encoding.Base64
import kotlin.io.encoding.ExperimentalEncodingApi
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import kotlinx.serialization.Serializable
import kotlinx.serialization.Transient
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonObjectBuilder
import kotlinx.serialization.json.addJsonObject
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.put
import kotlinx.serialization.json.putJsonArray
import kotlinx.serialization.json.putJsonObject

/** What is playing. For an episode: the show's own IMDb/TMDB IDs with season and episode. */
internal data class XRayApiTitle(
    val imdb: String?,
    val tmdb: Int?,
    val season: Int?,
    val episode: Int?,
    val lengthSeconds: Double,
) {
    val hasExternalId: Boolean
        get() = !imdb.isNullOrBlank() || (tmdb != null && tmdb > 0)
}

@Serializable
internal data class XRayApiPerson(
    val name: String,
    val role: String = "",
    val photo: String = "",
)

/** Everybody who plays in the title (`POST /cast`), for titles whose cast the app doesn't have itself. */
@Serializable
internal class XRayApiCast(
    val people: List<XRayApiPerson> = emptyList(),
    /** A cartoon: nobody to see. */
    val voices: Boolean = false,
)

/**
 * Something to show, as the server words it. Only [name] and [picture] are always there: [line] goes under the name,
 * [note] is small print about the picture, [small] a second picture for the corner, [open] what pressing the card
 * shows, and [buttons] go with it. This is all the app knows about cards, so new kinds of them (a face it isn't sure
 * about, the real person behind a part) come from the server alone.
 */
@Serializable
internal data class XRayApiCard(
    val picture: String = "",
    val name: String = "",
    val line: String = "",
    val note: String = "",
    val small: String = "",
    val ids: Map<String, String> = emptyMap(),
    val open: XRayApiOpenCard? = null,
    val buttons: List<XRayApiButton> = emptyList(),
) {
    /** Whether pressing it leads anywhere. */
    val opens: Boolean get() = open != null || buttons.isNotEmpty()
}

@Serializable
internal data class XRayApiOpenCard(
    val heading: String = "",
    val picture: String = "",
    val cards: List<XRayApiCard> = emptyList(),
)

/** [send] goes back to the server, unread, with the same question. [id] is ours: the player's overlay names it. */
@Serializable
internal data class XRayApiButton(
    val name: String = "",
    val send: JsonObject = JsonObject(emptyMap()),
    @Transient val id: Int = -1,
)

/** What to do before asking again: wait so many seconds, and add the frames at these seconds, this wide. */
@Serializable
internal data class XRayApiNext(
    val pictures: List<Double> = emptyList(),
    val width: Int = 1600,
    val wait: Double = 0.0,
)

/** What `POST /look` says. Without [next] it is done. */
@Serializable
internal data class XRayApiAnswer(
    val heading: String = "",
    val cards: List<XRayApiCard> = emptyList(),
    val credit: String = "",
    val next: XRayApiNext? = null,
    /** Which server said it: only that one knows its buttons and its own pictures. */
    @Transient val server: String = "",
) {
    /** Pictures that start with "/" are on [server] itself, and every button gets its number. */
    fun from(server: String): XRayApiAnswer {
        var number = 0
        // Web addresses only: the overlay is a file: page, where a share address would make Windows sign in to that host.
        fun address(picture: String) = when {
            picture.startsWith("/") && !picture.startsWith("//") -> server + picture
            picture.startsWith("https://") || picture.startsWith("http://") -> picture
            else -> ""
        }
        fun placed(card: XRayApiCard): XRayApiCard = card.copy(
            picture = address(card.picture),
            small = address(card.small),
            buttons = card.buttons.map { it.copy(id = number++) },
            open = card.open?.let { view -> view.copy(picture = address(view.picture), cards = view.cards.map(::placed)) },
        )
        return copy(server = server, cards = cards.filter { it.name.isNotBlank() }.map(::placed))
    }

    fun button(id: Int): XRayApiButton? {
        fun search(cards: List<XRayApiCard>): XRayApiButton? = cards.firstNotNullOfOrNull { card ->
            card.buttons.firstOrNull { it.id == id } ?: card.open?.let { search(it.cards) }
        }
        return search(cards)
    }
}

/** A frame of the video at [second]. Without a [jpeg] the player couldn't take it, which the server wants to know. */
internal class XRayApiPicture(val second: Double, val jpeg: ByteArray?)

internal typealias XRayApiPost = suspend (url: String, body: String) -> Pair<Int, String>?

/**
 * Client for Slokker's X-Ray recognition API (`POST /cast` + `POST /look`, server version 1.3) with primary/backup
 * failover and a 60-second unhealthy-host cooldown. See https://github.com/xraydb/xraydb#build-it-into-your-app.
 */
internal class XRayApiClient(
    private val servers: List<String>,
    private val now: () -> Long = { System.currentTimeMillis() },
    private val postRaw: XRayApiPost = defaultPostRaw,
) {
    // Whatever the server adds later is ignored, and a null counts as "not there".
    private val json = Json {
        ignoreUnknownKeys = true
        coerceInputValues = true
    }
    private val cooldownMutex = Mutex()
    private val restsUntil = mutableMapOf<String, Long>()

    /** Asks for the whole cast when playback starts, which also gets the server ready for this title. */
    suspend fun cast(title: XRayApiTitle): XRayApiCast? {
        if (servers.isEmpty() || !title.hasExternalId) return null
        val body = buildJsonObject { putTitle(title) }
        for (server in inOrder()) {
            val (status, text) = post(server, "/cast", body) ?: continue
            if (status == 429) return null
            if (status != 200) continue
            read<XRayApiCast>(server, text)?.let { return it }
        }
        return null
    }

    /**
     * Who is at [second]? Without [pictures] the server answers from what was found there before, and nothing of the
     * video leaves the app. [send] is what a pressed button carries, [first] the server that made that button.
     *
     * A server older than 1.3 answers 404 here; then the next one is asked.
     */
    suspend fun ask(
        title: XRayApiTitle,
        second: Double,
        language: String,
        pictures: List<XRayApiPicture> = emptyList(),
        send: JsonObject? = null,
        first: String? = null,
    ): XRayApiAnswer? {
        if (servers.isEmpty() || !title.hasExternalId) return null
        return withContext(Dispatchers.IO) {
            val body = question(title, second, language, pictures, send)
            for (server in inOrder(first)) {
                val (status, text) = post(server, "/look", body) ?: continue
                if (status == 429) return@withContext null
                if (status != 200) continue
                read<XRayApiAnswer>(server, text)?.let { return@withContext it.from(server) }
            }
            null
        }
    }

    @OptIn(ExperimentalEncodingApi::class)
    private fun question(
        title: XRayApiTitle,
        second: Double,
        language: String,
        pictures: List<XRayApiPicture>,
        send: JsonObject?,
    ): JsonObject = buildJsonObject {
        putTitle(title)
        put("at", second)
        put("language", language)
        // The real people behind the parts of a true story come as cards, too.
        put("real", true)
        if (pictures.isNotEmpty()) {
            putJsonArray("pictures") {
                for (picture in pictures) {
                    addJsonObject {
                        put("at", picture.second)
                        picture.jpeg?.let { put("image", Base64.encode(it)) }
                    }
                }
            }
        }
        send?.forEach { (name, value) -> put(name, value) }
    }

    /**
     * Asks about the paused moment and then does what the server says next, until it is done: which frames to take, how
     * wide, how long to wait. Those rules are only on the server, so they can change without an update here.
     *
     * [show] gets every answer; each one replaces the one before. [pictures] collects the frames, for the next press of
     * a button. Sends frames, so only call it when the viewer asked for it. False if no server answered.
     */
    suspend fun follow(
        title: XRayApiTitle,
        second: Double,
        language: String,
        pictures: MutableList<XRayApiPicture> = mutableListOf(),
        send: JsonObject? = null,
        first: String? = null,
        takePictures: suspend (seconds: List<Double>, width: Int) -> List<XRayApiPicture>,
        show: suspend (XRayApiAnswer) -> Unit,
    ): Boolean {
        var server = first
        var answered = false
        repeat(MAX_QUESTIONS) {
            val answer = ask(title, second, language, pictures.toList(), send, server) ?: return answered
            answered = true
            server = answer.server
            show(answer)
            val next = answer.next ?: return true
            val wanted = next.pictures.take(MAX_PICTURES - pictures.size)
            if (wanted.isEmpty() && next.wait <= 0.0) return true
            // The frames can be taken while it waits.
            coroutineScope {
                launch { delay((next.wait * 1000).toLong().coerceIn(0L, MAX_WAIT_MS)) }
                if (wanted.isNotEmpty()) pictures += takePictures(wanted, next.width.coerceIn(MIN_WIDTH, MAX_WIDTH))
            }
        }
        return true
    }

    private fun JsonObjectBuilder.putTitle(title: XRayApiTitle) {
        putJsonObject("ids") {
            title.imdb?.takeIf { it.isNotBlank() }?.let { put("Imdb", it) }
            title.tmdb?.takeIf { it > 0 }?.let { put("Tmdb", it.toString()) }
        }
        if (title.episode != null) {
            put("season", title.season ?: 1)
            put("episode", title.episode)
        }
        put("length", title.lengthSeconds)
    }

    private suspend inline fun <reified T> read(server: String, text: String): T? {
        val told = runCatching { json.decodeFromString<T>(text) }.getOrNull()
        if (told == null) coolDown(server)
        return told
    }

    private suspend fun post(server: String, path: String, body: JsonObject): Pair<Int, String>? {
        val result = try {
            postRaw(server.trimEnd('/') + path, body.toString())
        } catch (e: CancellationException) {
            throw e
        } catch (_: Exception) {
            null
        }
        if (result != null && result.first in HANDLED_HTTP_STATUSES) {
            return result
        }
        coolDown(server)
        return null
    }

    private suspend fun coolDown(server: String) {
        cooldownMutex.withLock {
            restsUntil[server] = now() + SERVER_COOLDOWN_MS
        }
    }

    private suspend fun inOrder(first: String? = null): List<String> {
        val currentMs = now()
        val healthy = cooldownMutex.withLock {
            servers.filter { (restsUntil[it] ?: 0L) <= currentMs }
        }
        return healthy.sortedBy { it != first }
    }

    companion object {
        private val HANDLED_HTTP_STATUSES = setOf(200, 400, 404, 429)
        private const val SERVER_COOLDOWN_MS = 60_000L

        // Whatever a server says: no more than this for one paused moment.
        private const val MAX_QUESTIONS = 20
        private const val MAX_PICTURES = 5
        private const val MAX_WAIT_MS = 30_000L
        private const val MIN_WIDTH = 320
        private const val MAX_WIDTH = 2560

        private val defaultPostRaw: XRayApiPost = { url, body ->
            val response = httpRequestRaw(
                method = "POST",
                url = url,
                headers = mapOf(
                    "Content-Type" to "application/json",
                    "Accept" to "application/json",
                ),
                body = body,
                callTimeoutMs = 20_000L,
                connectTimeoutMs = 4_000L,
            )
            response.status to response.body
        }
    }
}

/** Shared runtime entry point backed by [XRayConfig.SERVERS] from `local.properties`. */
internal object OnlineXRayService {
    val servers: List<String> by lazy {
        parseXRayServerUrls(XRayConfig.SERVERS)
    }

    val isConfigured: Boolean
        get() = servers.isNotEmpty()

    val client: XRayApiClient by lazy {
        XRayApiClient(servers = servers)
    }
}

internal fun parseXRayServerUrls(raw: String): List<String> =
    raw.split(",")
        .map { it.trim().trimEnd('/') }
        .filter { it.startsWith("https://") || it.startsWith("http://") }
        .distinct()

/**
 * Turns the server's [cards] into [XRayCastMatch] scores, in its order, and into the [MetaPerson] entries they stand
 * for.
 *
 * Somebody who is already in [localCandidates], by TMDB id or else by name, keeps their key and their own portrait, so
 * nobody is in the pause overlay twice. Everybody else, such as a guest the app doesn't know or a face with a "?",
 * comes with what the server says.
 */
internal fun mapXRayCardsToSceneMatches(
    cards: List<XRayApiCard>,
    localCandidates: List<MetaPerson>,
): Pair<List<XRayCastMatch>, List<MetaPerson>> {
    val localById = HashMap<Int, MetaPerson>(localCandidates.size)
    val localByName = HashMap<String, MetaPerson>(localCandidates.size)
    for (person in localCandidates) {
        person.tmdbId?.takeIf { it > 0 }?.let { localById.putIfAbsent(it, person) }
        val norm = person.name.trim().lowercase()
        if (norm.isNotEmpty()) localByName.putIfAbsent(norm, person)
    }

    val seenKeys = HashSet<String>()
    val matches = ArrayList<XRayCastMatch>(cards.size)
    val people = ArrayList<MetaPerson>(cards.size)
    cards.forEachIndexed { index, card ->
        val name = card.name.trim()
        if (name.isEmpty()) return@forEachIndexed
        val tmdbId = card.ids["Tmdb"]?.toIntOrNull()?.takeIf { it > 0 }
        val role = card.line.trim().takeIf { it.isNotEmpty() }
        val photo = card.picture.trim().takeIf { it.isNotEmpty() }
        val local = tmdbId?.let(localById::get) ?: localByName[name.lowercase()]
        val person = local?.copy(
            role = local.role?.takeIf { it.isNotBlank() } ?: role,
            photo = local.photo?.takeIf { it.isNotBlank() } ?: photo,
        ) ?: MetaPerson(name = name, role = role, photo = photo, tmdbId = tmdbId)
        val key = xrayCastKey(person)
        if (!seenKeys.add(key)) return@forEachIndexed
        people += person
        matches += XRayCastMatch(
            key = key,
            score = (1.0f - index * 0.001f).coerceAtLeast(0.5f),
            card = index,
        )
    }
    return matches to people
}

/**
 * The cards for the player's overlay, which draws them as they are and names a pressed button by its
 * [XRayApiButton.id]. Null while no card opens anything: then the pause overlay's cast row shows it all.
 */
internal fun XRayApiAnswer.panelJson(): String? {
    if (cards.none { it.opens }) return null
    return buildJsonObject {
        put("heading", heading)
        put("credit", credit)
        putPanelCards(cards)
    }.toString()
}

private fun JsonObjectBuilder.putPanelCards(cards: List<XRayApiCard>) {
    putJsonArray("cards") {
        for (card in cards) {
            addJsonObject {
                put("picture", card.picture)
                put("name", card.name)
                put("line", card.line)
                put("note", card.note)
                put("small", card.small)
                putJsonArray("buttons") {
                    for (button in card.buttons) {
                        addJsonObject {
                            put("name", button.name)
                            put("id", button.id)
                        }
                    }
                }
                card.open?.let { view ->
                    putJsonObject("open") {
                        put("heading", view.heading)
                        put("picture", view.picture)
                        putPanelCards(view.cards)
                    }
                }
            }
        }
    }
}
