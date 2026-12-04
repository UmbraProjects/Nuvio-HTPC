package com.nuvio.app.features.iptv

import com.nuvio.app.features.addons.AddonCatalog
import com.nuvio.app.features.addons.AddonManifest
import com.nuvio.app.features.addons.ManagedAddon
import java.net.URLEncoder
import java.time.Instant
import java.time.LocalDateTime
import java.time.OffsetDateTime
import java.time.ZoneOffset
import java.time.format.DateTimeFormatter
import java.util.Base64
import java.util.Locale
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.atomic.AtomicReference
import kotlin.coroutines.coroutineContext
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitAll
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.sync.Semaphore
import kotlinx.coroutines.sync.withPermit
import kotlinx.coroutines.withContext
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.booleanOrNull
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import kotlinx.serialization.json.longOrNull

/** One live-TV channel catalog offered by an installed Stremio/Nuvio add-on. */
data class IptvAddonCatalogChoice(
    val addon: ManagedAddon,
    val manifest: AddonManifest,
    val catalog: AddonCatalog,
) {
    val listName: String get() = IptvAddonClient.cleanName(catalog.name).ifBlank { catalog.id }
    val addonName: String get() = addon.displayTitle
}

/** Pure URL, reference and filtering helpers for add-on channel playlists. */
internal object IptvAddonUrls {
    const val REF_PREFIX = "addon-ref:"
    const val EPG_PREFIX = "addon-epg:"

    private val json = Json { ignoreUnknownKeys = true }

    data class Ref(val base: String, val type: String, val id: String)
    data class EpgSpec(val base: String, val type: String, val catalog: String)

    fun isRef(url: String?): Boolean = url?.startsWith(REF_PREFIX) == true
    fun isEpgUrl(url: String?): Boolean = url?.startsWith(EPG_PREFIX) == true

    fun ref(base: String, type: String, id: String): String {
        val payload = """{"b":${JsonPrimitive(base)},"t":${JsonPrimitive(type)},"i":${JsonPrimitive(id)}}"""
        return REF_PREFIX + Base64.getUrlEncoder().withoutPadding().encodeToString(payload.toByteArray(Charsets.UTF_8))
    }

    fun decodeRef(url: String?): Ref? {
        if (!isRef(url)) return null
        return runCatching {
            val raw = Base64.getUrlDecoder().decode(url!!.removePrefix(REF_PREFIX)).toString(Charsets.UTF_8)
            val obj = json.parseToJsonElement(raw).jsonObject
            Ref(
                base = obj["b"]?.jsonPrimitive?.contentOrNull?.takeIf { it.isNotBlank() } ?: return null,
                type = obj["t"]?.jsonPrimitive?.contentOrNull?.takeIf { it.isNotBlank() } ?: return null,
                id = obj["i"]?.jsonPrimitive?.contentOrNull?.takeIf { it.isNotBlank() } ?: return null,
            )
        }.getOrNull()
    }

    fun epgUrl(base: String, type: String, catalog: String): String {
        val payload = """{"b":${JsonPrimitive(base)},"t":${JsonPrimitive(type)},"c":${JsonPrimitive(catalog)}}"""
        return EPG_PREFIX + Base64.getUrlEncoder().withoutPadding().encodeToString(payload.toByteArray(Charsets.UTF_8))
    }

    fun decodeEpgUrl(url: String?): EpgSpec? {
        if (!isEpgUrl(url)) return null
        return runCatching {
            val raw = Base64.getUrlDecoder().decode(url!!.removePrefix(EPG_PREFIX)).toString(Charsets.UTF_8)
            val obj = json.parseToJsonElement(raw).jsonObject
            EpgSpec(
                base = obj["b"]?.jsonPrimitive?.contentOrNull?.takeIf { it.isNotBlank() } ?: return null,
                type = obj["t"]?.jsonPrimitive?.contentOrNull?.takeIf { it.isNotBlank() } ?: return null,
                catalog = obj["c"]?.jsonPrimitive?.contentOrNull?.takeIf { it.isNotBlank() } ?: return null,
            )
        }.getOrNull()
    }

    /** Splits an add-on URL into its base path (without `/manifest.json`) and its `?query` suffix. */
    fun split(baseUrl: String): Pair<String, String> {
        val clean = baseUrl.trim().trimEnd('/')
        val q = clean.indexOf('?')
        var path = if (q >= 0) clean.substring(0, q).trimEnd('/') else clean
        if (path.endsWith("/manifest.json", ignoreCase = true)) {
            path = path.dropLast("/manifest.json".length)
        }
        return path to (if (q >= 0) clean.substring(q) else "")
    }

    fun manifestUrl(baseUrl: String): String = split(baseUrl).let { (p, q) -> "$p/manifest.json$q" }

    fun catalogUrl(baseUrl: String, type: String, id: String, extra: List<Pair<String, String>> = emptyList()): String {
        val (path, query) = split(baseUrl)
        val args = if (extra.isEmpty()) "" else "/" + extra.joinToString("&") { enc(it.first) + "=" + enc(it.second) }
        return "$path/catalog/${enc(type)}/${enc(id)}$args.json$query"
    }

    fun streamUrl(baseUrl: String, type: String, id: String): String {
        val (path, query) = split(baseUrl)
        return "$path/stream/${enc(type)}/${enc(id)}.json$query"
    }

    private fun enc(value: String): String = URLEncoder.encode(value, "UTF-8").replace("+", "%20")
}

/**
 * Loads Live TV channel lists, on-demand stream links, and native Stremio EPG guides from installed
 * add-ons (such as Pengu Play or CNCVerse Bridge).
 */
internal object IptvAddonClient {
    private const val MAX_CHANNELS = 30_000
    private const val MAX_PAGES = 150
    private const val PAGE_LIMIT = 2000
    private const val GUIDE_PAGE_LIMIT = 1000
    private const val MAX_GUIDE_DAYS = 3
    private const val PARALLEL_GROUPS = 4
    private const val LINKS_TTL_MS = 3 * 60_000L

    private val TYPES = setOf("tv", "channel", "channels", "live")
    private val NOT_CHANNELS = listOf("highlight", "replay", "recap", "catchup", "catch-up", "vod", "movie", "series")
    private val NOT_A_STREAM = Regex("(?i)support us|donat|buy me a coffee|patreon|ko-fi")
    private val TRAILING_TYPE = Regex("\\s*\\((tv|channel|channels|live)\\)\\s*$", RegexOption.IGNORE_CASE)
    private val LEADING_SYMBOLS = Regex("^[^\\p{L}\\p{N}]+")
    private val UTC_DAY = DateTimeFormatter.ofPattern("yyyy-MM-dd", Locale.US).withZone(ZoneOffset.UTC)

    private val json = Json { ignoreUnknownKeys = true }

    private class CachedLinks(val at: Long, val candidates: List<IptvStreamCandidate>)
    private val linkCache = ConcurrentHashMap<String, CachedLinks>()

    /** Returns every Live TV channel catalog offered by active installed add-ons. */
    fun channelLists(addons: List<ManagedAddon>): List<IptvAddonCatalogChoice> = addons.flatMap { addon ->
        val manifest = addon.manifest?.takeIf { addon.isActive } ?: return@flatMap emptyList()
        manifest.catalogs.filter { isChannelList(it) }.map { IptvAddonCatalogChoice(addon, manifest, it) }
    }

    fun isChannelList(catalog: AddonCatalog): Boolean {
        if (catalog.type.lowercase(Locale.ROOT) !in TYPES) return false
        if (catalog.extra.any { it.isRequired && !it.name.equals("genre", true) && !it.name.equals("skip", true) }) {
            return false
        }
        val combined = "${catalog.id} ${catalog.name}".lowercase(Locale.ROOT)
        return NOT_CHANNELS.none { combined.contains(it) }
    }

    fun cleanName(name: String): String = name
        .replace(TRAILING_TYPE, "")
        .replace(LEADING_SYMBOLS, "")
        .trim()

    suspend fun load(playlist: IptvPlaylist): IptvPlaylistContent = withContext(Dispatchers.IO) {
        val baseUrl = playlist.url?.trim().orEmpty()
        val addonType = playlist.addonType?.trim().orEmpty()
        val addonCatalog = playlist.addonCatalog?.trim().orEmpty()
        if (baseUrl.isEmpty() || addonType.isEmpty() || addonCatalog.isEmpty()) {
            throw IptvSourceException(IptvSourceException.Kind.NoUrl, "Add-on playlist is incomplete")
        }

        val manifest = fetchJsonObject(IptvAddonUrls.manifestUrl(baseUrl))
        val catalog = manifest["catalogs"]?.jsonArrayOrNull()
            ?.mapNotNull { it as? JsonObject }
            ?.firstOrNull {
                it.str("id") == addonCatalog && it.str("type").equals(addonType, ignoreCase = true)
            }
            ?: throw IptvSourceException(IptvSourceException.Kind.BadResponse, "Add-on catalog \"$addonCatalog\" not found")

        val genres = genreOptions(catalog)
        val extras = extraNames(catalog)
        val limit = if ("limit" in extras) PAGE_LIMIT else null
        val listName = playlist.name.ifBlank { cleanName(catalog.str("name")).ifBlank { addonCatalog } }

        var seenTotal = ConcurrentHashMap.newKeySet<String>()
        val firstError = AtomicReference<Throwable?>(null)
        val gate = Semaphore(PARALLEL_GROUPS)

        var groups: List<Pair<String, List<MetaItem>>> = coroutineScope {
            (genres.ifEmpty { listOf<String?>(null) }).map { genre ->
                async {
                    gate.withPermit {
                        val result = runCatching { readAllPages(baseUrl, addonType, addonCatalog, genre, seenTotal, limit = limit) }
                        result.exceptionOrNull()?.let { err ->
                            if (err is CancellationException) throw err
                            firstError.compareAndSet(null, err)
                        }
                        (genre ?: "") to result.getOrDefault(emptyList())
                    }
                }
            }.awaitAll()
        }

        if (groups.all { it.second.isEmpty() } && "date" in extras) {
            val today = UTC_DAY.format(Instant.now())
            seenTotal = ConcurrentHashMap.newKeySet()
            val byDay = runCatching { readAllPages(baseUrl, addonType, addonCatalog, null, seenTotal, date = today, limit = limit) }
            byDay.exceptionOrNull()?.let { if (it is CancellationException) throw it }
            val metas = byDay.getOrDefault(emptyList())
            if (metas.isNotEmpty()) {
                groups = listOf("" to metas)
            } else if (byDay.isFailure) {
                firstError.compareAndSet(null, byDay.exceptionOrNull())
            }
        }

        if (groups.all { it.second.isEmpty() }) {
            firstError.get()?.let { throw it.asIptvError() }
            throw IptvSourceException(IptvSourceException.Kind.BadResponse, "No channels found in add-on catalog")
        }

        val categoryIds = LinkedHashMap<String, String>()
        val channels = ArrayList<IptvChannel>()
        var uid = 0
        for ((genre, metas) in groups) {
            for (meta in metas) {
                val groupName = genre.ifBlank { meta.genre ?: listName }
                val catId = categoryIds.getOrPut(groupName) { "addon_cat_${categoryIds.size}" }
                uid++
                channels += IptvChannel(
                    uid = uid,
                    key = meta.id,
                    num = uid,
                    name = meta.name,
                    logo = meta.logo,
                    categoryId = catId,
                    url = IptvAddonUrls.ref(baseUrl, meta.type.ifBlank { addonType }, meta.id),
                    epgId = meta.id,
                )
            }
        }
        val categories = categoryIds.entries.map { (name, id) -> IptvCategory(id = id, name = name) }
        val nativeGuide = hasNativeGuide(manifest, extras)
        val guideUrl = playlist.epgUrl?.trim()?.takeIf { it.isNotEmpty() }
            ?: if (nativeGuide) IptvAddonUrls.epgUrl(baseUrl, addonType, addonCatalog) else null

        IptvPlaylistContent.build(
            playlist = playlist,
            categories = categories,
            channels = channels,
            guideUrl = guideUrl,
        )
    }

    /** Resolves playable stream candidates for an add-on channel on demand. */
    suspend fun streamCandidates(playlist: IptvPlaylist, channel: IptvChannel): List<IptvStreamCandidate> =
        withContext(Dispatchers.IO) {
            val cacheKey = channel.url ?: "${playlist.id}:${channel.key}"
            val now = System.currentTimeMillis()
            linkCache[cacheKey]?.takeIf { now - it.at < LINKS_TTL_MS }?.let { return@withContext it.candidates }

            val ref = IptvAddonUrls.decodeRef(channel.url) ?: run {
                val base = playlist.url?.trim()?.takeIf { it.isNotEmpty() } ?: return@withContext emptyList()
                val type = playlist.addonType?.trim()?.takeIf { it.isNotEmpty() } ?: "tv"
                IptvAddonUrls.Ref(base, type, channel.key)
            }

            val obj = runCatching { fetchJsonObject(IptvAddonUrls.streamUrl(ref.base, ref.type, ref.id)) }
                .getOrElse { err ->
                    if (err is CancellationException) throw err
                    return@withContext emptyList()
                }
            val streams = obj["streams"]?.jsonArrayOrNull() ?: return@withContext emptyList()
            val candidates = streams.mapNotNull { el ->
                val s = el as? JsonObject ?: return@mapNotNull null
                val link = s.str("url").trim().takeIf { it.startsWith("http://") || it.startsWith("https://") }
                    ?: return@mapNotNull null
                val info = listOf(s.str("name"), s.str("title"), s.str("description")).joinToString(" ")
                if (NOT_A_STREAM.containsMatchIn(info)) return@mapNotNull null
                IptvStreamCandidate(link, inferFormat(link))
            }.distinctBy { it.url }

            if (candidates.isNotEmpty()) {
                if (linkCache.size > 300) linkCache.clear()
                linkCache[cacheKey] = CachedLinks(now, candidates)
            }
            candidates
        }

    /** Loads a Stremio native EPG guide (`epgProvider: true` + `date` catalog extra) into [XmltvGuide]. */
    suspend fun loadGuide(url: String, channels: List<IptvChannel>): XmltvGuide = withContext(Dispatchers.IO) {
        val spec = IptvAddonUrls.decodeEpgUrl(url)
            ?: throw IptvSourceException(IptvSourceException.Kind.BadUrl, "Bad add-on EPG URL")
        val now = System.currentTimeMillis()
        val windowStart = now - XmltvGuide.WINDOW_BEFORE_MS
        val windowEnd = now + XmltvGuide.WINDOW_AFTER_MS
        val dayMs = 24 * 60 * 60_000L
        val startMs = maxOf(windowStart, now - dayMs)
        var dayStart = startMs - Math.floorMod(startMs, dayMs)

        val entriesByChannel = HashMap<String, MutableList<IptvEpgEntry>>()
        var days = 0
        while (dayStart < windowEnd && days < MAX_GUIDE_DAYS) {
            coroutineContext.ensureActive()
            val date = UTC_DAY.format(Instant.ofEpochMilli(dayStart))
            val dayIds = HashSet<String>()
            var skip = 0
            for (page in 0 until MAX_PAGES) {
                coroutineContext.ensureActive()
                val extra = buildList {
                    add("date" to date)
                    if (skip > 0) add("skip" to skip.toString())
                    add("limit" to GUIDE_PAGE_LIMIT.toString())
                }
                val obj = runCatching { fetchJsonObject(IptvAddonUrls.catalogUrl(spec.base, spec.type, spec.catalog, extra)) }
                    .getOrElse { err ->
                        if (err is CancellationException) throw err
                        break
                    }
                val metas = obj["metasDetailed"]?.jsonArrayOrNull() ?: obj["metas"]?.jsonArrayOrNull() ?: break
                if (metas.isEmpty()) break
                var newIds = 0
                for (el in metas) {
                    val m = el as? JsonObject ?: continue
                    val id = m.str("id").trim().ifBlank { null } ?: continue
                    if (dayIds.add(id)) newIds++
                    val videos = m["videos"]?.jsonArrayOrNull() ?: continue
                    val list = entriesByChannel.getOrPut(id) { ArrayList() }
                    for (vEl in videos) {
                        val v = vEl as? JsonObject ?: continue
                        val start = parseTimeMs(v["startTime"]) ?: continue
                        val stop = parseTimeMs(v["endTime"]) ?: continue
                        if (stop <= start || stop < windowStart || start > windowEnd) continue
                        val title = v.str("title").trim().ifBlank { v.str("name").trim() }.ifBlank { null } ?: continue
                        val desc = v.str("overview").trim().ifBlank { v.str("description").trim() }.ifBlank { null }
                        val genre = v["genres"]?.jsonArrayOrNull()?.firstOrNull()?.jsonPrimitive?.contentOrNull?.trim()?.ifBlank { null }
                        val image = v.str("thumbnail").trim().takeIf { it.startsWith("http://") || it.startsWith("https://") }
                        list += IptvEpgEntry(
                            title = title,
                            startMs = start,
                            endMs = stop,
                            kind = null,
                            desc = desc,
                            image = image,
                        )
                    }
                }
                if (newIds == 0) break
                skip += metas.size
            }
            dayStart += dayMs
            days++
        }

        val wantedIds = channels.mapNotNull { it.epgId?.lowercase(Locale.ROOT) }.toSet()
        val byId = LinkedHashMap<String, List<IptvEpgEntry>>()
        for ((id, list) in entriesByChannel) {
            val key = id.lowercase(Locale.ROOT)
            if (wantedIds.isEmpty() || key in wantedIds) {
                byId[key] = list.distinctBy { it.startMs }.withoutOverlaps()
            }
        }
        XmltvGuide(url = url, fetchedAt = now, programmes = byId, names = emptyMap())
    }

    internal fun clearCache() {
        linkCache.clear()
    }

    private data class MetaItem(
        val id: String,
        val type: String,
        val name: String,
        val logo: String?,
        val genre: String?,
    )

    private suspend fun readAllPages(
        baseUrl: String,
        type: String,
        catalogId: String,
        genre: String?,
        seenTotal: MutableSet<String>,
        date: String? = null,
        limit: Int? = null,
    ): List<MetaItem> {
        val list = ArrayList<MetaItem>()
        val seen = HashSet<String>()
        var skip = 0
        for (page in 0 until MAX_PAGES) {
            coroutineContext.ensureActive()
            val extra = buildList {
                genre?.let { add("genre" to it) }
                date?.let { add("date" to it) }
                if (skip > 0 || limit != null) add("skip" to skip.toString())
                limit?.let { add("limit" to it.toString()) }
            }
            val obj = try {
                fetchJsonObject(IptvAddonUrls.catalogUrl(baseUrl, type, catalogId, extra))
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                if (page == 0) throw e
                break
            }
            val metas = obj["metas"]?.jsonArrayOrNull() ?: obj["metasDetailed"]?.jsonArrayOrNull() ?: break
            var added = 0
            for (el in metas) {
                val m = el as? JsonObject ?: continue
                val id = m.str("id").trim().ifBlank { null } ?: continue
                val name = m.str("name").trim().ifBlank { null } ?: continue
                if (!seen.add(id)) continue
                added++
                if (seenTotal.size >= MAX_CHANNELS) break
                seenTotal += id
                val logo = m.str("logo").ifBlank { m.str("poster") }.trim()
                    .takeIf { it.startsWith("http://") || it.startsWith("https://") }
                val ownGenre = m["genres"]?.jsonArrayOrNull()?.firstOrNull()?.jsonPrimitive?.contentOrNull?.trim()?.ifBlank { null }
                list += MetaItem(id, m.str("type").trim(), name, logo, ownGenre)
            }
            if (metas.isEmpty() || added == 0 || seenTotal.size >= MAX_CHANNELS) break
            skip += metas.size
        }
        return list
    }

    private suspend fun fetchJsonObject(url: String): JsonObject = IptvHttp.get(url, IPTV_DEFAULT_HEADERS) { input ->
        val text = input.gunzipIfNeeded().bufferedReader(Charsets.UTF_8).readText()
        json.parseToJsonElement(text).jsonObject
    }

    private fun genreOptions(catalog: JsonObject): List<String> {
        catalog["extra"]?.jsonArrayOrNull()?.forEach { el ->
            val e = el as? JsonObject ?: return@forEach
            if (!e.str("name").equals("genre", ignoreCase = true)) return@forEach
            val opts = e["options"]?.jsonArrayOrNull() ?: return emptyList()
            return opts.mapNotNull { it.jsonPrimitive.contentOrNull?.trim()?.ifBlank { null } }.distinct()
        }
        val supported = catalog["extraSupported"]?.jsonArrayOrNull() ?: return emptyList()
        if (supported.none { it.jsonPrimitive.contentOrNull.equals("genre", ignoreCase = true) }) return emptyList()
        val genres = catalog["genres"]?.jsonArrayOrNull() ?: return emptyList()
        return genres.mapNotNull { it.jsonPrimitive.contentOrNull?.trim()?.ifBlank { null } }.distinct()
    }

    private fun extraNames(catalog: JsonObject): Set<String> = buildSet {
        catalog["extra"]?.jsonArrayOrNull()?.forEach { el ->
            (el as? JsonObject)?.str("name")?.lowercase(Locale.ROOT)?.takeIf { it.isNotEmpty() }?.let(::add)
        }
        catalog["extraSupported"]?.jsonArrayOrNull()?.forEach { el ->
            el.jsonPrimitive.contentOrNull?.lowercase(Locale.ROOT)?.takeIf { it.isNotEmpty() }?.let(::add)
        }
    }

    private fun hasNativeGuide(manifest: JsonObject, extras: Set<String>): Boolean {
        val hints = manifest["behaviorHints"] as? JsonObject ?: return false
        val epgProvider = hints["epgProvider"]?.jsonPrimitive?.booleanOrNull == true
        return epgProvider && "date" in extras
    }

    private fun inferFormat(url: String): String {
        val path = url.substringBefore('?').substringBefore('#')
        return when {
            path.endsWith(".mpd", ignoreCase = true) -> IptvStreamFormat.DASH
            path.endsWith(".ts", ignoreCase = true) -> IptvStreamFormat.TS
            else -> IptvStreamFormat.HLS
        }
    }

    internal fun parseTimeMs(el: JsonElement?): Long? {
        val prim = el as? JsonPrimitive ?: return null
        prim.longOrNull?.let { return if (it < 100_000_000_000L) it * 1000L else it }
        val s = prim.contentOrNull?.trim()?.ifBlank { return null } ?: return null
        s.toLongOrNull()?.let { return if (it < 100_000_000_000L) it * 1000L else it }
        return runCatching { OffsetDateTime.parse(s).toInstant().toEpochMilli() }.getOrNull()
            ?: runCatching { Instant.parse(s).toEpochMilli() }.getOrNull()
            ?: runCatching { LocalDateTime.parse(s).toInstant(ZoneOffset.UTC).toEpochMilli() }.getOrNull()
    }

    private fun JsonObject.str(key: String): String = this[key]?.jsonPrimitive?.contentOrNull.orEmpty()
    private fun JsonElement.jsonArrayOrNull(): JsonArray? = this as? JsonArray
}
