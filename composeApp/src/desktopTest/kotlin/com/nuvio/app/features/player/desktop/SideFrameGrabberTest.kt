package com.nuvio.app.features.player.desktop

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertTrue

class SideFrameGrabberTest {

    @Test
    fun opensPausedAtTheFirstFrameAndReadsNothingAhead() {
        val options = SideFrameGrabber.options(headerLines = emptyList(), firstPositionMs = 296_040L)
        assertEquals("start=296.04", options.first())
        assertTrue("pause=yes" in options && "hr-seek=yes" in options && "aid=no" in options && "cache=no" in options)
        assertFalse(options.any { it.startsWith("http-header-fields") })
    }

    @Test
    fun headersKeepTheirCommasInMpvsListSyntax() {
        val options = SideFrameGrabber.options(
            headerLines = listOf("User-Agent: Mozilla/5.0 (X11, Linux)", """Referer: https://a.test/b\c"""),
            firstPositionMs = 0L,
        )
        assertEquals(
            """http-header-fields=User-Agent: Mozilla/5.0 (X11\, Linux),Referer: https://a.test/b\c""",
            options.last(),
        )
        assertEquals("start=0.0", options.first())
    }
}
