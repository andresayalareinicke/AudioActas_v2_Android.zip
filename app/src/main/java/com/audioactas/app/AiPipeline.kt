package com.audioactas.app

import android.content.Context
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.withContext
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.MultipartBody
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.asRequestBody
import okhttp3.RequestBody.Companion.toRequestBody
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.util.concurrent.TimeUnit

object AiPipeline {

    // Tope de Groq Gratis: 1,800s (30 min/hora) por cada modelo Whisper -> cortamos en 29.5 min
    // y alternamos whisper-large-v3-turbo + whisper-large-v3 para procesar hasta ~59 min de corrido.
    private const val GROQ_WHISPER_MAX_CHUNK_SEC = 1_770L

    // Tope de Groq Gratis en modelos de texto: 8,000 TPM (entrada + salida).
    // 11,000 caracteres compactados ≈ 2,800-3,200 tokens de entrada + ~2,000 de salida = seguro < 8,000 TPM.
    private const val MAX_TRANSCRIPT_CHARS_PER_CALL = 11_000
    private const val MIN_RECURSIVE_SPLIT_CHARS = 3_800
    private const val MAX_RATE_LIMIT_WAIT_MS = 65_000L

    private val client = OkHttpClient.Builder()
        .connectTimeout(60, TimeUnit.SECONDS)
        .writeTimeout(180, TimeUnit.SECONDS)
        .readTimeout(240, TimeUnit.SECONDS)
        .build()

    private val FULL_SUMMARY_PROMPT = """
Actúa como un analista experto en documentación y toma de actas. Recibirás la transcripción completa de un audio con marcas de tiempo reales [MM:SS] o [HH:MM:SS].

Genera un informe exhaustivo y muy detallado en español. NO hagas un resumen corto ni omitas cifras, nombres, acuerdos o matices importantes.

REGLAS ESTRICTAS DE FORMATO (OBLIGATORIO):
- Incluye SIEMPRE exactamente las 5 secciones numeradas del 1 al 5 con los títulos exactos de abajo.
- Cada tema, dato, fecha, tarea o decisión debe ir en un punto separado empezando con "- " (no mezcles varios datos en un solo párrafo).
- Si no hubo menciones en la sección 3, 4 o 5, incluye igual el encabezado y escribe: "- Sin menciones en este audio."

1. CONTEXTO GENERAL
- Propósito del audio, participantes identificados y visión global del contenido.

2. DESARROLLO CRONOLÓGICO DETALLADO POR TEMA (CON MINUTO EXACTO)
- Divide toda la grabación en bloques temáticos en orden cronológico cubriendo el 100% del tiempo.
- Usa encabezados con rango real: [MM:SS - MM:SS] Tema: Título del tema
- Debajo de cada tema, detalla en puntos separados ("- ") los argumentos, explicaciones, problemas, ejemplos, cifras, nombres y conclusiones antes de pasar al siguiente tema.

3. FECHAS, HORARIOS Y PLAZOS MENCIONADOS
- Lista en puntos separados cada fecha, día, hora, entrega o vencimiento mencionado, indicando a qué corresponde y su minuto [MM:SS].

4. TAREAS, PENDIENTES Y RESPONSABLES
- Lista en puntos separados cada acción o compromiso acordado con: qué se debe hacer, responsable (si se menciona), plazo (si se menciona) y minuto [MM:SS].

5. DATOS, CIFRAS Y DECISIONES CLAVE
- Lista en puntos separados cada número, monto, porcentaje, indicador, herramienta, archivo, contacto o acuerdo final mencionado, con su minuto [MM:SS].
""".trimIndent()

    private val PART_SUMMARY_PROMPT = """
Actúa como un analista experto en toma de actas. Recibirás UN TRAMO de una reunión larga con marcas de tiempo reales [MM:SS] o [HH:MM:SS].

Redacta en español el análisis COMPLETO y exhaustivo de ESTE TRAMO sin omitir detalles, cifras, nombres, fechas ni acuerdos.

REGLAS ESTRICTAS DE FORMATO (OBLIGATORIO EN TODOS LOS TRAMOS):
- DEBES incluir SIEMPRE las 5 secciones numeradas exactamente del 1 al 5, en este orden y con estos títulos exactos.
- Cada punto importante, fecha, tarea, dato o cifra debe ir en una línea separada empezando con "- ".
- NUNCA omitas ninguna de las 5 secciones. Si en este tramo no hubo menciones para una sección, escribe exactamente: "- Sin menciones en este tramo."

1. CONTEXTO DEL TRAMO
- De qué trata este tramo de la reunión y qué participantes o áreas intervienen (en puntos separados).

2. DESARROLLO CRONOLÓGICO DETALLADO POR TEMA (CON MINUTO EXACTO)
- Divide este tramo en bloques temáticos en orden cronológico usando: [MM:SS - MM:SS] Tema: Título del tema
- Debajo de cada tema, resume en puntos separados ("- ") todo lo conversado: argumentos, problemas, ejemplos, explicaciones y conclusiones sin saltar minutos.

3. FECHAS, HORARIOS Y PLAZOS MENCIONADOS
- En puntos separados ("- "), cada fecha, hora, reunión o plazo mencionado en este tramo con su minuto [MM:SS].

4. TAREAS, PENDIENTES Y RESPONSABLES
- En puntos separados ("- "), cada tarea o compromiso acordado en este tramo indicando acción, responsable, plazo y minuto [MM:SS].

5. DATOS, CIFRAS Y DECISIONES CLAVE
- En puntos separados ("- "), cada cifra, monto, porcentaje, nombre clave, archivo, herramienta o decisión final tomada en este tramo con su minuto [MM:SS].
""".trimIndent()

    private val CONSOLIDATION_PROMPT = """
Actúa como un analista ejecutivo de actas. Recibirás los puntos clave extraídos de todos los tramos de una reunión larga.

Tu tarea es UNIFICAR Y CONSOLIDAR toda la reunión en un resumen ejecutivo limpio en español, eliminando duplicados pero conservando TODOS los datos, cifras, fechas, tareas y decisiones con sus marcas de tiempo [MM:SS] o [HH:MM:SS].

REGLAS ESTRICTAS DE FORMATO (OBLIGATORIO):
- Incluye exactamente estas 4 secciones numeradas.
- Cada elemento debe ir en un punto separado empezando con "- ".
- No inventes ningún dato que no esté en los tramos recibidos.

1. CONTEXTO GENERAL DE LA REUNIÓN
- Propósito global, participantes principales y conclusión general de toda la reunión.

2. TODAS LAS FECHAS, HORARIOS Y PLAZOS (CONSOLIDADO)
- Lista completa y ordenada cronológicamente en puntos separados ("- ") de todas las fechas, entregas y plazos de la reunión con su minuto [MM:SS]. (Si no hay, indica "- Sin menciones en la reunión.")

3. TODAS LAS TAREAS, PENDIENTES Y RESPONSABLES (CONSOLIDADO)
- Lista completa en puntos separados ("- ") de cada acción, responsable, plazo y minuto [MM:SS]. (Si no hay, indica "- Sin menciones en la reunión.")

4. TODOS LOS DATOS, CIFRAS Y DECISIONES CLAVE (CONSOLIDADO)
- Lista completa en puntos separados ("- ") de montos, porcentajes, indicadores, nombres clave y acuerdos finales de toda la reunión con su minuto [MM:SS].
""".trimIndent()

    suspend fun processAudio(
        context: Context,
        audioFile: File,
        settings: SettingsStore,
        onProgress: (String) -> Unit
    ): String = withContext(Dispatchers.IO) {
        onProgress("Consultando modelos activos en tu cuenta...")
        val activeGroqModels = if (!settings.useOpenAiMode) {
            fetchAvailableGroqModels(settings.groqKey)
        } else {
            emptyList()
        }

        val transcriptionModels = resolveTranscriptionModels(settings.useOpenAiMode, activeGroqModels)
        val summaryCandidates = resolveSummaryCandidates(settings, activeGroqModels)

        val maxChunkDurationSec = if (settings.useOpenAiMode) 0L else GROQ_WHISPER_MAX_CHUNK_SEC
        val chunks = AudioChunker.prepareAudio(
            context = context,
            sourceFile = audioFile,
            maxChunkDurationSec = maxChunkDurationSec,
            onProgress = onProgress
        )

        try {
            val transcriptBuilder = StringBuilder()
            var accumulatedOffsetSec = 0.0

            chunks.forEachIndexed { index, chunk ->
                val partNum = index + 1
                val partMb = chunk.file.length() / (1024.0 * 1024.0)
                val partLabel = if (chunks.size > 1) {
                    String.format("parte %d de %d (%.1f MB)", partNum, chunks.size, partMb)
                } else {
                    String.format("audio comprimido (%.1f MB)", partMb)
                }

                // DOBLE TRUCO WHISPER: alternar modelo inicial en cada parte para sumar
                // los 30 min/hora de whisper-large-v3-turbo + 30 min/hora de whisper-large-v3 (~59 min/h)
                val rotatedWhisperModels = if (transcriptionModels.size > 1) {
                    val shift = index % transcriptionModels.size
                    transcriptionModels.drop(shift) + transcriptionModels.take(shift)
                } else {
                    transcriptionModels
                }

                onProgress("Transcribiendo $partLabel...")

                val offsetToUse = if (chunk.startOffsetSeconds >= 0.0) {
                    chunk.startOffsetSeconds
                } else {
                    accumulatedOffsetSec
                }

                val result = transcribeChunkWithFallback(
                    chunkFile = chunk.file,
                    offsetSec = offsetToUse,
                    settings = settings,
                    models = rotatedWhisperModels,
                    partLabel = partLabel,
                    onProgress = onProgress
                )

                if (transcriptBuilder.isNotEmpty()) {
                    transcriptBuilder.append("\n")
                }
                transcriptBuilder.append(result.timestampedText)
                accumulatedOffsetSec = offsetToUse + result.durationSeconds

                if (index < chunks.lastIndex) {
                    delay(2000L)
                }
            }

            val fullTranscript = transcriptBuilder.toString().trim()
            if (fullTranscript.isBlank()) {
                throw IllegalStateException("No se detectó voz o texto en el audio seleccionado.")
            }

            summarizeFullTranscript(
                transcript = fullTranscript,
                settings = settings,
                candidates = summaryCandidates,
                onProgress = onProgress
            )
        } finally {
            AudioChunker.cleanup(chunks, audioFile)
        }
    }

    private data class TranscriptionPart(
        val timestampedText: String,
        val durationSeconds: Double
    )

    private data class SummaryCandidate(
        val label: String,
        val url: String,
        val apiKey: String,
        val model: String,
        val isOpenAi: Boolean
    )

    private class PayloadTooLargeForModelException(message: String) : Exception(message)

    private class ModelScheduler(val candidates: List<SummaryCandidate>) {
        private val cooldownUntilMs = mutableMapOf<String, Long>()
        private val exhaustedModels = mutableSetOf<String>()
        private var roundRobinCursor = 0

        fun markCooldown(model: String, waitMs: Long) {
            val clamped = waitMs.coerceIn(3_000L, MAX_RATE_LIMIT_WAIT_MS)
            cooldownUntilMs[model] = System.currentTimeMillis() + clamped
        }

        fun markExhausted(model: String) {
            exhaustedModels.add(model)
        }

        fun advanceRotation() {
            if (candidates.isNotEmpty()) {
                roundRobinCursor = (roundRobinCursor + 1) % candidates.size
            }
        }

        fun orderedForNextCall(): List<SummaryCandidate> {
            val active = candidates.filter { it.apiKey.isNotBlank() && it.model !in exhaustedModels }
            if (active.isEmpty()) return emptyList()
            val start = roundRobinCursor % active.size
            return active.drop(start) + active.take(start)
        }

        fun remainingCooldownMs(model: String): Long {
            val until = cooldownUntilMs[model] ?: return 0L
            return (until - System.currentTimeMillis()).coerceAtLeast(0L)
        }

        fun shortestWaitAmongActive(): Long? {
            val active = candidates.filter { it.apiKey.isNotBlank() && it.model !in exhaustedModels }
            if (active.isEmpty()) return null
            return active.minOf { remainingCooldownMs(it.model) }
        }
    }

    private fun fetchAvailableGroqModels(apiKey: String): List<String> {
        val cleanKey = apiKey.trim()
        if (cleanKey.isBlank()) return emptyList()
        val request = Request.Builder()
            .url("https://api.groq.com/openai/v1/models")
            .addHeader("Authorization", "Bearer $cleanKey")
            .get()
            .build()

        return try {
            client.newCall(request).execute().use { response ->
                val body = response.body?.string().orEmpty()
                if (response.code == 401) {
                    throw IllegalStateException("Tu llave de Groq es inválida o fue revocada. Genera una nueva en console.groq.com/keys.")
                }
                if (!response.isSuccessful) return emptyList()
                val data = JSONObject(body).optJSONArray("data") ?: return emptyList()
                val models = mutableListOf<String>()
                for (i in 0 until data.length()) {
                    val item = data.optJSONObject(i) ?: continue
                    val id = item.optString("id", "").trim()
                    val active = item.optBoolean("active", true)
                    if (id.isNotEmpty() && active) {
                        models.add(id)
                    }
                }
                models
            }
        } catch (e: IllegalStateException) {
            throw e
        } catch (_: Exception) {
            emptyList()
        }
    }

    private fun resolveTranscriptionModels(
        useOpenAi: Boolean,
        activeGroqModels: List<String>
    ): List<String> {
        if (useOpenAi) return listOf("whisper-1")

        val discovered = activeGroqModels.filter { it.contains("whisper", ignoreCase = true) }
        if (discovered.isEmpty()) {
            return listOf("whisper-large-v3-turbo", "whisper-large-v3")
        }

        return discovered.sortedBy { id ->
            val lower = id.lowercase()
            when {
                lower == "whisper-large-v3-turbo" -> 0
                lower == "whisper-large-v3" -> 1
                lower.contains("turbo") -> 2
                else -> 3
            }
        }
    }

    private fun resolveSummaryCandidates(
        settings: SettingsStore,
        activeGroqModels: List<String>
    ): List<SummaryCandidate> {
        if (settings.useOpenAiMode) {
            return listOf(
                SummaryCandidate(
                    label = "OpenAI GPT-4o-mini",
                    url = "https://api.openai.com/v1/chat/completions",
                    apiKey = settings.openAiKey.trim(),
                    model = "gpt-4o-mini",
                    isOpenAi = true
                )
            )
        }

        // Excluir modelos de audio, seguridad, TTS o utilidades que no respetan actas estructuradas
        val excludedKeywords = listOf(
            "whisper", "tts", "guard", "safeguard", "orpheus",
            "playai", "embed", "moderation", "rerank", "speech",
            "audio", "compound", "allam", "distil", "tool-use"
        )

        val discoveredChat = activeGroqModels.filter { id ->
            val lower = id.lowercase()
            excludedKeywords.none { lower.contains(it) }
        }

        val orderedIds = if (discoveredChat.isNotEmpty()) {
            discoveredChat.sortedBy { id ->
                val lower = id.lowercase()
                when {
                    lower.contains("gpt-oss-120b") -> 0
                    lower.contains("qwen3.8-27b") -> 1
                    lower.contains("gpt-oss-20b") -> 2
                    lower == "llama-3.3-70b-versatile" -> 3
                    lower.contains("qwen3") || lower.contains("qwen") -> 4
                    lower.contains("llama-4-maverick") -> 5
                    lower.contains("llama-4-scout") -> 6
                    lower.contains("kimi") -> 7
                    lower == "llama-3.1-8b-instant" -> 8
                    else -> 9
                }
            }.take(5)
        } else {
            listOf(
                "openai/gpt-oss-120b",
                "qwen/qwen3.8-27b",
                "openai/gpt-oss-20b"
            )
        }

        return orderedIds.map { modelId ->
            SummaryCandidate(
                label = "Groq ($modelId)",
                url = "https://api.groq.com/openai/v1/chat/completions",
                apiKey = settings.groqKey.trim(),
                model = modelId,
                isOpenAi = false
            )
        }
    }

    private suspend fun transcribeChunkWithFallback(
        chunkFile: File,
        offsetSec: Double,
        settings: SettingsStore,
        models: List<String>,
        partLabel: String,
        onProgress: (String) -> Unit
    ): TranscriptionPart {
        val url = if (settings.useOpenAiMode) {
            "https://api.openai.com/v1/audio/transcriptions"
        } else {
            "https://api.groq.com/openai/v1/audio/transcriptions"
        }
        val apiKey = if (settings.useOpenAiMode) settings.openAiKey.trim() else settings.groqKey.trim()
        val mimeType = guessAudioMime(chunkFile.extension)
        var lastError = "No se encontró ningún modelo de transcripción disponible."

        for ((modelIndex, model) in models.withIndex()) {
            if (modelIndex > 0) {
                onProgress("Cambiando a modelo de audio alternativo ($model)...")
            }

            for (attempt in 1..2) {
                val multipart = MultipartBody.Builder()
                    .setType(MultipartBody.FORM)
                    .addFormDataPart(
                        "file",
                        chunkFile.name,
                        chunkFile.asRequestBody(mimeType.toMediaType())
                    )
                    .addFormDataPart("model", model)
                    .addFormDataPart("response_format", "verbose_json")
                    .addFormDataPart("temperature", "0")
                    .build()

                val request = Request.Builder()
                    .url(url)
                    .addHeader("Authorization", "Bearer $apiKey")
                    .post(multipart)
                    .build()

                var shouldSwitchModel = false
                var retryWaitMs = 0L

                try {
                    client.newCall(request).execute().use { response ->
                        val body = response.body?.string().orEmpty()
                        if (response.isSuccessful) {
                            return parseWhisperVerboseJson(body, offsetSec)
                        }
                        val errMsg = extractApiError(body)
                        lastError = "Error transcribiendo con $model (${response.code}): $errMsg"
                        if (response.code == 401) {
                            throw IllegalStateException("Llave inválida: $errMsg")
                        }
                        if (response.code == 429 || response.code >= 500) {
                            if (isHourlyOrDailyAudioQuotaError(errMsg)) {
                                // Cupo de 30 min/hora agotado en este Whisper -> saltar de inmediato al otro Whisper
                                shouldSwitchModel = true
                            } else if (attempt < 2) {
                                retryWaitMs = parseRetryAfterMs(response.header("retry-after"), errMsg, 5_000L)
                            } else {
                                shouldSwitchModel = true
                            }
                        } else {
                            shouldSwitchModel = true
                        }
                    }
                } catch (e: IllegalStateException) {
                    throw e
                } catch (e: Exception) {
                    lastError = "Error de conexión transcribiendo con $model: ${e.message}"
                    if (attempt < 2) {
                        retryWaitMs = 3_000L
                    }
                }

                if (shouldSwitchModel) {
                    break
                }
                if (retryWaitMs > 0L) {
                    val secs = ((retryWaitMs + 999L) / 1000L).coerceAtLeast(1L)
                    onProgress("Servidor ocupado en $partLabel. Esperando ${secs}s...")
                    delay(retryWaitMs)
                }
            }
        }
        throw IllegalStateException(lastError)
    }

    /**
     * Compacta los segmentos de Whisper cada ~35 segundos o ~420 caracteres.
     * Conserva el 100% de lo hablado y marcas reales [MM:SS], pero ahorra ~35% de tokens.
     */
    private fun parseWhisperVerboseJson(jsonText: String, offsetSec: Double): TranscriptionPart {
        val json = JSONObject(jsonText)
        val segments = json.optJSONArray("segments")
        val sb = StringBuilder()
        var maxEndSec = 0.0

        if (segments != null && segments.length() > 0) {
            var blockStartSec = -1.0
            val blockText = StringBuilder()

            fun flushBlock() {
                if (blockText.isNotEmpty() && blockStartSec >= 0.0) {
                    sb.append("[")
                        .append(formatTimestamp(offsetSec + blockStartSec))
                        .append("] ")
                        .append(blockText.toString().trim())
                        .append("\n")
                    blockText.clear()
                    blockStartSec = -1.0
                }
            }

            for (i in 0 until segments.length()) {
                val seg = segments.getJSONObject(i)
                val start = seg.optDouble("start", 0.0)
                val end = seg.optDouble("end", start)
                val text = seg.optString("text", "").replace(Regex("\\s+"), " ").trim()
                if (end > maxEndSec) maxEndSec = end
                if (text.isEmpty()) continue

                if (blockStartSec < 0.0) {
                    blockStartSec = start
                } else if (start - blockStartSec >= 35.0 || blockText.length + text.length >= 420) {
                    flushBlock()
                    blockStartSec = start
                }

                if (blockText.isNotEmpty()) {
                    blockText.append(" ")
                }
                blockText.append(text)
            }
            flushBlock()
        } else {
            val plain = json.optString("text", "").replace(Regex("\\s+"), " ").trim()
            if (plain.isNotEmpty()) {
                sb.append("[")
                    .append(formatTimestamp(offsetSec))
                    .append("] ")
                    .append(plain)
            }
        }

        val duration = json.optDouble("duration", -1.0).let {
            if (it > 0.0) it else maxEndSec
        }
        return TranscriptionPart(sb.toString().trim(), duration)
    }

    private suspend fun summarizeFullTranscript(
        transcript: String,
        settings: SettingsStore,
        candidates: List<SummaryCandidate>,
        onProgress: (String) -> Unit
    ): String {
        val scheduler = ModelScheduler(candidates)

        if (settings.useOpenAiMode || transcript.length <= MAX_TRANSCRIPT_CHARS_PER_CALL) {
            onProgress("Generando informe detallado con IA...")
            return callWithAdaptiveSplit(
                transcriptSlice = transcript,
                isFullMeeting = true,
                label = "grabación completa",
                scheduler = scheduler,
                onProgress = onProgress
            )
        }

        val parts = splitTranscriptByLength(transcript, MAX_TRANSCRIPT_CHARS_PER_CALL)
        val partSummaries = mutableListOf<Pair<String, String>>()

        parts.forEachIndexed { idx, partText ->
            val partNum = idx + 1
            val timeRange = extractTimeRange(partText)
            val label = "tramo $partNum de ${parts.size}"
            onProgress("Resumiendo $label $timeRange...")

            val partSummary = callWithAdaptiveSplit(
                transcriptSlice = partText,
                isFullMeeting = false,
                label = label,
                scheduler = scheduler,
                onProgress = onProgress
            )

            val header = if (timeRange.isNotEmpty()) {
                "=== TRAMO $partNum DE ${parts.size} ($timeRange) ==="
            } else {
                "=== TRAMO $partNum DE ${parts.size} ==="
            }
            partSummaries.add(header to partSummary)

            // Rotar al siguiente modelo gratuito (cada modelo tiene su propio cupo de 8,000 TPM)
            scheduler.advanceRotation()
            if (idx < parts.lastIndex) {
                delay(2000L)
            }
        }

        // Paso final: consolidar fechas, tareas y cifras clave de toda la reunion arriba del informe
        var masterSummary = ""
        try {
            onProgress("Consolidando datos, fechas y tareas de toda la reunión...")
            val keyPointsDigest = buildDigestForConsolidation(partSummaries)
            if (keyPointsDigest.isNotBlank()) {
                masterSummary = callChatWithScheduler(
                    systemPrompt = CONSOLIDATION_PROMPT,
                    userContent = "Puntos extraídos de todos los tramos de la reunión:\n\n$keyPointsDigest",
                    scheduler = scheduler,
                    requireFiveSections = false,
                    onProgress = onProgress
                )
            }
        } catch (_: Exception) {
            masterSummary = ""
        }

        val finalDoc = StringBuilder()
        if (masterSummary.isNotBlank()) {
            finalDoc.append("=== RESUMEN EJECUTIVO CONSOLIDADO ===\n\n")
            finalDoc.append(masterSummary.trim())
            finalDoc.append("\n\n========================================\n\n")
            finalDoc.append("=== DESARROLLO DETALLADO POR TRAMO ===\n\n")
        }

        partSummaries.forEachIndexed { idx, (header, body) ->
            if (idx > 0) {
                finalDoc.append("\n\n----------------------------------------\n\n")
            }
            finalDoc.append(header).append("\n\n").append(body.trim())
        }

        return finalDoc.toString().trim()
    }

    private suspend fun callWithAdaptiveSplit(
        transcriptSlice: String,
        isFullMeeting: Boolean,
        label: String,
        scheduler: ModelScheduler,
        onProgress: (String) -> Unit
    ): String {
        val prompt = if (isFullMeeting) FULL_SUMMARY_PROMPT else PART_SUMMARY_PROMPT
        val userPrefix = if (isFullMeeting) {
            "Transcripción completa con marcas de tiempo:\n\n"
        } else {
            "Transcripción de $label con marcas de tiempo (OBLIGATORIO: entrega SIEMPRE las 5 secciones numeradas del 1 al 5 en puntos separados):\n\n"
        }

        return try {
            callChatWithScheduler(
                systemPrompt = prompt,
                userContent = userPrefix + transcriptSlice,
                scheduler = scheduler,
                requireFiveSections = true,
                onProgress = onProgress
            )
        } catch (tooLarge: PayloadTooLargeForModelException) {
            if (transcriptSlice.length <= MIN_RECURSIVE_SPLIT_CHARS) {
                throw IllegalStateException(tooLarge.message)
            }
            val halfSize = (transcriptSlice.length / 2).coerceAtLeast(MIN_RECURSIVE_SPLIT_CHARS)
            val subParts = splitTranscriptByLength(transcriptSlice, halfSize)
            if (subParts.size <= 1) {
                throw IllegalStateException(tooLarge.message)
            }
            val sb = StringBuilder()
            subParts.forEachIndexed { subIdx, subText ->
                val subLabel = "$label (subtramo ${subIdx + 1}/${subParts.size})"
                onProgress("Ajustando tamaño de tokens para $subLabel...")
                val subResult = callWithAdaptiveSplit(
                    transcriptSlice = subText,
                    isFullMeeting = false,
                    label = subLabel,
                    scheduler = scheduler,
                    onProgress = onProgress
                )
                if (sb.isNotEmpty()) {
                    sb.append("\n\n")
                }
                val subRange = extractTimeRange(subText)
                if (subRange.isNotEmpty()) {
                    sb.append("--- Subtramo ${subIdx + 1} ($subRange) ---\n\n")
                }
                sb.append(subResult)
                scheduler.advanceRotation()
            }
            sb.toString().trim()
        }
    }

    private suspend fun callChatWithScheduler(
        systemPrompt: String,
        userContent: String,
        scheduler: ModelScheduler,
        requireFiveSections: Boolean,
        onProgress: (String) -> Unit
    ): String {
        val messages = JSONArray().apply {
            put(JSONObject().apply {
                put("role", "system")
                put("content", systemPrompt)
            })
            put(JSONObject().apply {
                put("role", "user")
                put("content", userContent)
            })
        }

        var lastError = "No se encontró ninguna IA disponible para generar el resumen."
        var bestFallbackContent = ""
        var tooLargeCount = 0

        for (cycle in 1..3) {
            val ordered = scheduler.orderedForNextCall()
            if (ordered.isEmpty()) break

            var triedImmediateModel = false

            for (candidate in ordered) {
                val waitMs = scheduler.remainingCooldownMs(candidate.model)
                if (waitMs > 0L) continue

                triedImmediateModel = true
                val payload = buildChatPayload(candidate, messages)

                val request = Request.Builder()
                    .url(candidate.url)
                    .addHeader("Authorization", "Bearer ${candidate.apiKey}")
                    .addHeader("Content-Type", "application/json")
                    .post(payload.toString().toRequestBody("application/json; charset=utf-8".toMediaType()))
                    .build()

                var attemptResult: String? = null

                try {
                    client.newCall(request).execute().use { response ->
                        val body = response.body?.string().orEmpty()
                        if (response.isSuccessful) {
                            val json = JSONObject(body)
                            val choices = json.optJSONArray("choices")
                            val rawContent = choices?.optJSONObject(0)
                                ?.optJSONObject("message")
                                ?.optString("content", "")
                                .orEmpty()
                            val cleaned = cleanModelOutput(rawContent)
                            if (cleaned.isNotEmpty()) {
                                attemptResult = cleaned
                            } else {
                                lastError = "${candidate.label} devolvió una respuesta vacía."
                                scheduler.markCooldown(candidate.model, 10_000L)
                            }
                        } else {
                            val errMsg = extractApiError(body)
                            lastError = "Error en ${candidate.label} (${response.code}): $errMsg"

                            if (response.code == 401) {
                                throw IllegalStateException("Llave inválida: $errMsg")
                            } else if (response.code == 413 || isRequestTooLargeError(errMsg)) {
                                tooLargeCount++
                                scheduler.markCooldown(candidate.model, 10_000L)
                            } else if (response.code == 429) {
                                if (isDailyQuotaError(errMsg)) {
                                    scheduler.markExhausted(candidate.model)
                                } else {
                                    val wait = parseRetryAfterMs(
                                        response.header("retry-after") ?: response.header("x-ratelimit-reset-tokens"),
                                        errMsg,
                                        18_000L
                                    )
                                    scheduler.markCooldown(candidate.model, wait)
                                }
                            } else if (response.code == 403 || response.code == 404) {
                                scheduler.markExhausted(candidate.model)
                            } else {
                                scheduler.markCooldown(candidate.model, 8_000L)
                            }
                        }
                    }
                } catch (e: IllegalStateException) {
                    throw e
                } catch (e: Exception) {
                    lastError = "Error de conexión con ${candidate.label}: ${e.message}"
                    scheduler.markCooldown(candidate.model, 6_000L)
                }

                val validContent = attemptResult
                if (validContent != null) {
                    if (!requireFiveSections || hasCompleteFiveSectionStructure(validContent)) {
                        return validContent
                    }
                    if (validContent.length > bestFallbackContent.length) {
                        bestFallbackContent = validContent
                    }
                    onProgress("Ajustando formato de 5 secciones con otro modelo...")
                    scheduler.markCooldown(candidate.model, 12_000L)
                }
            }

            if (bestFallbackContent.isNotEmpty()) {
                return bestFallbackContent
            }

            if (tooLargeCount >= ordered.size && ordered.isNotEmpty()) {
                throw PayloadTooLargeForModelException(lastError)
            }

            val minWait = scheduler.shortestWaitAmongActive()
            if (minWait == null) {
                break
            }
            if (!triedImmediateModel || minWait > 0L) {
                val waitNow = minWait.coerceIn(3_000L, MAX_RATE_LIMIT_WAIT_MS)
                val secs = ((waitNow + 999L) / 1000L).coerceAtLeast(1L)
                onProgress("Cupo por minuto de Groq lleno. Esperando ${secs}s para continuar...")
                delay(waitNow)
            }
        }

        if (bestFallbackContent.isNotEmpty()) {
            return bestFallbackContent
        }
        if (tooLargeCount > 0) {
            throw PayloadTooLargeForModelException(lastError)
        }
        throw IllegalStateException(lastError)
    }

    /**
     * Configura reasoning_effort de forma segura para los modelos razonadores de Groq:
     * - qwen3* -> "none" (desactiva razonamiento oculto y dedica el 100% de tokens al resumen)
     * - gpt-oss-* -> "low" (evita que gaste los 8,000 TPM pensando y devuelva contenido vacio)
     */
    private fun buildChatPayload(candidate: SummaryCandidate, messages: JSONArray): JSONObject {
        val lowerModel = candidate.model.lowercase()
        return JSONObject().apply {
            put("model", candidate.model)
            put("messages", messages)
            put("temperature", 0.2)
            put("max_completion_tokens", 2200)
            if (!candidate.isOpenAi) {
                when {
                    lowerModel.contains("gpt-oss") -> put("reasoning_effort", "low")
                    lowerModel.contains("qwen3") -> put("reasoning_effort", "none")
                }
            }
        }
    }

    private fun hasCompleteFiveSectionStructure(text: String): Boolean {
        val has1 = Regex("""(?m)^\s*(?:#{1,3}\s*)?(?:\*{1,2})?1\.\s+""").containsMatchIn(text)
        val has2 = Regex("""(?m)^\s*(?:#{1,3}\s*)?(?:\*{1,2})?2\.\s+""").containsMatchIn(text)
        val has3 = Regex("""(?m)^\s*(?:#{1,3}\s*)?(?:\*{1,2})?3\.\s+""").containsMatchIn(text)
        val has4 = Regex("""(?m)^\s*(?:#{1,3}\s*)?(?:\*{1,2})?4\.\s+""").containsMatchIn(text)
        val has5 = Regex("""(?m)^\s*(?:#{1,3}\s*)?(?:\*{1,2})?5\.\s+""").containsMatchIn(text)
        return has1 && has2 && has3 && has4 && has5
    }

    private fun buildDigestForConsolidation(partSummaries: List<Pair<String, String>>): String {
        val fullJoined = StringBuilder()
        partSummaries.forEach { (header, body) ->
            fullJoined.append(header).append("\n").append(body).append("\n\n")
        }
        if (fullJoined.length <= MAX_TRANSCRIPT_CHARS_PER_CALL) {
            return fullJoined.toString().trim()
        }

        val compact = StringBuilder()
        val sectionHeaderRegex = Regex("""^\s*(?:#{1,3}\s*)?(?:\*{1,2})?([1-5])\.\s+""")
        partSummaries.forEach { (header, body) ->
            compact.append(header).append("\n")
            var currentSection = 0
            for (line in body.lines()) {
                val match = sectionHeaderRegex.find(line)
                if (match != null) {
                    currentSection = match.groupValues[1].toIntOrNull() ?: 0
                }
                if (currentSection in setOf(1, 3, 4, 5)) {
                    compact.append(line).append("\n")
                }
            }
            compact.append("\n")
        }
        val result = compact.toString().trim()
        return if (result.length <= MAX_TRANSCRIPT_CHARS_PER_CALL) {
            result
        } else {
            result.take(MAX_TRANSCRIPT_CHARS_PER_CALL)
        }
    }

    private fun cleanModelOutput(raw: String): String {
        val noThink = raw.replace(Regex("""<think>[\s\S]*?</think>""", RegexOption.IGNORE_CASE), "").trim()
        return noThink.lines().joinToString("\n") { line ->
            val trimmed = line.trim()
            val m = Regex("""^(?:#{1,3}\s*)?\*{0,2}([1-5]\.\s+[^*]+?)\*{0,2}$""").matchEntire(trimmed)
            if (m != null) m.groupValues[1].trim() else line
        }.trim()
    }

    private fun extractTimeRange(transcriptPart: String): String {
        val tsRegex = Regex("""\[(\d{2}:\d{2}(?::\d{2})?)]""")
        val matches = tsRegex.findAll(transcriptPart).toList()
        if (matches.isEmpty()) return ""
        val first = matches.first().groupValues[1]
        val last = matches.last().groupValues[1]
        return "[$first - $last]"
    }

    private fun isDailyQuotaError(errMsg: String): Boolean {
        val lower = errMsg.lowercase()
        return lower.contains("tokens per day") ||
            lower.contains("requests per day") ||
            lower.contains("(tpd)") ||
            lower.contains("(rpd)")
    }

    private fun isHourlyOrDailyAudioQuotaError(errMsg: String): Boolean {
        val lower = errMsg.lowercase()
        return isDailyQuotaError(errMsg) ||
            lower.contains("audio seconds per hour") ||
            lower.contains("audio seconds per day") ||
            lower.contains("(ash)") ||
            lower.contains("(asd)")
    }

    private fun isRequestTooLargeError(errMsg: String): Boolean {
        val lower = errMsg.lowercase()
        return lower.contains("request too large") ||
            lower.contains("context length") ||
            lower.contains("maximum context") ||
            lower.contains("reduce the length") ||
            (lower.contains("tokens per minute") && lower.contains("requested") && lower.contains("limit"))
    }

    private fun parseRetryAfterMs(headerVal: String?, errMsg: String, defaultMs: Long): Long {
        val candidates = listOfNotNull(headerVal, errMsg)
        for (src in candidates) {
            val minSec = Regex("""(\d+)m(\d+(?:\.\d+)?)s""").find(src)
            if (minSec != null) {
                val m = minSec.groupValues[1].toLongOrNull() ?: 0L
                val s = minSec.groupValues[2].toDoubleOrNull() ?: 0.0
                return (((m * 60) + s) * 1000.0).toLong().coerceIn(3_000L, MAX_RATE_LIMIT_WAIT_MS) + 1_500L
            }
            val secMatch = Regex("""(?:try again in\s+)?(\d+(?:\.\d+)?)\s*s\b""", RegexOption.IGNORE_CASE).find(src)
            if (secMatch != null) {
                val s = secMatch.groupValues[1].toDoubleOrNull()
                if (s != null && s > 0.0) {
                    return (s * 1000.0).toLong().coerceIn(3_000L, MAX_RATE_LIMIT_WAIT_MS) + 1_500L
                }
            }
            val plainNum = src.trim().toDoubleOrNull()
            if (plainNum != null && plainNum > 0.0) {
                return (plainNum * 1000.0).toLong().coerceIn(3_000L, MAX_RATE_LIMIT_WAIT_MS) + 1_500L
            }
        }
        return defaultMs
    }

    private fun splitTranscriptByLength(transcript: String, maxChars: Int): List<String> {
        val result = mutableListOf<String>()
        val current = StringBuilder()

        for (line in transcript.lines()) {
            if (line.length > maxChars) {
                if (current.isNotEmpty()) {
                    result.add(current.toString().trim())
                    current.clear()
                }
                line.chunked(maxChars).forEach { result.add(it) }
                continue
            }
            if (current.length + line.length + 1 > maxChars && current.isNotEmpty()) {
                result.add(current.toString().trim())
                current.clear()
            }
            if (current.isNotEmpty()) current.append("\n")
            current.append(line)
        }

        if (current.isNotEmpty()) {
            result.add(current.toString().trim())
        }
        return result
    }

    private fun extractApiError(body: String): String {
        return try {
            val obj = JSONObject(body)
            val err = obj.optJSONObject("error")
            err?.optString("message")?.takeIf { it.isNotBlank() } ?: body.take(250)
        } catch (_: Exception) {
            body.take(250)
        }
    }

    private fun guessAudioMime(ext: String): String = when (ext.lowercase()) {
        "m4a", "mp4" -> "audio/mp4"
        "mp3" -> "audio/mpeg"
        "wav" -> "audio/wav"
        "ogg", "opus" -> "audio/ogg"
        "aac" -> "audio/aac"
        "flac" -> "audio/flac"
        "webm" -> "audio/webm"
        else -> "application/octet-stream"
    }

    fun formatTimestamp(totalSeconds: Double): String {
        val secs = totalSeconds.toLong().coerceAtLeast(0L)
        val h = secs / 3600
        val m = (secs % 3600) / 60
        val s = secs % 60
        return if (h > 0) "%02d:%02d:%02d".format(h, m, s) else "%02d:%02d".format(m, s)
    }
}
