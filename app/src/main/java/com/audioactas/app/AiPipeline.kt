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

    // Limite seguro por peticion para respetar tokens por minuto en el plan gratuito de Groq
    private const val MAX_TRANSCRIPT_CHARS_PER_CALL = 14_000

    private val client = OkHttpClient.Builder()
        .connectTimeout(60, TimeUnit.SECONDS)
        .writeTimeout(180, TimeUnit.SECONDS)
        .readTimeout(240, TimeUnit.SECONDS)
        .build()

    private val SUMMARY_PROMPT = """
Actúa como un analista experto en documentación y toma de actas. A continuación recibirás la transcripción completa de una grabación de audio con marcas de tiempo reales en formato [MM:SS] o [HH:MM:SS].

Genera un informe exhaustivo y muy detallado en español. NO hagas un resumen corto ni omitas información relevante, cifras, nombres, acuerdos o matices importantes.

Organiza la respuesta estrictamente con esta estructura:

1. CONTEXTO GENERAL
   - Propósito de la grabación, participantes mencionados (si se identifican) y visión global completa del contenido.

2. DESARROLLO CRONOLÓGICO DETALLADO POR TEMA (CON MINUTO EXACTO)
   - Divide toda la grabación en bloques temáticos en orden cronológico.
   - Cada vez que inicie un tema nuevo o cambie la conversación, indica el minuto exacto de inicio y fin en formato [MM:SS - MM:SS] (o [HH:MM:SS - HH:MM:SS] si supera la hora) seguido del título del tema.
   - Ejemplo de encabezado:
     [00:01 - 09:45] Tema: Definición del presupuesto y proveedores
   - Debajo de cada bloque, redacta el resumen COMPLETO y detallado de todo lo conversado sobre ese tema: argumentos, explicaciones, problemas planteados, ejemplos, cifras, nombres, dudas y conclusiones a las que llegaron antes de pasar al siguiente tema.
   - Continúa bloque por bloque hasta cubrir el 100% de la grabación sin dejar huecos de tiempo relevantes.

3. FECHAS, HORARIOS Y PLAZOS MENCIONADOS
   - Lista exacta de todas las fechas, días, horas, entregas o vencimientos mencionados en el audio, indicando a qué corresponden y en qué minuto se mencionaron. (Si no hay, indícalo explícitamente).

4. TAREAS, PENDIENTES Y RESPONSABLES
   - Lista de cada acción o compromiso acordado con:
     * Qué se debe hacer exactamente.
     * Quién es responsable (si se menciona).
     * Fecha límite o prioridad (si se menciona).
     * Minuto donde se acordó.

5. DATOS, CIFRAS Y DECISIONES CLAVE
   - Números, montos, porcentajes, nombres de herramientas, archivos, contactos o acuerdos finales que no se deben perder.
""".trimIndent()

    private val PART_SUMMARY_PROMPT = """
Actúa como un analista experto en toma de actas. Recibirás un fragmento de la transcripción de una grabación larga con marcas de tiempo reales [MM:SS] o [HH:MM:SS].

Redacta en español un resumen exhaustivo y cronológico de ESTE fragmento sin omitir cifras, nombres, fechas ni acuerdos:
- Bloques temáticos con minuto exacto [MM:SS - MM:SS] y desarrollo completo de todo lo conversado.
- Fechas, horarios y plazos mencionados en este tramo (con minuto).
- Tareas, pendientes y responsables acordados en este tramo (con minuto).
- Datos, cifras y decisiones clave de este tramo.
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

        onProgress("Preparando audio y verificando tamaño...")
        val chunks = AudioChunker.splitIfNeeded(context, audioFile)

        try {
            val transcriptBuilder = StringBuilder()
            var accumulatedOffsetSec = 0.0

            chunks.forEachIndexed { index, chunk ->
                val partNum = index + 1
                val partLabel = if (chunks.size > 1) "parte $partNum de ${chunks.size}" else "audio"
                onProgress("Transcribiendo $partLabel con marcas de tiempo...")

                val offsetToUse = if (chunk.startOffsetSeconds >= 0.0) {
                    chunk.startOffsetSeconds
                } else {
                    accumulatedOffsetSec
                }

                val result = transcribeChunkWithFallback(
                    chunkFile = chunk.file,
                    offsetSec = offsetToUse,
                    settings = settings,
                    models = transcriptionModels,
                    partLabel = partLabel,
                    onProgress = onProgress
                )

                if (transcriptBuilder.isNotEmpty()) {
                    transcriptBuilder.append("\n")
                }
                transcriptBuilder.append(result.timestampedText)
                accumulatedOffsetSec = offsetToUse + result.durationSeconds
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
        val model: String
    )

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
                    model = "gpt-4o-mini"
                )
            )
        }

        val excludedKeywords = listOf(
            "whisper", "tts", "guard", "safeguard", "orpheus",
            "playai", "embed", "moderation", "rerank", "speech", "audio"
        )

        val discoveredChat = activeGroqModels.filter { id ->
            val lower = id.lowercase()
            excludedKeywords.none { lower.contains(it) }
        }

        val orderedIds = if (discoveredChat.isNotEmpty()) {
            discoveredChat.sortedBy { id ->
                val lower = id.lowercase()
                when {
                    lower == "llama-3.3-70b-versatile" -> 0
                    lower.contains("llama-4-maverick") -> 1
                    lower.contains("llama-4-scout") -> 2
                    lower.contains("gpt-oss-120b") -> 3
                    lower.contains("qwen3-32b") || lower.contains("qwen") -> 4
                    lower.contains("kimi") -> 5
                    lower.contains("gpt-oss-20b") -> 6
                    lower == "llama-3.1-8b-instant" -> 7
                    lower.contains("70b") -> 8
                    lower.contains("llama") -> 9
                    else -> 10
                }
            }.take(6)
        } else {
            listOf(
                "llama-3.3-70b-versatile",
                "llama-3.1-8b-instant",
                "meta-llama/llama-4-scout-17b-16e-instruct",
                "openai/gpt-oss-20b"
            )
        }

        return orderedIds.map { modelId ->
            SummaryCandidate(
                label = "Groq ($modelId)",
                url = "https://api.groq.com/openai/v1/chat/completions",
                apiKey = settings.groqKey.trim(),
                model = modelId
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
                onProgress("Probando modelo alternativo de audio ($model)...")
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
                var shouldRetryDelay = false

                try {
                    client.newCall(request).execute().use { response ->
                        val body = response.body?.string().orEmpty()
                        if (response.isSuccessful) {
                            return parseWhisperVerboseJson(body, offsetSec)
                        }
                        lastError = "Error transcribiendo con $model (${response.code}): ${extractApiError(body)}"
                        if (response.code == 401) {
                            throw IllegalStateException("Llave inválida: ${extractApiError(body)}")
                        }
                        if (response.code == 429 || response.code >= 500) {
                            if (attempt < 2) {
                                shouldRetryDelay = true
                            }
                        } else {
                            // 400 / 403 / 404: probar el siguiente modelo disponible
                            shouldSwitchModel = true
                        }
                    }
                } catch (e: IllegalStateException) {
                    throw e
                } catch (e: Exception) {
                    lastError = "Error de conexión transcribiendo con $model: ${e.message}"
                    if (attempt < 2) {
                        delay(2500L)
                    }
                }

                if (shouldSwitchModel) {
                    break
                }
                if (shouldRetryDelay) {
                    onProgress("Servidor ocupado en $partLabel. Reintentando...")
                    delay(3500L)
                }
            }
        }
        throw IllegalStateException(lastError)
    }

    private fun parseWhisperVerboseJson(jsonText: String, offsetSec: Double): TranscriptionPart {
        val json = JSONObject(jsonText)
        val segments = json.optJSONArray("segments")
        val sb = StringBuilder()
        var maxEndSec = 0.0

        if (segments != null && segments.length() > 0) {
            for (i in 0 until segments.length()) {
                val seg = segments.getJSONObject(i)
                val start = seg.optDouble("start", 0.0)
                val end = seg.optDouble("end", start)
                val text = seg.optString("text", "").trim()
                if (end > maxEndSec) maxEndSec = end
                if (text.isNotEmpty()) {
                    sb.append("[")
                        .append(formatTimestamp(offsetSec + start))
                        .append("] ")
                        .append(text)
                        .append("\n")
                }
            }
        } else {
            val plain = json.optString("text", "").trim()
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
        if (settings.useOpenAiMode || transcript.length <= MAX_TRANSCRIPT_CHARS_PER_CALL) {
            onProgress("Generando resumen detallado con IA...")
            return callChatWithFallback(
                systemPrompt = SUMMARY_PROMPT,
                userContent = "Transcripción completa con marcas de tiempo:\n\n$transcript",
                candidates = candidates,
                onProgress = onProgress
            )
        }

        val parts = splitTranscriptByLength(transcript, MAX_TRANSCRIPT_CHARS_PER_CALL)
        val combined = StringBuilder()
        parts.forEachIndexed { idx, partText ->
            val partNum = idx + 1
            onProgress("Resumiendo tramo $partNum de ${parts.size} con IA...")
            val partSummary = callChatWithFallback(
                systemPrompt = PART_SUMMARY_PROMPT,
                userContent = "Tramo $partNum de ${parts.size} de la transcripción:\n\n$partText",
                candidates = candidates,
                onProgress = onProgress
            )
            if (combined.isNotEmpty()) {
                combined.append("\n\n----------------------------------------\n\n")
            }
            combined.append("=== PARTE $partNum DE ${parts.size} ===\n\n")
            combined.append(partSummary)

            if (idx < parts.lastIndex) {
                delay(4000L)
            }
        }
        return combined.toString().trim()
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

    private suspend fun callChatWithFallback(
        systemPrompt: String,
        userContent: String,
        candidates: List<SummaryCandidate>,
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

        for ((index, candidate) in candidates.withIndex()) {
            if (candidate.apiKey.isBlank()) continue

            if (index > 0) {
                onProgress("Cambiando a ${candidate.label}...")
                delay(1500L)
            }

            val payload = JSONObject().apply {
                put("model", candidate.model)
                put("messages", messages)
                put("temperature", 0.2)
            }

            val request = Request.Builder()
                .url(candidate.url)
                .addHeader("Authorization", "Bearer ${candidate.apiKey}")
                .addHeader("Content-Type", "application/json")
                .post(payload.toString().toRequestBody("application/json; charset=utf-8".toMediaType()))
                .build()

            try {
                client.newCall(request).execute().use { response ->
                    val body = response.body?.string().orEmpty()
                    if (response.isSuccessful) {
                        val json = JSONObject(body)
                        val choices = json.optJSONArray("choices")
                        val content = choices?.optJSONObject(0)
                            ?.optJSONObject("message")
                            ?.optString("content", "")
                            ?.trim()
                            .orEmpty()
                        if (content.isNotEmpty()) {
                            return content
                        }
                        lastError = "${candidate.label} devolvió una respuesta vacía."
                    } else {
                        lastError = "Error en ${candidate.label} (${response.code}): ${extractApiError(body)}"
                        if (response.code == 401) {
                            throw IllegalStateException("Llave inválida: ${extractApiError(body)}")
                        }
                    }
                }
            } catch (e: IllegalStateException) {
                throw e
            } catch (e: Exception) {
                lastError = "Error de conexión con ${candidate.label}: ${e.message}"
            }
        }

        throw IllegalStateException(lastError)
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
