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
        val chunks = AudioChunker.splitIfNeeded(
