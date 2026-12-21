package com.audioactas.app

import android.content.ClipboardManager
import android.content.Context
import android.content.Intent
import android.content.res.ColorStateList
import android.graphics.Typeface
import android.net.Uri
import android.os.Bundle
import android.provider.OpenableColumns
import android.text.Spannable
import android.text.SpannableStringBuilder
import android.text.style.ForegroundColorSpan
import android.text.style.RelativeSizeSpan
import android.text.style.StyleSpan
import android.view.View
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import androidx.lifecycle.lifecycleScope
import com.audioactas.app.databinding.ActivityMainBinding
import com.audioactas.app.databinding.SheetSettingsBinding
import com.google.android.material.bottomsheet.BottomSheetDialog
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileOutputStream
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

class MainActivity : AppCompatActivity() {

    private lateinit var binding: ActivityMainBinding
    private lateinit var settings: SettingsStore

    private var currentSummary: String = ""
    private var currentAudioBaseName: String = "audio"

    private val pickAudioLauncher = registerForActivityResult(
        ActivityResultContracts.OpenDocument()
    ) { uri: Uri? ->
        if (uri != null) {
            handleSelectedAudio(uri)
        }
    }

    private val createTxtLauncher = registerForActivityResult(
        ActivityResultContracts.CreateDocument("text/plain")
    ) { uri: Uri? ->
        if (uri != null && currentSummary.isNotBlank()) {
            saveSummaryToUri(uri, currentSummary)
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)

        settings = SettingsStore(this)
        updateDownloadButtonState()

        binding.btnDownloadTxt.setOnClickListener {
            if (currentSummary.isNotBlank()) {
                val stamp = SimpleDateFormat("yyyy-MM-dd_HH-mm", Locale.getDefault()).format(Date())
                val safeName = currentAudioBaseName.replace(Regex("[^a-zA-Z0-9._-]"), "_")
                createTxtLauncher.launch("Resumen_${safeName}_${stamp}.txt")
            }
        }

        binding.btnSettings.setOnClickListener {
            showSettingsSheet()
        }

        binding.btnSelectAudio.setOnClickListener {
            if (!settings.isConfigured()) {
                Toast.makeText(
                    this,
                    "Primero pega tu llave gratuita de Groq en Ajustes.",
                    Toast.LENGTH_LONG
                ).show()
                showSettingsSheet()
                return@setOnClickListener
            }
            pickAudioLauncher.launch(arrayOf("audio/*", "video/mp4", "application/ogg"))
        }
    }

    private fun handleSelectedAudio(uri: Uri) {
        setBusy(true, "Copiando archivo seleccionado...")
        currentSummary = ""
        updateDownloadButtonState()

        lifecycleScope.launch {
            var tempInputFile: File? = null
            try {
                val (copiedFile, displayName) = copyUriToCache(uri)
                tempInputFile = copiedFile
                currentAudioBaseName = displayName.substringBeforeLast(".").ifBlank { "audio" }

                val sizeMb = copiedFile.length() / (1024.0 * 1024.0)
                val infoLabel = String.format(Locale.getDefault(), "%s (%.1f MB)", displayName, sizeMb)
                binding.tvFileInfo.text = infoLabel
                binding.fileInfoBar.visibility = View.VISIBLE
                binding.fileInfoDivider.visibility = View.VISIBLE
                binding.tvReadyBadge.visibility = View.GONE

                setBusy(true, "Analizando $infoLabel...")

                val summary = AiPipeline.processAudio(
                    context = this@MainActivity,
                    audioFile = copiedFile,
                    settings = settings,
                    onProgress = { status ->
                        runOnUiThread {
                            binding.tvStatus.text = status
                        }
                    }
                )

                currentSummary = summary
                binding.emptyStateContainer.visibility = View.GONE
                binding.scrollSummary.visibility = View.VISIBLE
                binding.tvReadyBadge.visibility = View.VISIBLE
                binding.tvSummary.text = formatSummaryForDisplay(summary)
                binding.scrollSummary.scrollTo(0, 0)
                updateDownloadButtonState()
                setBusy(false)
                Toast.makeText(
                    this@MainActivity,
                    "Resumen listo. Toca \"Descargar .txt\" arriba para guardarlo.",
                    Toast.LENGTH_SHORT
                ).show()
            } catch (e: Exception) {
                setBusy(false)
                binding.emptyStateContainer.visibility = View.GONE
                binding.scrollSummary.visibility = View.VISIBLE
                binding.tvReadyBadge.visibility = View.GONE
                binding.tvSummary.text = "Ocurrió un error al procesar el audio:\n\n${e.message}"
                Toast.makeText(this@MainActivity, "Error: ${e.message}", Toast.LENGTH_LONG).show()
            } finally {
                tempInputFile?.delete()
            }
        }
    }

    /**
     * Aplica formato visual limpio en pantalla (titulos en color de marca, marcas de tiempo
     * destacadas y negritas reales) sin alterar el texto plano que se exporta a .txt.
     */
    private fun formatSummaryForDisplay(rawText: String): CharSequence {
        val primaryColor = ContextCompat.getColor(this, R.color.brand_primary)
        val emeraldColor = ContextCompat.getColor(this, R.color.accent_emerald)
        val headingRegex = Regex("""^(\d+\.\s+[A-ZÁÉÍÓÚÑ0-9 ,()/:-]+|===.+===|#{1,3}\s+.+)$""")
        val timestampRegex = Regex("""\[\d{2}:\d{2}(?::\d{2})?(?:\s*-\s*\d{2}:\d{2}(?::\d{2})?)?]""")
        val boldRegex = Regex("""\*\*(.+?)\*\*""")

        val ssb = SpannableStringBuilder()
        val lines = rawText.lines()

        lines.forEachIndexed { lineIndex, originalLine ->
            val cleanHeading = originalLine.trimStart('#').trim()
            val isHeading = headingRegex.matches(originalLine.trim())

            val lineStart = ssb.length
            val lineSource = if (originalLine.trim().startsWith("#")) cleanHeading else originalLine

            var lastIdx = 0
            val boldRanges = mutableListOf<Pair<Int, Int>>()
            for (match in boldRegex.findAll(lineSource)) {
                ssb.append(lineSource.substring(lastIdx, match.range.first))
                val boldStart = ssb.length
                ssb.append(match.groupValues[1])
                val boldEnd = ssb.length
                boldRanges.add(boldStart to boldEnd)
                lastIdx = match.range.last + 1
            }
            ssb.append(lineSource.substring(lastIdx))
            val lineEnd = ssb.length

            if (isHeading && lineEnd > lineStart) {
                ssb.setSpan(StyleSpan(Typeface.BOLD), lineStart, lineEnd, Spannable.SPAN_EXCLUSIVE_EXCLUSIVE)
                ssb.setSpan(RelativeSizeSpan(1.08f), lineStart, lineEnd, Spannable.SPAN_EXCLUSIVE_EXCLUSIVE)
                ssb.setSpan(ForegroundColorSpan(primaryColor), lineStart, lineEnd, Spannable.SPAN_EXCLUSIVE_EXCLUSIVE)
            } else {
                for ((bStart, bEnd) in boldRanges) {
                    ssb.setSpan(StyleSpan(Typeface.BOLD), bStart, bEnd, Spannable.SPAN_EXCLUSIVE_EXCLUSIVE)
                }
            }

            val renderedLine = ssb.substring(lineStart, lineEnd)
            for (ts in timestampRegex.findAll(renderedLine)) {
                val tsStart = lineStart + ts.range.first
                val tsEnd = lineStart + ts.range.last + 1
                ssb.setSpan(StyleSpan(Typeface.BOLD), tsStart, tsEnd, Spannable.SPAN_EXCLUSIVE_EXCLUSIVE)
                ssb.setSpan(ForegroundColorSpan(emeraldColor), tsStart, tsEnd, Spannable.SPAN_EXCLUSIVE_EXCLUSIVE)
            }

            if (lineIndex < lines.lastIndex) {
                ssb.append("\n")
            }
        }
        return ssb
    }

    private suspend fun copyUriToCache(uri: Uri): Pair<File, String> = withContext(Dispatchers.IO) {
        val displayName = queryDisplayName(uri) ?: "grabacion.m4a"
        val ext = displayName.substringAfterLast(".", "m4a").lowercase(Locale.US)
        val outFile = File(cacheDir, "input_audio_${System.currentTimeMillis()}.$ext")

        contentResolver.openInputStream(uri)?.use { input ->
            FileOutputStream(outFile).use { output ->
                input.copyTo(output, bufferSize = 64 * 1024)
            }
        } ?: throw IllegalStateException("No se pudo leer el archivo de audio seleccionado.")

        Pair(outFile, displayName)
    }

    private fun queryDisplayName(uri: Uri): String? {
        contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { cursor ->
            if (cursor.moveToFirst()) {
                val idx = cursor.getColumnIndex(OpenableColumns.DISPLAY_NAME)
                if (idx >= 0) return cursor.getString(idx)
            }
        }
        return null
    }

    private fun saveSummaryToUri(uri: Uri, text: String) {
        lifecycleScope.launch(Dispatchers.IO) {
            try {
                contentResolver.openOutputStream(uri)?.use { out ->
                    out.write(text.toByteArray(Charsets.UTF_8))
                } ?: throw IllegalStateException("No se pudo abrir el destino para guardar.")
                withContext(Dispatchers.Main) {
                    Toast.makeText(this@MainActivity, "Resumen guardado en .txt", Toast.LENGTH_SHORT).show()
                }
            } catch (e: Exception) {
                withContext(Dispatchers.Main) {
                    Toast.makeText(this@MainActivity, "No se pudo guardar: ${e.message}", Toast.LENGTH_LONG).show()
                }
            }
        }
    }

    private fun setBusy(busy: Boolean, message: String = "") {
        binding.btnSelectAudio.isEnabled = !busy
        binding.btnSelectAudio.alpha = if (busy) 0.72f else 1.0f
        binding.statusContainer.visibility = if (busy) View.VISIBLE else View.GONE
        if (message.isNotEmpty()) {
            binding.tvStatus.text = message
        }
    }

    private fun updateDownloadButtonState() {
        val enabled = currentSummary.isNotBlank()
        binding.btnDownloadTxt.isEnabled = enabled
        if (enabled) {
            val emerald = ContextCompat.getColor(this, R.color.accent_emerald_bright)
            binding.btnDownloadTxt.backgroundTintList = ColorStateList.valueOf(emerald)
            binding.btnDownloadTxt.strokeWidth = 0
            binding.btnDownloadTxt.alpha = 1.0f
        } else {
            val glass = ContextCompat.getColor(this, R.color.glass_fill)
            binding.btnDownloadTxt.backgroundTintList = ColorStateList.valueOf(glass)
            binding.btnDownloadTxt.strokeWidth = (1 * resources.displayMetrics.density).toInt()
            binding.btnDownloadTxt.alpha = 0.55f
        }
    }

    private fun showSettingsSheet() {
        val sheet = BottomSheetDialog(this)
        val sheetBinding = SheetSettingsBinding.inflate(layoutInflater)
        sheet.setContentView(sheetBinding.root)

        sheetBinding.etGroqKey.setText(settings.groqKey)
        sheetBinding.etOpenAiKey.setText(settings.openAiKey)

        fun updateSections(useOpenAi: Boolean) {
            sheetBinding.sectionFree.visibility = if (useOpenAi) View.GONE else View.VISIBLE
            sheetBinding.sectionOpenAi.visibility = if (useOpenAi) View.VISIBLE else View.GONE
        }

        if (settings.useOpenAiMode) {
            sheetBinding.toggleMode.check(R.id.btnModeOpenAi)
        } else {
            sheetBinding.toggleMode.check(R.id.btnModeGroq)
        }
        updateSections(settings.useOpenAiMode)

        sheetBinding.toggleMode.addOnButtonCheckedListener { _, checkedId, isChecked ->
            if (isChecked) {
                updateSections(checkedId == R.id.btnModeOpenAi)
            }
        }

        sheetBinding.btnOpenGroq.setOnClickListener {
            startActivity(Intent(Intent.ACTION_VIEW, Uri.parse("https://console.groq.com/keys")))
        }

        sheetBinding.btnPasteGroq.setOnClickListener {
            val cm = getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager
            val clipText = cm.primaryClip?.getItemAt(0)?.text?.toString()?.trim().orEmpty()
            if (clipText.isNotEmpty()) {
                sheetBinding.etGroqKey.setText(clipText)
                Toast.makeText(this, "Llave pegada.", Toast.LENGTH_SHORT).show()
            } else {
                Toast.makeText(this, "El portapapeles está vacío.", Toast.LENGTH_SHORT).show()
            }
        }

        sheetBinding.btnCancelSettings.setOnClickListener {
            sheet.dismiss()
        }

        sheetBinding.btnSaveSettings.setOnClickListener {
            settings.useOpenAiMode = sheetBinding.toggleMode.checkedButtonId == R.id.btnModeOpenAi
            settings.groqKey = sheetBinding.etGroqKey.text?.toString().orEmpty()
            settings.openAiKey = sheetBinding.etOpenAiKey.text?.toString().orEmpty()
            Toast.makeText(this, "Configuración guardada.", Toast.LENGTH_SHORT).show()
            sheet.dismiss()
        }

        sheet.show()
    }
}
