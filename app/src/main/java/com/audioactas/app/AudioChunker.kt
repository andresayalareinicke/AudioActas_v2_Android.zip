package com.audioactas.app

import android.content.Context
import android.media.AudioFormat
import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaExtractor
import android.media.MediaFormat
import android.media.MediaMetadataRetriever
import android.media.MediaMuxer
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder

data class AudioChunk(
    val file: File,
    val startOffsetSeconds: Double
)

object AudioChunker {
    // Corte en 20 MB (margen seguro de 5 MB debajo del limite estricto de 25 MB de Groq)
    private const val MAX_CHUNK_BYTES = 20L * 1024L * 1024L

    // 19.5 MB de datos AAC para que el contenedor .m4a final quede estrictamente <= 20 MB
    private const val MAX_AUDIO_MUXER_BYTES = 19_500_000L

    // Compresion de voz estilo app de escritorio: AAC-LC Mono 32 kbps (~240 KB/min, ~14.4 MB/hora)
    private const val TARGET_AAC_BITRATE = 32_000

    // Si el archivo pesa mas de 6 MB o excede la duracion maxima, lo comprimimos antes de subir
    private const val COMPRESS_THRESHOLD_BYTES = 6L * 1024L * 1024L

    private val GROQ_NATIVE_EXTENSIONS = setOf(
        "m4a", "mp3", "mp4", "mpeg", "mpga", "ogg", "wav", "webm", "flac"
    )

    /**
     * Prepara el audio para transcripcion:
     * 1) Si supera 6 MB o la duracion maxima por parte (ej. 29.5 min en Groq Gratis por el tope de
     *    30 min/hora de cada modelo Whisper), comprime localmente a AAC Mono 32 kbps (~14.4 MB/hora).
     * 2) Corta en bloques de hasta 20 MB o hasta maxChunkDurationSec (dividiendo en partes equilibradas
     *    si dura entre 30 y 59 min, para usar solo 2 partes y alternar los dos modelos Whisper).
     */
    fun prepareAudio(
        context: Context,
        sourceFile: File,
        maxChunkDurationSec: Long = 0L,
        onProgress: (String) -> Unit = {}
    ): List<AudioChunk> {
        val ext = sourceFile.extension.lowercase()
        val durationUs = getDurationUs(sourceFile)
        val maxDurationUs = if (maxChunkDurationSec > 0L) {
            maxChunkDurationSec * 1_000_000L
        } else {
            Long.MAX_VALUE
        }

        val exceedsSize = sourceFile.length() > MAX_CHUNK_BYTES
        val exceedsDuration = durationUs > 0L && durationUs > maxDurationUs
        val needsCompression = sourceFile.length() > COMPRESS_THRESHOLD_BYTES ||
            exceedsDuration ||
            ext !in GROQ_NATIVE_EXTENSIONS

        // Audio corto y liviano: se envia directo sin perder tiempo recomprimiendo
        if (!exceedsSize && !exceedsDuration && !needsCompression) {
            return listOf(AudioChunk(file = sourceFile, startOffsetSeconds = 0.0))
        }

        val tempDir = File(context.cacheDir, "audio_chunks_${System.currentTimeMillis()}").apply {
            mkdirs()
        }

        val effectiveChunkDurationUs = computeBalancedChunkDurationUs(durationUs, maxDurationUs)

        // Paso 1: Intentar compresion nativa AAC Mono 32 kbps (funciona con m4a, mp3, wav, ogg, aac, 3gp, mp4)
        val compressedChunks = try {
            transcodeAndSplitToAac(
                sourceFile = sourceFile,
                outDir = tempDir,
                totalDurationUs = durationUs,
                chunkDurationUs = effectiveChunkDurationUs,
                onProgress = onProgress
            )
        } catch (_: Exception) {
            null
        }

        if (!compressedChunks.isNullOrEmpty()) {
            return compressedChunks
        }

        // Paso 2: Si el dispositivo no pudo decodificar el formato, usar corte directo a 20 MB
        if (!exceedsSize && !exceedsDuration && ext in GROQ_NATIVE_EXTENSIONS) {
            tempDir.deleteRecursively()
            return listOf(AudioChunk(file = sourceFile, startOffsetSeconds = 0.0))
        }

        onProgress("Dividiendo audio en partes de hasta 20 MB...")
        return when (ext) {
            "m4a", "mp4", "aac", "3gp", "mov", "mkv" -> {
                try {
                    splitWithMediaMuxerDirect(sourceFile, tempDir, effectiveChunkDurationUs)
                } catch (_: Exception) {
                    splitByRawBytes(sourceFile, tempDir)
                }
            }
            "wav" -> {
                try {
                    splitWav(sourceFile, tempDir, maxChunkDurationSec)
                } catch (_: Exception) {
                    splitByRawBytes(sourceFile, tempDir)
                }
            }
            else -> splitByRawBytes(sourceFile, tempDir)
        }
    }

    private fun computeBalancedChunkDurationUs(totalDurationUs: Long, maxDurationUs: Long): Long {
        if (maxDurationUs == Long.MAX_VALUE) return Long.MAX_VALUE
        if (totalDurationUs <= 0L || totalDurationUs <= maxDurationUs) return maxDurationUs
        // Ejemplo: si dura 58 min y el tope es 29.5 min, corta en 2 mitades exactas de 29 min (solo 2 partes)
        val partsNeeded = ((totalDurationUs + maxDurationUs - 1L) / maxDurationUs).coerceAtLeast(2L)
        return ((totalDurationUs / partsNeeded) + 1_000_000L).coerceAtMost(maxDurationUs)
    }

    /**
     * Comprime cualquier audio soportado por Android a AAC-LC Mono 32 kbps usando MediaCodec.
     * 1 hora de audio queda en ~14.4 MB totales, manteniendo voces nitidas y marcas de tiempo exactas.
     */
    private fun transcodeAndSplitToAac(
        sourceFile: File,
        outDir: File,
        totalDurationUs: Long,
        chunkDurationUs: Long,
        onProgress: (String) -> Unit
    ): List<AudioChunk>? {
        val extractor = MediaExtractor()
        var decoder: MediaCodec? = null
        var encoder: MediaCodec? = null
        var muxer: MediaMuxer? = null

        var audioTrackIndex = -1
        var inputFormat: MediaFormat? = null
        val chunks = mutableListOf<AudioChunk>()

        try {
            extractor.setDataSource(sourceFile.absolutePath)
            for (i in 0 until extractor.trackCount) {
                val fmt = extractor.getTrackFormat(i)
                val mime = fmt.getString(MediaFormat.KEY_MIME) ?: ""
                if (mime.startsWith("audio/")) {
                    audioTrackIndex = i
                    inputFormat = fmt
                    break
                }
            }
            if (audioTrackIndex < 0 || inputFormat == null) return null

            val inMime = inputFormat.getString(MediaFormat.KEY_MIME) ?: return null
            val fallbackSampleRate = if (inputFormat.containsKey(MediaFormat.KEY_SAMPLE_RATE)) {
                inputFormat.getInteger(MediaFormat.KEY_SAMPLE_RATE)
            } else {
                44_100
            }
            val fallbackChannels = if (inputFormat.containsKey(MediaFormat.KEY_CHANNEL_COUNT)) {
                inputFormat.getInteger(MediaFormat.KEY_CHANNEL_COUNT)
            } else {
                1
            }

            extractor.selectTrack(audioTrackIndex)
            decoder = MediaCodec.createDecoderByType(inMime)
            decoder.configure(inputFormat, null, null, 0)
            decoder.start()

            val decInfo = MediaCodec.BufferInfo()
            val encInfo = MediaCodec.BufferInfo()

            var actualSampleRate = fallbackSampleRate
            var actualChannels = fallbackChannels
            var downsampleBy2 = false
            var targetSampleRate = fallbackSampleRate
            var pendingMonoSample: Int? = null
            var totalEncodedSamples = 0L

            var encOutputFormat: MediaFormat? = null
            var muxerTrack = -1
            var partIndex = 0
            var chunkStartUs = 0L
            var samplesInCurrentChunk = 0
            var bytesInCurrentChunk = 0L

            var lastProgressMs = 0L
            onProgress("Comprimiendo audio a formato ligero (32 kbps)...")

            fun startNewChunk(startUs: Long) {
                muxer?.let {
                    if (samplesInCurrentChunk > 0) {
                        it.stop()
                    }
                    it.release()
                }
                val fmt = encOutputFormat ?: return
                val outFile = File(outDir, "part_$partIndex.m4a")
                val newMuxer = MediaMuxer(outFile.absolutePath, MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4)
                muxerTrack = newMuxer.addTrack(fmt)
                newMuxer.start()
                muxer = newMuxer
                chunkStartUs = startUs
                samplesInCurrentChunk = 0
                bytesInCurrentChunk = 0L
                chunks.add(AudioChunk(file = outFile, startOffsetSeconds = startUs / 1_000_000.0))
                partIndex++
            }

            fun ensureEncoderStarted(decodedFormat: MediaFormat): Boolean {
                if (encoder != null) return true
                if (decodedFormat.containsKey(MediaFormat.KEY_PCM_ENCODING)) {
                    val encType = decodedFormat.getInteger(MediaFormat.KEY_PCM_ENCODING)
                    if (encType != AudioFormat.ENCODING_PCM_16BIT) {
                        return false
                    }
                }
                actualSampleRate = if (decodedFormat.containsKey(MediaFormat.KEY_SAMPLE_RATE)) {
                    decodedFormat.getInteger(MediaFormat.KEY_SAMPLE_RATE)
                } else {
                    fallbackSampleRate
                }
                actualChannels = if (decodedFormat.containsKey(MediaFormat.KEY_CHANNEL_COUNT)) {
                    decodedFormat.getInteger(MediaFormat.KEY_CHANNEL_COUNT).coerceAtLeast(1)
                } else {
                    fallbackChannels.coerceAtLeast(1)
                }

                // 48 kHz -> 24 kHz y 44.1 kHz -> 22.05 kHz (frecuencias estandar AAC-LC ideales para 32 kbps)
                downsampleBy2 = actualSampleRate >= 44_100
                targetSampleRate = if (downsampleBy2) actualSampleRate / 2 else actualSampleRate

                val encFmt = MediaFormat.createAudioFormat(
                    MediaFormat.MIMETYPE_AUDIO_AAC,
                    targetSampleRate,
                    1
                ).apply {
                    setInteger(MediaFormat.KEY_AAC_PROFILE, MediaCodecInfo.CodecProfileLevel.AACObjectLC)
                    setInteger(MediaFormat.KEY_BIT_RATE, TARGET_AAC_BITRATE)
                    setInteger(MediaFormat.KEY_MAX_INPUT_SIZE, 16 * 1024)
                }
                val newEnc = MediaCodec.createEncoderByType(MediaFormat.MIMETYPE_AUDIO_AAC)
                newEnc.configure(encFmt, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE)
                newEnc.start()
                encoder = newEnc
                return true
            }

            fun drainEncoder(endOfStream: Boolean) {
                val enc = encoder ?: return
                var emptyTries = 0
                while (true) {
                    val outIdx = enc.dequeueOutputBuffer(encInfo, if (endOfStream) 10_000L else 0L)
                    if (outIdx == MediaCodec.INFO_TRY_AGAIN_LATER) {
                        if (!endOfStream) break
                        emptyTries++
                        if (emptyTries > 250) break
                    } else if (outIdx == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED) {
                        encOutputFormat = enc.outputFormat
                    } else if (outIdx >= 0) {
                        emptyTries = 0
                        val isConfig = (encInfo.flags and MediaCodec.BUFFER_FLAG_CODEC_CONFIG) != 0
                        if (!isConfig && encInfo.size > 0 && encOutputFormat != null) {
                            val outBuf = enc.getOutputBuffer(outIdx)
                            if (outBuf != null) {
                                outBuf.position(encInfo.offset)
                                outBuf.limit(encInfo.offset + encInfo.size)
                                val ptsUs = encInfo.presentationTimeUs.coerceAtLeast(0L)

                                if (muxer == null) {
                                    startNewChunk(ptsUs)
                                } else if (
                                    samplesInCurrentChunk > 0 &&
                                    (bytesInCurrentChunk + encInfo.size >= MAX_AUDIO_MUXER_BYTES ||
                                        ptsUs - chunkStartUs >= chunkDurationUs)
                                ) {
                                    startNewChunk(ptsUs)
                                }

                                encInfo.presentationTimeUs = (ptsUs - chunkStartUs).coerceAtLeast(0L)
                                muxer?.writeSampleData(muxerTrack, outBuf, encInfo)
                                samplesInCurrentChunk++
                                bytesInCurrentChunk += encInfo.size
                            }
                        }
                        enc.releaseOutputBuffer(outIdx, false)
                        if ((encInfo.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0) {
                            break
                        }
                    }
                }
            }

            fun feedPcmToEncoder(pcmBytes: ByteArray, pcmLen: Int) {
                val enc = encoder ?: return
                val frameBytes = 2 * actualChannels
                val frameCount = pcmLen / frameBytes
                if (frameCount <= 0) return

                val outBuf = ByteArray(frameCount * 2)
                var outPos = 0

                for (f in 0 until frameCount) {
                    val base = f * frameBytes
                    val mono = if (actualChannels == 1) {
                        (pcmBytes[base + 1].toInt() shl 8) or (pcmBytes[base].toInt() and 0xFF)
                    } else {
                        val l = (pcmBytes[base + 1].toInt() shl 8) or (pcmBytes[base].toInt() and 0xFF)
                        val r = (pcmBytes[base + 3].toInt() shl 8) or (pcmBytes[base + 2].toInt() and 0xFF)
                        (l + r) / 2
                    }

                    if (downsampleBy2) {
                        val prev = pendingMonoSample
                        if (prev == null) {
                            pendingMonoSample = mono
                        } else {
                            val avg = (prev + mono) / 2
                            pendingMonoSample = null
                            outBuf[outPos++] = (avg and 0xFF).toByte()
                            outBuf[outPos++] = ((avg ushr 8) and 0xFF).toByte()
                        }
                    } else {
                        outBuf[outPos++] = (mono and 0xFF).toByte()
                        outBuf[outPos++] = ((mono ushr 8) and 0xFF).toByte()
                    }
                }

                var offset = 0
                var stallCount = 0
                while (offset < outPos) {
                    val inIdx = enc.dequeueInputBuffer(10_000L)
                    if (inIdx >= 0) {
                        stallCount = 0
                        val inBuf = enc.getInputBuffer(inIdx)
                        if (inBuf != null) {
                            inBuf.clear()
                            val toCopy = minOf(inBuf.remaining(), outPos - offset)
                            inBuf.put(outBuf, offset, toCopy)
                            val ptsUs = (totalEncodedSamples * 1_000_000L) / targetSampleRate
                            enc.queueInputBuffer(inIdx, 0, toCopy, ptsUs, 0)
                            totalEncodedSamples += (toCopy / 2).toLong()
                            offset += toCopy
                        }
                    } else {
                        stallCount++
                        if (stallCount > 400) break
                    }
                    drainEncoder(endOfStream = false)
                }
            }

            var extractorDone = false
            var decoderDone = false
            var pcmScratch = ByteArray(32 * 1024)

            while (!decoderDone) {
                if (!extractorDone) {
                    val inIdx = decoder.dequeueInputBuffer(10_000L)
                    if (inIdx >= 0) {
                        val inBuf = decoder.getInputBuffer(inIdx)
                        if (inBuf != null) {
                            val sampleSize = extractor.readSampleData(inBuf, 0)
                            if (sampleSize < 0) {
                                decoder.queueInputBuffer(
                                    inIdx, 0, 0, 0L, MediaCodec.BUFFER_FLAG_END_OF_STREAM
                                )
                                extractorDone = true
                            } else {
                                val sampleTimeUs = extractor.sampleTime.coerceAtLeast(0L)
                                decoder.queueInputBuffer(inIdx, 0, sampleSize, sampleTimeUs, 0)
                                extractor.advance()

                                val now = System.currentTimeMillis()
                                if (totalDurationUs > 0L && now - lastProgressMs >= 500L) {
                                    lastProgressMs = now
                                    val pct = ((sampleTimeUs * 100L) / totalDurationUs).coerceIn(1L, 99L)
                                    onProgress("Comprimiendo audio ($pct%)...")
                                }
                            }
                        }
                    }
                }

                val outIdx = decoder.dequeueOutputBuffer(decInfo, 10_000L)
                if (outIdx == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED) {
                    if (!ensureEncoderStarted(decoder.outputFormat)) {
                        return null
                    }
                } else if (outIdx >= 0) {
                    if (!ensureEncoderStarted(decoder.outputFormat)) {
                        decoder.releaseOutputBuffer(outIdx, false)
                        return null
                    }
                    if (decInfo.size > 0) {
                        val outBuf = decoder.getOutputBuffer(outIdx)
                        if (outBuf != null) {
                            if (pcmScratch.size < decInfo.size) {
                                pcmScratch = ByteArray(decInfo.size)
                            }
                            outBuf.position(decInfo.offset)
                            outBuf.limit(decInfo.offset + decInfo.size)
                            outBuf.get(pcmScratch, 0, decInfo.size)
                            feedPcmToEncoder(pcmScratch, decInfo.size)
                        }
                    }
                    decoder.releaseOutputBuffer(outIdx, false)
                    if ((decInfo.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0) {
                        decoderDone = true
                    }
                }
            }

            // Senalizar fin de datos al codificador AAC y vaciar los ultimos frames
            encoder?.let { enc ->
                var eosQueued = false
                for (attempt in 1..200) {
                    val inIdx = enc.dequeueInputBuffer(10_000L)
                    if (inIdx >= 0) {
                        val ptsUs = (totalEncodedSamples * 1_000_000L) / targetSampleRate
                        enc.queueInputBuffer(inIdx, 0, 0, ptsUs, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
                        eosQueued = true
                        break
                    }
                    drainEncoder(endOfStream = false)
                }
                if (eosQueued) {
                    drainEncoder(endOfStream = true)
                }
            }
        } finally {
            muxer?.let {
                try {
                    it.stop()
                } catch (_: Exception) {
                }
                try {
                    it.release()
                } catch (_: Exception) {
                }
            }
            encoder?.let {
                try {
                    it.stop()
                } catch (_: Exception) {
                }
                try {
                    it.release()
                } catch (_: Exception) {
                }
            }
            decoder?.let {
                try {
                    it.stop()
                } catch (_: Exception) {
                }
                try {
                    it.release()
                } catch (_: Exception) {
                }
            }
            try {
                extractor.release()
            } catch (_: Exception) {
            }
        }

        val valid = chunks.filter { it.file.exists() && it.file.length() > 1024L }
        return if (valid.isNotEmpty()) valid else null
    }

    private fun splitWithMediaMuxerDirect(
        sourceFile: File,
        outDir: File,
        chunkDurationUs: Long
    ): List<AudioChunk> {
        val extractor = MediaExtractor()
        extractor.setDataSource(sourceFile.absolutePath)

        var audioTrackIndex = -1
        var audioFormat: MediaFormat? = null
        for (i in 0 until extractor.trackCount) {
            val format = extractor.getTrackFormat(i)
            val mime = format.getString(MediaFormat.KEY_MIME) ?: ""
            if (mime.startsWith("audio/")) {
                audioTrackIndex = i
                audioFormat = format
                break
            }
        }
        if (audioTrackIndex < 0 || audioFormat == null) {
            extractor.release()
            return splitByRawBytes(sourceFile, outDir)
        }

        extractor.selectTrack(audioTrackIndex)

        val chunks = mutableListOf<AudioChunk>()
        val buffer = ByteBuffer.allocate(512 * 1024)
        val bufferInfo = MediaCodec.BufferInfo()

        var partIndex = 0
        var chunkStartUs = 0L
        var muxer: MediaMuxer? = null
        var muxerTrack = -1
        var samplesInCurrentChunk = 0
        var bytesInCurrentChunk = 0L

        fun startNewChunk(startUs: Long) {
            muxer?.let {
                if (samplesInCurrentChunk > 0) {
                    it.stop()
                }
                it.release()
            }
            val file = File(outDir, "part_$partIndex.m4a")
            val newMuxer = MediaMuxer(file.absolutePath, MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4)
            muxerTrack = newMuxer.addTrack(audioFormat)
            newMuxer.start()
            muxer = newMuxer
            chunkStartUs = startUs
            samplesInCurrentChunk = 0
            bytesInCurrentChunk = 0L
            chunks.add(AudioChunk(file = file, startOffsetSeconds = startUs / 1_000_000.0))
            partIndex++
        }

        try {
            var initialized = false
            while (true) {
                val sampleSize = extractor.readSampleData(buffer, 0)
                if (sampleSize < 0) break

                val sampleTimeUs = extractor.sampleTime.coerceAtLeast(0L)
                if (!initialized) {
                    startNewChunk(sampleTimeUs)
                    initialized = true
                } else if (
                    samplesInCurrentChunk > 0 &&
                    (bytesInCurrentChunk + sampleSize >= MAX_AUDIO_MUXER_BYTES ||
                        sampleTimeUs - chunkStartUs >= chunkDurationUs)
                ) {
                    startNewChunk(sampleTimeUs)
                }

                bufferInfo.offset = 0
                bufferInfo.size = sampleSize
                bufferInfo.presentationTimeUs = (sampleTimeUs - chunkStartUs).coerceAtLeast(0L)
                bufferInfo.flags = extractor.sampleFlags

                muxer?.writeSampleData(muxerTrack, buffer, bufferInfo)
                samplesInCurrentChunk++
                bytesInCurrentChunk += sampleSize
                extractor.advance()
            }
        } finally {
            muxer?.let {
                try {
                    if (samplesInCurrentChunk > 0) it.stop()
                } catch (_: Exception) {
                }
                it.release()
            }
            extractor.release()
        }

        val valid = chunks.filter { it.file.exists() && it.file.length() > 0 }
        return if (valid.isNotEmpty()) valid else splitByRawBytes(sourceFile, outDir)
    }

    private fun splitWav(
        sourceFile: File,
        outDir: File,
        maxChunkDurationSec: Long
    ): List<AudioChunk> {
        RandomAccessFile(sourceFile, "r").use { raf ->
            if (raf.length() < 44) return listOf(AudioChunk(sourceFile, 0.0))

            val riff = ByteArray(12)
            raf.readFully(riff)
            if (String(riff, 0, 4) != "RIFF" || String(riff, 8, 4) != "WAVE") {
                return splitByRawBytes(sourceFile, outDir)
            }

            var fmtBytes: ByteArray? = null
            var dataOffset = -1L
            var dataSize = 0L

            while (raf.filePointer + 8 <= raf.length()) {
                val idBytes = ByteArray(4)
                raf.readFully(idBytes)
                val chunkId = String(idBytes)
                val sizeBytes = ByteArray(4)
                raf.readFully(sizeBytes)
                val chunkSize = ByteBuffer.wrap(sizeBytes).order(ByteOrder.LITTLE_ENDIAN).int.toLong() and 0xFFFFFFFFL

                if (chunkId == "fmt ") {
                    val buf = ByteArray(chunkSize.toInt())
                    raf.readFully(buf)
                    fmtBytes = buf
                } else if (chunkId == "data") {
                    dataOffset = raf.filePointer
                    dataSize = chunkSize
                    break
                } else {
                    raf.seek(raf.filePointer + chunkSize)
                }
                if (chunkSize % 2L == 1L && raf.filePointer < raf.length()) {
                    raf.seek(raf.filePointer + 1)
                }
            }

            if (fmtBytes == null || fmtBytes.size < 16 || dataOffset < 0 || dataSize <= 0) {
                return splitByRawBytes(sourceFile, outDir)
            }

            val fmtBuf = ByteBuffer.wrap(fmtBytes).order(ByteOrder.LITTLE_ENDIAN)
            val audioFormat = fmtBuf.getShort(0)
            val channels = fmtBuf.getShort(2)
            val sampleRate = fmtBuf.getInt(4)
            val byteRate = fmtBuf.getInt(8)
            val blockAlign = fmtBuf.getShort(12).toInt().coerceAtLeast(1)
            val bitsPerSample = fmtBuf.getShort(14)

            val bySizeLimit = ((MAX_CHUNK_BYTES - 44) / blockAlign) * blockAlign
            val byDurLimit = if (maxChunkDurationSec > 0L && byteRate > 0) {
                ((maxChunkDurationSec * byteRate.toLong()) / blockAlign) * blockAlign
            } else {
                Long.MAX_VALUE
            }
            val maxDataBytes = minOf(bySizeLimit, byDurLimit).coerceAtLeast(blockAlign.toLong())

            val chunks = mutableListOf<AudioChunk>()
            val buffer = ByteArray(64 * 1024)

            raf.seek(dataOffset)
            var remaining = dataSize
            var totalRead = 0L
            var partIndex = 0

            while (remaining > 0) {
                val bytesForChunk = minOf(remaining, maxDataBytes)
                val outFile = File(outDir, "part_$partIndex.wav")
                val startOffsetSec = if (byteRate > 0) totalRead.toDouble() / byteRate else 0.0

                FileOutputStream(outFile).use { out ->
                    out.write(
                        buildWavHeader(
                            dataSize = bytesForChunk.toInt(),
                            audioFormat = audioFormat,
                            channels = channels,
                            sampleRate = sampleRate,
                            byteRate = byteRate,
                            blockAlign = blockAlign.toShort(),
                            bitsPerSample = bitsPerSample
                        )
                    )
                    var left = bytesForChunk
                    while (left > 0) {
                        val toRead = minOf(buffer.size.toLong(), left).toInt()
                        val read = raf.read(buffer, 0, toRead)
                        if (read <= 0) break
                        out.write(buffer, 0, read)
                        left -= read
                        remaining -= read
                        totalRead += read
                    }
                }
                chunks.add(AudioChunk(outFile, startOffsetSec))
                partIndex++
            }
            return chunks
        }
    }

    private fun buildWavHeader(
        dataSize: Int,
        audioFormat: Short,
        channels: Short,
        sampleRate: Int,
        byteRate: Int,
        blockAlign: Short,
        bitsPerSample: Short
    ): ByteArray {
        val header = ByteBuffer.allocate(44).order(ByteOrder.LITTLE_ENDIAN)
        header.put("RIFF".toByteArray(Charsets.US_ASCII))
        header.putInt(dataSize + 36)
        header.put("WAVE".toByteArray(Charsets.US_ASCII))
        header.put("fmt ".toByteArray(Charsets.US_ASCII))
        header.putInt(16)
        header.putShort(audioFormat)
        header.putShort(channels)
        header.putInt(sampleRate)
        header.putInt(byteRate)
        header.putShort(blockAlign)
        header.putShort(bitsPerSample)
        header.put("data".toByteArray(Charsets.US_ASCII))
        header.putInt(dataSize)
        return header.array()
    }

    private fun splitByRawBytes(sourceFile: File, outDir: File): List<AudioChunk> {
        val chunks = mutableListOf<AudioChunk>()
        val ext = sourceFile.extension.ifBlank { "mp3" }
        val buffer = ByteArray(64 * 1024)
        var partIndex = 0

        FileInputStream(sourceFile).use { input ->
            while (true) {
                val outFile = File(outDir, "part_$partIndex.$ext")
                var written = 0L
                FileOutputStream(outFile).use { out ->
                    while (written < MAX_CHUNK_BYTES) {
                        val toRead = minOf(buffer.size.toLong(), MAX_CHUNK_BYTES - written).toInt()
                        val read = input.read(buffer, 0, toRead)
                        if (read <= 0) break
                        out.write(buffer, 0, read)
                        written += read
                    }
                }
                if (written == 0L) {
                    outFile.delete()
                    break
                }
                chunks.add(
                    AudioChunk(
                        file = outFile,
                        startOffsetSeconds = if (partIndex == 0) 0.0 else -1.0
                    )
                )
                partIndex++
            }
        }
        return chunks
    }

    private fun getDurationUs(file: File): Long {
        val retriever = MediaMetadataRetriever()
        return try {
            retriever.setDataSource(file.absolutePath)
            val ms = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION)
                ?.toLongOrNull() ?: 0L
            ms * 1000L
        } catch (_: Exception) {
            0L
        } finally {
            try {
                retriever.release()
            } catch (_: Exception) {
            }
        }
    }

    fun cleanup(chunks: List<AudioChunk>, originalFile: File) {
        val dirs = mutableSetOf<File>()
        chunks.map { it.file }.filter { it.absolutePath != originalFile.absolutePath }.forEach { file ->
            file.parentFile?.let { dirs.add(it) }
            file.delete()
        }
        dirs.filter { it.name.startsWith("audio_chunks_") }.forEach { it.deleteRecursively() }
    }
}
