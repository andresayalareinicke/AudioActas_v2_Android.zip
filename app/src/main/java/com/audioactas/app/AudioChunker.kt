package com.audioactas.app

import android.content.Context
import android.media.MediaCodec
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
    // 16 MB deja un margen seguro de 9 MB por debajo del límite estricto de 25 MB (Groq / OpenAI)
    private const val MAX_CHUNK_BYTES = 16L * 1024L * 1024L

    fun splitIfNeeded(context: Context, sourceFile: File): List<AudioChunk> {
        if (sourceFile.length() <= MAX_CHUNK_BYTES) {
            return listOf(AudioChunk(file = sourceFile, startOffsetSeconds = 0.0))
        }

        val tempDir = File(context.cacheDir, "audio_chunks_${System.currentTimeMillis()}").apply {
            mkdirs()
        }

        return when (sourceFile.extension.lowercase()) {
            "m4a", "mp4", "aac", "3gp" -> {
                try {
                    splitWithMediaMuxer(sourceFile, tempDir)
                } catch (_: Exception) {
                    splitByRawBytes(sourceFile, tempDir)
                }
            }
            "wav" -> {
                try {
                    splitWav(sourceFile, tempDir)
                } catch (_: Exception) {
                    splitByRawBytes(sourceFile, tempDir)
                }
            }
            else -> splitByRawBytes(sourceFile, tempDir)
        }
    }

    private fun splitWithMediaMuxer(sourceFile: File, outDir: File): List<AudioChunk> {
        val totalDurationUs = getDurationUs(sourceFile)
        if (totalDurationUs <= 0L) {
            return splitByRawBytes(sourceFile, outDir)
        }

        val numParts = ((sourceFile.length() + MAX_CHUNK_BYTES - 1) / MAX_CHUNK_BYTES)
            .toInt()
            .coerceAtLeast(2)
        val chunkDurationUs = (totalDurationUs / numParts).coerceAtLeast(60_000_000L)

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
            chunks.add(AudioChunk(file = file, startOffsetSeconds = startUs / 1_000_000.0))
            partIndex++
        }

        try {
            startNewChunk(0L)
            while (true) {
                val sampleSize = extractor.readSampleData(buffer, 0)
                if (sampleSize < 0) break

                val sampleTimeUs = extractor.sampleTime
                if (sampleTimeUs - chunkStartUs >= chunkDurationUs && samplesInCurrentChunk > 0) {
                    startNewChunk(sampleTimeUs)
                }

                bufferInfo.offset = 0
                bufferInfo.size = sampleSize
                bufferInfo.presentationTimeUs = (sampleTimeUs - chunkStartUs).coerceAtLeast(0L)
                bufferInfo.flags = extractor.sampleFlags

                muxer?.writeSampleData(muxerTrack, buffer, bufferInfo)
                samplesInCurrentChunk++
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

        return chunks.filter { it.file.exists() && it.file.length() > 0 }
    }

    private fun splitWav(sourceFile: File, outDir: File): List<AudioChunk> {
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

            val maxDataBytes = ((MAX_CHUNK_BYTES - 44) / blockAlign) * blockAlign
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
