package com.audioactas.app

import android.content.Context

class SettingsStore(context: Context) {
    private val prefs = context.getSharedPreferences("audioactas_prefs", Context.MODE_PRIVATE)

    var useOpenAiMode: Boolean
        get() = prefs.getBoolean("use_openai_mode", false)
        set(value) = prefs.edit().putBoolean("use_openai_mode", value).apply()

    var groqKey: String
        get() = prefs.getString("groq_key", "")?.trim().orEmpty()
        set(value) = prefs.edit().putString("groq_key", value.trim()).apply()

    var openAiKey: String
        get() = prefs.getString("openai_key", "")?.trim().orEmpty()
        set(value) = prefs.edit().putString("openai_key", value.trim()).apply()

    fun isConfigured(): Boolean {
        return if (useOpenAiMode) {
            openAiKey.isNotBlank()
        } else {
            groqKey.isNotBlank()
        }
    }
}
