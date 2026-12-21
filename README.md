# AudioActas v2 (App Android)

Aplicación moderna y minimalista para Android: selecciona un audio o video `.mp4`, lo divide automáticamente en fragmentos menores a 16 MB conservando los minutos exactos, lo transcribe y resume usando únicamente **Groq gratis** (1 sola llave, con rotación automática entre `llama-3.3-70b-versatile` y `llama-3.1-8b-instant`) y permite descargar el informe completo como `.txt` desde la barra superior.

## Cómo compilar el APK gratis en GitHub (3 minutos)

1. Crea un repositorio nuevo en GitHub (por ejemplo `AudioActas-v2`).
2. Descomprime `AudioActas_v2_Android.zip` y sube todo el contenido a la raíz del repositorio.
3. Si GitHub omite la carpeta `.github`, crea el archivo `.github/workflows/build-apk.yml` desde **Add file > Create new file** pegando el contenido del archivo del ZIP.
4. Entra a la pestaña **Actions**, espera a que **Compilar AudioActas APK** termine en verde y descarga **AudioActas-APK** desde **Artifacts**.
5. Descomprime e instala `AudioActas.apk` en tu Android, abre **Ajustes** (engranaje) y pega tu llave gratuita de Groq.
