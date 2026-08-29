package org.example.utils

import java.io.File

/**
 * Locations of the sample data shipped with the repository.
 *
 * Paths are resolved relative to the process working directory, which is the
 * `codec-kotlin` project directory when running through Gradle or from the IDE.
 * Set `PHD_DATA_DIR` / `PHD_ANALYSIS_DIR` to point somewhere else.
 */
object Paths {

    /** Sample images, matrices and experiment outputs of the Kotlin project. */
    val dataDir: String = resolve("PHD_DATA_DIR", "data", "codec-kotlin/data", "../codec-kotlin/data")

    /** Root of the sibling Python analysis project. */
    val analysisDir: String =
        resolve("PHD_ANALYSIS_DIR", "../analysis-python", "analysis-python")

    /** 16-bit IR captures converted for the codec experiments. */
    val irCapturesDir: String get() = "$analysisDir/16bit_converted"

    /** Per-image codec workspaces, each holding the source frame and its object labels. */
    val codecWorkspacesDir: String get() = "$analysisDir/codec"

    /** Path of [relative] inside [dataDir]. */
    fun data(relative: String): String = "$dataDir/$relative"

    /** Path of [relative] inside [analysisDir]. */
    fun python(relative: String): String = "$analysisDir/$relative"

    private fun resolve(envVar: String, vararg candidates: String): String =
        System.getenv(envVar) ?: candidates.firstOrNull { File(it).isDirectory } ?: candidates.first()
}
