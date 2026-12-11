// Top-level build file: plugin versions live in gradle/libs.versions.toml.
// `apply false` here + alias(...) in app/build.gradle.kts is the consistent pair —
// do NOT mix with kotlin("android") / id("...") string forms in the module.
plugins {
    alias(libs.plugins.android.application) apply false
    alias(libs.plugins.kotlin.android) apply false
}
