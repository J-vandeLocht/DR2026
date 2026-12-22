// NOTE: use the same plugin declaration style as the generated project
// (alias(libs.plugins.*) from gradle/libs.versions.toml). Mixing it with
// kotlin("android") / id("...") string forms can double-apply the Kotlin
// plugin -> "Cannot add extension with name 'kotlin'".
plugins {
    alias(libs.plugins.android.application)
    alias(libs.plugins.kotlin.android)
}

android {
    namespace = "com.example.drretina"
    compileSdk = 35

    defaultConfig {
        applicationId = "com.example.drretina"
        minSdk = 24
        targetSdk = 35
        versionCode = 1
        versionName = "1.0"
    }

    buildTypes {
        release {
            isMinifyEnabled = true
            isShrinkResources = true
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro"
            )
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions {
        jvmTarget = "17"
    }
}

dependencies {
    implementation("androidx.activity:activity-ktx:1.9.3")
    // UI only (no Compose): AppCompat + Material components for the toolbar/button/cards
    implementation("androidx.appcompat:appcompat:1.7.0")
    implementation("com.google.android.material:material:1.12.0")
    // ONNX Runtime for Android (loads the .onnx models exported by preproc_experiments.export_mobile)
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.20.0")
    // Official OpenCV Android AAR (classes + native libs per ABI incl. x86_64 emulators):
    // resize / color conversion / connected components / CLAHE. 4.14.0 = latest 4.x on
    // Maven Central; built with a recent NDK (the 4.5.3 quickbirdstudios AAR crashes on
    // API 34+ emulators: "cannot locate symbol __lttf2").
    implementation("org.opencv:opencv:4.14.0")
}
