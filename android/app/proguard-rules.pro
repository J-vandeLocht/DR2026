# ONNX Runtime — keep all native interface classes and enums
-keep class ai.onnxruntime.** { *; }
-keepclassmembers class ai.onnxruntime.** { *; }
-dontwarn ai.onnxruntime.**

# OpenCV — keep native interface classes
-keep class org.opencv.** { *; }
-keepclassmembers class org.opencv.** { *; }
-dontwarn org.opencv.**

# Kotlin coroutines (used by androidx.activity)
-keepclassmembers class kotlinx.coroutines.** { *; }
-dontwarn kotlinx.coroutines.**

# Keep data classes used for CSV serialization
-keep class com.example.drretina.EllipseParams { *; }
-keep class com.example.drretina.SegPrediction { *; }
-keep class com.example.drretina.ClsPrediction { *; }
-keep class com.example.drretina.NormalizedCrop { *; }
-keep class com.example.drretina.PixelCrop { *; }
-keep class com.example.drretina.PredictionSet { *; }

# Keep VideoError sealed class hierarchy
-keep class com.example.drretina.VideoError { *; }
-keep class com.example.drretina.VideoError$* { *; }

# Keep native method signatures
-keepclasseswithmembernames class * {
    native <methods>;
}

# Keep enum values
-keepclassmembers enum * {
    public static **[] values();
    public static ** valueOf(java.lang.String);
}

# Keep Parcelable implementations
-keep class * implements android.os.Parcelable {
    public static final android.os.Parcelable$Creator *;
}
