package com.example.drretina

import android.content.Context

enum class ModelOption {
    TWO_STAGE,
    EARLY_ROI;

    companion object {
        private const val PREFERENCES = "dr_retina_model"
        private const val KEY_OPTION = "option"

        fun fromIndex(index: Int): ModelOption =
            values().getOrElse(index) { TWO_STAGE }

        fun load(context: Context): ModelOption {
            val index = context.getSharedPreferences(PREFERENCES, Context.MODE_PRIVATE)
                .getInt(KEY_OPTION, TWO_STAGE.ordinal)
            return fromIndex(index)
        }

        fun save(context: Context, option: ModelOption) {
            context.getSharedPreferences(PREFERENCES, Context.MODE_PRIVATE)
                .edit()
                .putInt(KEY_OPTION, option.ordinal)
                .apply()
        }
    }
}
