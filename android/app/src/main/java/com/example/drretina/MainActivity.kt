package com.example.drretina

import android.content.Intent
import android.os.Bundle
import androidx.appcompat.app.AppCompatActivity
import androidx.appcompat.widget.Toolbar
import com.google.android.material.button.MaterialButton

/**
 * Menu screen. Two pages:
 *   [Single frame] -> FrameActivity  (pick a photo, seg + lens crop + cls once)
 *   [Single video] -> VideoActivity  (whole mp4, seg once per second, replayable)
 */
class MainActivity : AppCompatActivity() {

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)
        setSupportActionBar(findViewById<Toolbar>(R.id.toolbar))

        findViewById<MaterialButton>(R.id.btnFrame).setOnClickListener {
            startActivity(Intent(this, FrameActivity::class.java))
        }
        findViewById<MaterialButton>(R.id.btnVideo).setOnClickListener {
            startActivity(Intent(this, VideoActivity::class.java))
        }
    }
}
