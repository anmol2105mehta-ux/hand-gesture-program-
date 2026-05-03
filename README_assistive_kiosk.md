# Assistive Gesture Kiosk (Prototype)

This prototype is a gesture-controlled kiosk interface for users with limited mobility.

## Features
- Full-screen high-contrast interface.
- Large communication output for quick expression.
- Gesture navigation with one hand:
  - `1` open finger: move up
  - `2` open fingers: move down
  - `3` open fingers (hold ~1 second): select
  - `4` open fingers: return to home
- Two practical panels:
  - Yes/No communicator + basic needs
  - Needs/help board

## Run
From the project folder:

```powershell
python assistive_kiosk.py
```

## Notes
- Webcam access is required.
- Press `Esc` to leave full-screen mode.
- Lighting and camera placement strongly affect gesture reliability.
