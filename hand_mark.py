import os
import threading
import time
import urllib.request
import tkinter as tk
from collections import Counter, deque
from tkinter import messagebox, ttk
import winsound

import cv2
import mediapipe as mp
import numpy as np
from PIL import Image, ImageTk
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Camera and gesture tuning
CAM_INDEX = 0
CAM_W = 640
CAM_H = 360
UI_DELAY_MS = 25
SELECTION_HOLD_SEC = 0.0
COOLDOWN_SEC = 1.0
SELECT_COOLDOWN_SEC = 1.0
SMOOTH_ALPHA = 0.35
HISTORY_LEN = 3
DETECT_EVERY_N_FRAMES = 2
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
MODEL_PATH = "hand_landmarker.task"
CARD_RADIUS = 18


def clamp(value, lo, hi):
    return max(lo, min(hi, value))


def ensure_model():
    if not os.path.exists(MODEL_PATH):
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)


class AssistiveKioskApp:
    """
    Gesture-controlled kiosk UI designed for limited mobility use cases.

    Hand mapping:
    - 1 open finger  -> move focus up
    - 2 open fingers -> move focus down
    - 3 open fingers -> select focused tile (hold)
    - 4 open fingers -> go back to Home screen
    """

    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Assistive Gesture Kiosk")
        self.root.configure(bg="#090B11")
        self.root.attributes("-fullscreen", True)
        self.root.bind("<Escape>", self._on_escape)
        self.root.bind("<Up>", lambda _e: self._move_focus(-1))
        self.root.bind("<Down>", lambda _e: self._move_focus(1))
        self.root.bind("<Return>", lambda _e: self._perform_selection())

        self.cap = None
        self.running = False
        self.video_ts_ms = 0
        self.frame_idx = 0
        self.last_hand_landmarks = None

        ensure_model()
        base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            num_hands=1,
            min_hand_detection_confidence=0.6,
            min_hand_presence_confidence=0.6,
            min_tracking_confidence=0.6,
            running_mode=vision.RunningMode.VIDEO,
        )
        self.landmarker = vision.HandLandmarker.create_from_options(options)

        self.prev_center = None
        self.last_gesture = 0
        self.last_action_time = 0.0
        self.cooldown_until = 0.0
        self.hold_started_at = None
        self.gesture_history = deque(maxlen=HISTORY_LEN)

        self.last_message = "Ready.\nUse hand gestures to navigate."
        self.action_log = deque(maxlen=10)

        self.active_screen = "home"
        self.focus_idx = 0

        self.home_actions = [
            "Yes / No Communicator",
            "Needs & Help Board",
            "Exit App",
        ]
        self.comm_actions = [
            "YES",
            "NO",
            "Pain",
            "Water",
            "Bathroom",
            "Back",
        ]
        self.help_actions = [
            "Call Caregiver",
            "Need Medicine",
            "Adjust Position",
            "Emergency Help",
            "Back",
        ]

        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        self.start()

    def _play_tone(self, kind: str):
        """
        Non-blocking sound feedback for accessibility.
        """
        def _worker():
            try:
                if kind == "nav":
                    winsound.Beep(740, 90)
                elif kind == "word":
                    winsound.Beep(880, 110)
                elif kind == "major":
                    winsound.Beep(620, 100)
                    winsound.Beep(880, 140)
                else:
                    winsound.MessageBeep(winsound.MB_OK)
            except Exception:
                pass

        threading.Thread(target=_worker, daemon=True).start()

    def _draw_rounded_rect(self, canvas, x1, y1, x2, y2, radius, fill, outline=None, width=1):
        points = [
            x1 + radius, y1,
            x2 - radius, y1,
            x2, y1,
            x2, y1 + radius,
            x2, y2 - radius,
            x2, y2,
            x2 - radius, y2,
            x1 + radius, y2,
            x1, y2,
            x1, y2 - radius,
            x1, y1 + radius,
            x1, y1,
        ]
        return canvas.create_polygon(
            points,
            smooth=True,
            fill=fill,
            outline=outline if outline else fill,
            width=width,
        )

    def _create_rounded_button(self, parent, text, bg, fg, command):
        btn = tk.Canvas(parent, width=140, height=42, bg=parent["bg"], highlightthickness=0, bd=0)
        self._draw_rounded_rect(btn, 2, 2, 138, 40, 14, fill=bg)
        btn.create_text(70, 21, text=text, fill=fg, font=("Segoe UI", 10, "bold"))
        btn.bind("<Button-1>", lambda _e: command())
        btn.bind("<Enter>", lambda _e: btn.config(cursor="hand2"))
        return btn

    def _build_ui(self):
        top = tk.Frame(self.root, bg="#090B11")
        top.pack(fill="x", padx=20, pady=(16, 8))

        self.lbl_title = tk.Label(
            top,
            text="Assistive Gesture Kiosk",
            bg="#090B11",
            fg="#EAF2FF",
            font=("Segoe UI", 24, "bold"),
        )
        self.lbl_title.pack(side="left")

        self.lbl_status = tk.Label(
            top,
            text="Gesture: -",
            bg="#090B11",
            fg="#95A2BD",
            font=("Segoe UI", 14),
        )
        self.lbl_status.pack(side="right")

        hint = tk.Label(
            self.root,
            text="1 finger: Up | 2 fingers: Down | 3 fingers: Select | 4 fingers: Home | Esc: Exit fullscreen",
            bg="#090B11",
            fg="#7585A5",
            font=("Segoe UI", 11),
        )
        hint.pack(fill="x", padx=20, pady=(0, 10))

        body = tk.Frame(self.root, bg="#090B11")
        body.pack(fill="both", expand=True, padx=20, pady=10)

        self.left_col = tk.Frame(body, bg="#101522", width=360, highlightthickness=0)
        self.left_col.pack(side="left", fill="y", padx=(0, 12))
        self.left_col.pack_propagate(False)

        self.lbl_screen = tk.Label(
            self.left_col,
            text="Home",
            bg="#101522",
            fg="#DCE8FF",
            font=("Segoe UI", 16, "bold"),
        )
        self.lbl_screen.pack(anchor="w", padx=14, pady=(12, 8))

        self.options_frame = tk.Frame(self.left_col, bg="#101522")
        self.options_frame.pack(fill="both", expand=True, padx=10, pady=(0, 8))

        self.hold_var = tk.DoubleVar(value=0.0)
        tk.Label(
            self.left_col,
            text="Selection Progress",
            bg="#101522",
            fg="#9BB2DD",
            font=("Segoe UI", 10),
        ).pack(anchor="w", padx=12, pady=(4, 3))
        self.hold_bar = ttk.Progressbar(
            self.left_col,
            orient="horizontal",
            mode="determinate",
            maximum=100,
            variable=self.hold_var,
        )
        self.hold_bar.pack(fill="x", padx=12, pady=(0, 10))

        right_col = tk.Frame(body, bg="#101522", highlightthickness=0)
        right_col.pack(side="right", fill="both", expand=True)

        self.message_wrap = tk.Canvas(right_col, bg="#101522", highlightthickness=0, bd=0)
        self.message_wrap.pack(fill="both", expand=True, padx=12, pady=(12, 8))
        self.message_box = tk.Label(
            self.message_wrap,
            text=self.last_message,
            bg="#19233A",
            fg="#F7FBFF",
            justify="left",
            anchor="nw",
            font=("Segoe UI", 28, "bold"),
            padx=24,
            pady=20,
        )
        self.message_wrap.bind("<Configure>", self._on_message_wrap_resize)

        controls = tk.Frame(right_col, bg="#11192A")
        controls.pack(fill="x", padx=12, pady=(0, 8))

        self._create_rounded_button(
            controls,
            "Repeat Message",
            "#2B4C9E",
            "#E8F0FF",
            lambda: self._set_message(self.last_message),
        ).pack(side="left", padx=(10, 6), pady=8)

        self._create_rounded_button(
            controls,
            "Clear History",
            "#5C3B83",
            "#F3E8FF",
            self._clear_history,
        ).pack(side="left", pady=8)

        tk.Label(
            controls,
            text="Recent Actions",
            bg="#11192A",
            fg="#9BB2DD",
            font=("Segoe UI", 10),
        ).pack(side="left", padx=(20, 8))

        self.log_list = tk.Listbox(
            controls,
            height=4,
            width=60,
            bg="#0C1220",
            fg="#DCE6FF",
            highlightthickness=0,
            bd=0,
            activestyle="none",
            font=("Consolas", 10),
        )
        self.log_list.pack(side="left", padx=(0, 10), pady=8)

        self.preview_label = tk.Label(
            right_col,
            bg="#000000",
            highlightthickness=1,
            highlightbackground="#4A6BC7",
            bd=0,
        )
        self.preview_label.pack(anchor="se", padx=14, pady=(0, 12))

        self.option_widgets = []
        self._render_options()
        self._append_log("System ready")

    def _active_actions(self):
        if self.active_screen == "home":
            return self.home_actions
        if self.active_screen == "comm":
            return self.comm_actions
        return self.help_actions

    def _on_message_wrap_resize(self, event):
        self.message_wrap.delete("all")
        w, h = event.width, event.height
        margin = 4
        self._draw_rounded_rect(
            self.message_wrap,
            margin,
            margin,
            w - margin,
            h - margin,
            radius=24,
            fill="#19233A",
            outline="#324A80",
            width=2,
        )
        self.message_wrap.create_window(
            margin + 8,
            margin + 8,
            window=self.message_box,
            anchor="nw",
            width=max(w - 24, 100),
            height=max(h - 24, 80),
        )

    def _render_options(self):
        for w in self.option_widgets:
            w.destroy()
        self.option_widgets.clear()

        actions = self._active_actions()
        self.focus_idx = clamp(self.focus_idx, 0, len(actions) - 1)

        screen_label = {
            "home": "Home",
            "comm": "Yes / No Communicator",
            "help": "Needs & Help Board",
        }[self.active_screen]
        self.lbl_screen.config(text=screen_label)

        for i, label in enumerate(actions):
            selected = i == self.focus_idx
            bg = "#416CFF" if selected else "#1E2940"
            outline = "#7FA5FF" if selected else "#2E3F64"
            fg = "#FFFFFF" if selected else "#D8E5FF"
            item = tk.Canvas(self.options_frame, height=54, bg="#101522", highlightthickness=0, bd=0)
            self._draw_rounded_rect(item, 2, 2, 344, 52, CARD_RADIUS, fill=bg, outline=outline, width=2)
            item.create_text(22, 28, text=label, anchor="w", fill=fg, font=("Segoe UI", 13, "bold"))
            item.bind("<Enter>", lambda _e, c=item: c.config(cursor="hand2"))
            self.option_widgets.append(item)
            item.pack(fill="x", pady=6)

    def _append_log(self, text):
        stamp = time.strftime("%H:%M:%S")
        entry = f"[{stamp}] {text}"
        self.action_log.appendleft(entry)
        self.log_list.delete(0, tk.END)
        for item in self.action_log:
            self.log_list.insert(tk.END, item)

    def _clear_history(self):
        self.action_log.clear()
        self.log_list.delete(0, tk.END)
        self._append_log("History cleared")

    def _set_message(self, text: str):
        self.last_message = text
        self.message_box.config(text=text)
        self._append_log(f"Message: {text}")

    def _set_screen(self, screen_name: str):
        self.active_screen = screen_name
        self.focus_idx = 0
        self._render_options()
        self._append_log(f"Screen: {screen_name}")
        self._play_tone("major")

    def _perform_selection(self):
        action = self._active_actions()[self.focus_idx]
        self._append_log(f"Select: {action}")

        if self.active_screen == "home":
            if action == "Yes / No Communicator":
                self._set_screen("comm")
                self._set_message("Communicator ready.\nChoose YES, NO, or a quick need.")
            elif action == "Needs & Help Board":
                self._set_screen("help")
                self._set_message("Needs board ready.\nSelect any request.")
            elif action == "Exit App":
                self.on_close()
            return

        if action == "Back":
            self._set_screen("home")
            self._set_message("Returned to Home.")
            return

        self._set_message(action)
        if self.active_screen == "comm":
            self._play_tone("word")

    def _move_focus(self, delta):
        actions = self._active_actions()
        self.focus_idx = clamp(self.focus_idx + delta, 0, len(actions) - 1)
        self._render_options()
        self._append_log(f"Focus: {self._active_actions()[self.focus_idx]}")
        self._play_tone("nav")

    @staticmethod
    def _count_open_fingers(hand_landmarks):
        open_count = 0
        if hand_landmarks[8].y < hand_landmarks[6].y:
            open_count += 1
        if hand_landmarks[12].y < hand_landmarks[10].y:
            open_count += 1
        if hand_landmarks[16].y < hand_landmarks[14].y:
            open_count += 1
        if hand_landmarks[20].y < hand_landmarks[18].y:
            open_count += 1
        return open_count

    def _gesture_label(self, count):
        return {
            1: "UP",
            2: "DOWN",
            3: "SELECT",
            4: "HOME",
        }.get(count, "NONE")

    def _apply_gesture(self, open_count):
        now = time.time()
        self.gesture_history.append(open_count)
        stable_count = Counter(self.gesture_history).most_common(1)[0][0] if self.gesture_history else 0
        self.lbl_status.config(text=f"Gesture: {self._gesture_label(stable_count)}")

        if now < self.cooldown_until:
            return

        if stable_count == 1:
            self._move_focus(-1)
            self.last_action_time = now
            self.cooldown_until = now + COOLDOWN_SEC
            self.hold_started_at = None
            self.hold_var.set(0.0)
            return

        if stable_count == 2:
            self._move_focus(1)
            self.last_action_time = now
            self.cooldown_until = now + COOLDOWN_SEC
            self.hold_started_at = None
            self.hold_var.set(0.0)
            return

        if stable_count == 4:
            if self.active_screen != "home":
                self._set_screen("home")
                self._set_message("Returned to Home.")
            self.last_action_time = now
            self.cooldown_until = now + COOLDOWN_SEC
            self.hold_started_at = None
            self.hold_var.set(0.0)
            return

        if stable_count == 3:
            # Instant select (no hold).
            self._perform_selection()
            self.last_action_time = now
            self.cooldown_until = now + SELECT_COOLDOWN_SEC
            self.hold_started_at = None
            self.hold_var.set(0.0)
            return

        self.hold_started_at = None
        self.hold_var.set(0.0)

    def start(self):
        if self.running:
            return
        self.cap = cv2.VideoCapture(CAM_INDEX)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_W)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if not self.cap.isOpened():
            messagebox.showerror("Camera Error", "Could not access webcam.")
            return

        self.running = True
        self._tick()

    def stop(self):
        self.running = False
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def _update_preview(self, frame_bgr):
        small = cv2.resize(frame_bgr, (300, 170), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        image = ImageTk.PhotoImage(Image.fromarray(rgb))
        self.preview_label.imgtk = image
        self.preview_label.config(image=image)

    def _tick(self):
        if not self.running or self.cap is None:
            return

        ok, frame = self.cap.read()
        if not ok:
            self.root.after(UI_DELAY_MS, self._tick)
            return

        frame = cv2.flip(frame, 1)
        self.frame_idx += 1

        if self.frame_idx % DETECT_EVERY_N_FRAMES == 0:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            self.video_ts_ms += 33
            result = self.landmarker.detect_for_video(mp_img, self.video_ts_ms)
            self.last_hand_landmarks = result.hand_landmarks[0] if result.hand_landmarks else None

        open_count = 0
        if self.last_hand_landmarks is not None:
            hand = self.last_hand_landmarks
            open_count = self._count_open_fingers(hand)

            h, w, _ = frame.shape
            cx = int(hand[9].x * w)
            cy = int(hand[9].y * h)
            if self.prev_center is None:
                self.prev_center = np.array([cx, cy], dtype=np.float32)
            else:
                now_center = np.array([cx, cy], dtype=np.float32)
                self.prev_center = (1.0 - SMOOTH_ALPHA) * self.prev_center + SMOOTH_ALPHA * now_center

            cv2.circle(frame, (int(self.prev_center[0]), int(self.prev_center[1])), 8, (255, 180, 0), 2)
            cv2.putText(
                frame,
                f"Open fingers: {open_count}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (50, 240, 50),
                2,
                cv2.LINE_AA,
            )
        else:
            self.lbl_status.config(text="Gesture: NONE")
            self.hold_started_at = None
            self.hold_var.set(0.0)
            self.gesture_history.clear()

        self._apply_gesture(open_count)
        self.last_gesture = open_count
        self._update_preview(frame)
        self.root.after(UI_DELAY_MS, self._tick)

    def _on_escape(self, _event):
        self.root.attributes("-fullscreen", False)

    def on_close(self):
        self.stop()
        if self.landmarker is not None:
            self.landmarker.close()
        self.root.destroy()


def main():
    root = tk.Tk()
    AssistiveKioskApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
