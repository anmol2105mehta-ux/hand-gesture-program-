import os
import time
import math
import urllib.request
import tkinter as tk
from tkinter import ttk, messagebox

import cv2
import mediapipe as mp
import numpy as np
from PIL import Image, ImageTk
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# =========================
# Config
# =========================
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
MODEL_PATH = "hand_landmarker.task"

CAM_INDEX = 0
CAM_W = 640
CAM_H = 360
PROC_W = 256
PROC_H = 144

WINDOW_W = 1260
WINDOW_H = 760
PREVIEW_W = 220
PREVIEW_H = 124

BOARD_W = 1500
BOARD_H = 950
VIEW_W = 980
VIEW_H = 620

UI_DELAY_MS = 10
SMOOTH_ALPHA = 0.25
MODE_HOLD_FRAMES = 4

BASE_BLOCK_SIZE = 64
MIN_BLOCK_SIZE = 36
MAX_BLOCK_SIZE = 150
SELECT_RADIUS = 70
CREATE_STEP_COOLDOWN = 5

# Gesture thresholds
PINCH_CREATE_RATIO = 0.33
PINCH_RELEASE_RATIO = 0.44

THREE_FINGER_CLUSTER_RATIO = 0.42
THREE_FINGER_RELEASE_RATIO = 0.52

# 5-finger close-but-not-fist (for MOVE3D)
FIVE_CLOSE_MIN = 0.55
FIVE_CLOSE_MAX = 1.10
FIST_MAX = 0.45


def ensure_model():
    if not os.path.exists(MODEL_PATH):
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)


def p2_dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


class BlockWorkspaceApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Gesture Block Workspace")
        self.root.geometry(f"{WINDOW_W}x{WINDOW_H}")
        self.root.configure(bg="#101216")

        self.cap = None
        self.running = False
        self.landmarker = None
        self.video_ts_ms = 0

        self.last_mode = "IDLE"
        self.stable_mode = "IDLE"
        self.mode_count = 0

        self.s_idx = None
        self.s_thumb = None
        self.s_mid = None
        self.s_center = None

        self.blocks = []
        self.next_block_id = 1
        self.selected_block_id = None

        self.view_x = 0
        self.view_y = 0

        # Create chain state
        self.create_active = False
        self.last_created_id = None
        self.create_step_cooldown = 0
        self.create_lock = False

        # Drag state (index + thumb + middle close)
        self.drag_active = False
        self.drag_offset = (0, 0)

        # Move3D state (all 5 close but not fist)
        self.move3d_active = False
        self.move3d_anchor_world = None
        self.move3d_anchor_scale = None
        self.move3d_anchor_block_size = None

        self.current_hand_landmarks = None  # for mini hand drawing

        self.preview_bgr = np.zeros((CAM_H, CAM_W, 3), dtype=np.uint8)
        self.view_bgr = np.zeros((VIEW_H, VIEW_W, 3), dtype=np.uint8)

        self.fps = 0.0
        self.prev_time = time.time()

        self._build_ui()
        self._init_model()
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

    # ---------- UI ----------
    def _build_ui(self):
        top = tk.Frame(self.root, bg="#101216")
        top.pack(fill="x", padx=12, pady=(10, 6))

        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TButton", font=("Segoe UI", 10), padding=6)

        ttk.Button(top, text="Start", command=self.start).pack(side="left", padx=4)
        ttk.Button(top, text="Stop", command=self.stop).pack(side="left", padx=4)
        ttk.Button(top, text="Clear Blocks", command=self.clear_blocks).pack(side="left", padx=4)

        self.lbl_mode = tk.Label(top, text="Mode: IDLE", fg="#BFC7D5", bg="#101216", font=("Segoe UI", 12, "bold"))
        self.lbl_mode.pack(side="right", padx=12)

        main = tk.Frame(self.root, bg="#101216")
        main.pack(fill="both", expand=True, padx=12, pady=8)

        left = tk.Frame(main, width=300, bg="#101216")
        left.pack(side="left", fill="y", padx=(0, 10))
        left.pack_propagate(False)

        help_card = tk.Frame(left, bg="#1A1F29", highlightthickness=1, highlightbackground="#2A3242")
        help_card.pack(fill="x", pady=(0, 10))

        lines = [
            "Rules:",
            "1) Index+Thumb close: create chain",
            "   (only X/Y axis, no diagonal)",
            "2) Index+Thumb+Middle close: drag block",
            "3) 5 fingers close (not fist): MOVE3D",
            "   (X,Y move + size as Z)"
        ]
        for i, line in enumerate(lines):
            font = ("Segoe UI", 11, "bold") if i == 0 else ("Segoe UI", 10)
            fg = "#DCE3F0" if i == 0 else "#CCD5E7"
            tk.Label(help_card, text=line, fg=fg, bg="#1A1F29", font=font).pack(anchor="w", padx=10, pady=1)

        tk.Label(help_card, text="Camera Preview", fg="#9FB3D9", bg="#1A1F29", font=("Segoe UI", 9, "italic")).pack(
            anchor="w", padx=10, pady=(6, 4)
        )
        self.preview_label = tk.Label(help_card, bg="#000000")
        self.preview_label.pack(padx=8, pady=(0, 8))

        right = tk.Frame(main, bg="#1A1F29", highlightthickness=1, highlightbackground="#2A3242")
        right.pack(side="right", fill="both", expand=True)

        row = tk.Frame(right, bg="#1A1F29")
        row.pack(fill="x", padx=10, pady=(8, 4))

        self.lbl_info = tk.Label(row, text="Blocks: 0 | Selected: None", fg="#FFFFFF", bg="#1A1F29",
                                 font=("Segoe UI", 11, "bold"))
        self.lbl_info.pack(side="left")

        self.lbl_fps = tk.Label(row, text="FPS: 0.0", fg="#FFFFFF", bg="#1A1F29", font=("Segoe UI", 11))
        self.lbl_fps.pack(side="right")

        self.board_label = tk.Label(right, bg="#000000")
        self.board_label.pack(padx=10, pady=(2, 10), fill="both", expand=True)

    def _init_model(self):
        try:
            ensure_model()
            base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
            options = vision.HandLandmarkerOptions(
                base_options=base_options,
                num_hands=1,
                min_hand_detection_confidence=0.55,
                min_hand_presence_confidence=0.55,
                min_tracking_confidence=0.55,
                running_mode=vision.RunningMode.VIDEO,
            )
            self.landmarker = vision.HandLandmarker.create_from_options(options)
        except Exception as e:
            messagebox.showerror("Model Error", str(e))

    # ---------- Camera ----------
    def start(self):
        if self.running:
            return
        self.cap = cv2.VideoCapture(CAM_INDEX)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_W)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if not self.cap.isOpened():
            messagebox.showerror("Camera Error", "Could not open webcam.")
            return

        self.running = True
        self.prev_time = time.time()
        self.update_loop()

    def stop(self):
        self.running = False
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def clear_blocks(self):
        self.blocks.clear()
        self.selected_block_id = None
        self.last_created_id = None

    # ---------- Helpers ----------
    def _smooth(self, prev, p):
        if prev is None:
            return np.array([p[0], p[1]], dtype=np.float32)
        t = np.array([p[0], p[1]], dtype=np.float32)
        return (1.0 - SMOOTH_ALPHA) * prev + SMOOTH_ALPHA * t

    def _hand_scale(self, hand):
        wrist = np.array([hand[0].x, hand[0].y], dtype=np.float32)
        mcp = np.array([hand[9].x, hand[9].y], dtype=np.float32)
        return max(float(np.linalg.norm(wrist - mcp)), 1e-5)

    def _gesture_metrics(self, hand):
        # fingertips
        t = np.array([hand[4].x, hand[4].y], dtype=np.float32)
        i = np.array([hand[8].x, hand[8].y], dtype=np.float32)
        m = np.array([hand[12].x, hand[12].y], dtype=np.float32)
        r = np.array([hand[16].x, hand[16].y], dtype=np.float32)
        p = np.array([hand[20].x, hand[20].y], dtype=np.float32)
        palm = np.array([hand[9].x, hand[9].y], dtype=np.float32)

        scale = self._hand_scale(hand)

        pinch_ratio = float(np.linalg.norm(i - t)) / scale

        three_cluster = (
            float(np.linalg.norm(i - t)) +
            float(np.linalg.norm(i - m)) +
            float(np.linalg.norm(t - m))
        ) / (3.0 * scale)

        tip_to_palm = [
            float(np.linalg.norm(t - palm)) / scale,
            float(np.linalg.norm(i - palm)) / scale,
            float(np.linalg.norm(m - palm)) / scale,
            float(np.linalg.norm(r - palm)) / scale,
            float(np.linalg.norm(p - palm)) / scale,
        ]
        five_avg = float(np.mean(tip_to_palm))

        return pinch_ratio, three_cluster, five_avg, tip_to_palm

    def _raw_mode(self, hand):
        pinch_ratio, three_cluster, five_avg, tip_to_palm = self._gesture_metrics(hand)

        # DRAG: index+thumb+middle close
        if three_cluster < THREE_FINGER_CLUSTER_RATIO:
            return "DRAG"

        # CREATE: index+thumb close
        if pinch_ratio < PINCH_CREATE_RATIO:
            return "CREATE"

        # MOVE3D: all 5 close but not fist (explicitly all fingertips considered)
        all_five_close = all(FIVE_CLOSE_MIN <= d <= FIVE_CLOSE_MAX for d in tip_to_palm)
        is_fist = all(d < FIST_MAX for d in tip_to_palm)
        if all_five_close and not is_fist:
            return "MOVE3D"

        return "IDLE"

    def _update_stable_mode(self, raw):
        if raw == self.stable_mode:
            self.mode_count = 0
            return

        if raw == self.last_mode:
            self.mode_count += 1
        else:
            self.last_mode = raw
            self.mode_count = 1

        if self.mode_count >= MODE_HOLD_FRAMES:
            self.stable_mode = raw
            self.mode_count = 0

    def _cam_to_view(self, p_cam):
        x = int((p_cam[0] / max(CAM_W - 1, 1)) * (VIEW_W - 1))
        y = int((p_cam[1] / max(CAM_H - 1, 1)) * (VIEW_H - 1))
        return x, y

    def _view_to_world(self, p_view):
        return int(p_view[0] + self.view_x), int(p_view[1] + self.view_y)

    # ---------- Blocks ----------
    def _create_block_at(self, world_pos):
        half = BASE_BLOCK_SIZE // 2
        bx = max(0, min(world_pos[0] - half, BOARD_W - BASE_BLOCK_SIZE))
        by = max(0, min(world_pos[1] - half, BOARD_H - BASE_BLOCK_SIZE))

        self.blocks.append({
            "id": self.next_block_id,
            "x": bx,
            "y": by,
            "size": BASE_BLOCK_SIZE,
            "color": (255, 255, 255),
        })
        self.last_created_id = self.next_block_id
        self.next_block_id += 1

    def _get_block(self, bid):
        for b in self.blocks:
            if b["id"] == bid:
                return b
        return None

    def _nearest_block(self, world_pos, radius=SELECT_RADIUS):
        best = None
        best_d2 = radius * radius
        for b in self.blocks:
            cx = b["x"] + b["size"] // 2
            cy = b["y"] + b["size"] // 2
            d2 = (cx - world_pos[0]) ** 2 + (cy - world_pos[1]) ** 2
            if d2 <= best_d2:
                best_d2 = d2
                best = b
        return best

    def _create_chain_xy_only(self, world_cursor):
        # first block
        if self.last_created_id is None:
            self._create_block_at(world_cursor)
            return

        last_b = self._get_block(self.last_created_id)
        if last_b is None:
            self._create_block_at(world_cursor)
            return

        # center of last block
        cx = last_b["x"] + last_b["size"] // 2
        cy = last_b["y"] + last_b["size"] // 2
        dx = world_cursor[0] - cx
        dy = world_cursor[1] - cy

        # avoid jitter
        if abs(dx) < 10 and abs(dy) < 10:
            return

        # axis-lock: choose dominant axis only
        if abs(dx) >= abs(dy):
            step_x = last_b["size"] if dx > 0 else -last_b["size"]
            nx = last_b["x"] + step_x
            ny = last_b["y"]
        else:
            step_y = last_b["size"] if dy > 0 else -last_b["size"]
            nx = last_b["x"]
            ny = last_b["y"] + step_y

        nx = max(0, min(nx, BOARD_W - last_b["size"]))
        ny = max(0, min(ny, BOARD_H - last_b["size"]))

        # prevent duplicate block at same place
        for b in self.blocks:
            if b["x"] == nx and b["y"] == ny and b["size"] == last_b["size"]:
                return

        self.blocks.append({
            "id": self.next_block_id,
            "x": nx,
            "y": ny,
            "size": last_b["size"],
            "color": (255, 255, 255),
        })
        self.last_created_id = self.next_block_id
        self.next_block_id += 1

    def _move_selected_block(self, world_cursor):
        if self.selected_block_id is None:
            return
        b = self._get_block(self.selected_block_id)
        if b is None:
            self.selected_block_id = None
            return
        nx = world_cursor[0] - self.drag_offset[0]
        ny = world_cursor[1] - self.drag_offset[1]
        b["x"] = max(0, min(nx, BOARD_W - b["size"]))
        b["y"] = max(0, min(ny, BOARD_H - b["size"]))

    # ---------- Render ----------
    def _draw_mini_hand_lines(self, canvas):
        if self.current_hand_landmarks is None:
            return

        # mini hand box in top-right
        box_w, box_h = 150, 150
        pad = 14
        x0 = VIEW_W - box_w - pad
        y0 = pad

        conns = [
            (0, 1), (1, 2), (2, 3), (3, 4),
            (0, 5), (5, 6), (6, 7), (7, 8),
            (5, 9), (9, 10), (10, 11), (11, 12),
            (9, 13), (13, 14), (14, 15), (15, 16),
            (13, 17), (17, 18), (18, 19), (19, 20),
            (0, 17),
        ]

        pts = []
        for lm in self.current_hand_landmarks:
            px = int(x0 + lm.x * box_w)
            py = int(y0 + lm.y * box_h)
            pts.append((px, py))

        # thick lines only
        for a, b in conns:
            cv2.line(canvas, pts[a], pts[b], (220, 235, 255), 3, cv2.LINE_AA)

    def _render_board(self):
        canvas = np.zeros((VIEW_H, VIEW_W, 3), dtype=np.uint8)

        # grid
        step = 40
        g = (25, 25, 25)
        ox = self.view_x % step
        oy = self.view_y % step
        for x in range(-ox, VIEW_W, step):
            cv2.line(canvas, (x, 0), (x, VIEW_H), g, 1, cv2.LINE_8)
        for y in range(-oy, VIEW_H, step):
            cv2.line(canvas, (0, y), (VIEW_W, y), g, 1, cv2.LINE_8)

        # blocks
        for b in self.blocks:
            vx = b["x"] - self.view_x
            vy = b["y"] - self.view_y
            s = b["size"]

            if vx + s < 0 or vy + s < 0 or vx >= VIEW_W or vy >= VIEW_H:
                continue

            x1, y1, x2, y2 = int(vx), int(vy), int(vx + s), int(vy + s)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), b["color"], -1, cv2.LINE_8)

            if b["id"] == self.selected_block_id:
                cv2.rectangle(canvas, (x1 - 2, y1 - 2), (x2 + 2, y2 + 2), (0, 210, 255), 2, cv2.LINE_AA)

        # mini moving hand lines
        self._draw_mini_hand_lines(canvas)

        self.view_bgr = canvas

    def _update_ui_images(self):
        board_rgb = cv2.cvtColor(self.view_bgr, cv2.COLOR_BGR2RGB)
        board_tk = ImageTk.PhotoImage(Image.fromarray(board_rgb))
        self.board_label.imgtk = board_tk
        self.board_label.configure(image=board_tk)

        small = cv2.resize(self.preview_bgr, (PREVIEW_W, PREVIEW_H), interpolation=cv2.INTER_AREA)
        prev_rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        prev_tk = ImageTk.PhotoImage(Image.fromarray(prev_rgb))
        self.preview_label.imgtk = prev_tk
        self.preview_label.configure(image=prev_tk)

    def _update_stats(self):
        now = time.time()
        dt = now - self.prev_time
        self.prev_time = now
        if dt > 0:
            inst = 1.0 / dt
            self.fps = inst if self.fps == 0 else (0.88 * self.fps + 0.12 * inst)

        color = {
            "CREATE": "#63F28A",
            "DRAG": "#FFD27A",
            "MOVE3D": "#59DFFF",
            "IDLE": "#BFC7D5"
        }.get(self.stable_mode, "#BFC7D5")

        self.lbl_mode.config(text=f"Mode: {self.stable_mode}", fg=color)
        self.lbl_info.config(text=f"Blocks: {len(self.blocks)} | Selected: {self.selected_block_id}")
        self.lbl_fps.config(text=f"FPS: {self.fps:.1f}")

    # ---------- Frame processing ----------
    def _reset_mode_states(self, mode):
        if mode != "CREATE":
            self.create_active = False
            self.create_lock = False
            self.create_step_cooldown = 0

        if mode != "DRAG":
            self.drag_active = False
            if mode != "MOVE3D":
                self.selected_block_id = None

        if mode != "MOVE3D":
            self.move3d_active = False
            self.move3d_anchor_world = None
            self.move3d_anchor_scale = None
            self.move3d_anchor_block_size = None

    def _process_frame(self, frame):
        frame = cv2.flip(frame, 1)

        proc = cv2.resize(frame, (PROC_W, PROC_H), interpolation=cv2.INTER_LINEAR)
        proc_rgb = cv2.cvtColor(proc, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=proc_rgb)

        self.video_ts_ms += 33
        result = self.landmarker.detect_for_video(mp_img, self.video_ts_ms)
        hand = result.hand_landmarks[0] if result.hand_landmarks else None
        self.current_hand_landmarks = hand

        if hand is None:
            self._update_stable_mode("IDLE")
            self._reset_mode_states("IDLE")
            self.s_idx = self.s_thumb = self.s_mid = self.s_center = None
            self.preview_bgr = frame
            return

        raw = self._raw_mode(hand)
        self._update_stable_mode(raw)
        self._reset_mode_states(self.stable_mode)

        # fingertip points
        idx = (int(hand[8].x * CAM_W), int(hand[8].y * CAM_H))
        thb = (int(hand[4].x * CAM_W), int(hand[4].y * CAM_H))
        mid = (int(hand[12].x * CAM_W), int(hand[12].y * CAM_H))
        ctr = ((idx[0] + thb[0] + mid[0]) // 3, (idx[1] + thb[1] + mid[1]) // 3)

        self.s_idx = self._smooth(self.s_idx, idx)
        self.s_thumb = self._smooth(self.s_thumb, thb)
        self.s_mid = self._smooth(self.s_mid, mid)
        self.s_center = self._smooth(self.s_center, ctr)

        center_v = self._cam_to_view((int(self.s_center[0]), int(self.s_center[1])))
        center_w = self._view_to_world(center_v)

        pinch_ratio, three_ratio, five_avg, tip_to_palm = self._gesture_metrics(hand)

        # release logic for create and drag latches
        if pinch_ratio > PINCH_RELEASE_RATIO:
            self.create_lock = False
        if three_ratio > THREE_FINGER_RELEASE_RATIO:
            self.drag_active = False

        # mode actions
        if self.stable_mode == "CREATE":
            self.create_active = True
            if not self.create_lock:
                self._create_chain_xy_only(center_w)
                self.create_lock = True

        elif self.stable_mode == "DRAG":
            if not self.drag_active:
                b = self._nearest_block(center_w, SELECT_RADIUS)
                if b is not None:
                    self.selected_block_id = b["id"]
                    self.drag_offset = (center_w[0] - b["x"], center_w[1] - b["y"])
                    self.drag_active = True
            else:
                self._move_selected_block(center_w)

        elif self.stable_mode == "MOVE3D":
            if self.selected_block_id is None:
                b = self._nearest_block(center_w, SELECT_RADIUS)
                if b is not None:
                    self.selected_block_id = b["id"]

            b = self._get_block(self.selected_block_id) if self.selected_block_id else None
            if b is not None:
                hand_scale = self._hand_scale(hand)

                if not self.move3d_active:
                    self.move3d_active = True
                    self.move3d_anchor_world = center_w
                    self.move3d_anchor_scale = hand_scale
                    self.move3d_anchor_block_size = b["size"]
                else:
                    # X,Y movement
                    dx = center_w[0] - self.move3d_anchor_world[0]
                    dy = center_w[1] - self.move3d_anchor_world[1]
                    b["x"] = max(0, min(b["x"] + int(dx), BOARD_W - b["size"]))
                    b["y"] = max(0, min(b["y"] + int(dy), BOARD_H - b["size"]))
                    self.move3d_anchor_world = center_w

                    # Z size from hand scale change
                    ratio = hand_scale / max(self.move3d_anchor_scale, 1e-5)
                    new_size = int(self.move3d_anchor_block_size * ratio)
                    new_size = max(MIN_BLOCK_SIZE, min(new_size, MAX_BLOCK_SIZE))

                    cx = b["x"] + b["size"] // 2
                    cy = b["y"] + b["size"] // 2
                    b["size"] = new_size
                    b["x"] = max(0, min(cx - new_size // 2, BOARD_W - new_size))
                    b["y"] = max(0, min(cy - new_size // 2, BOARD_H - new_size))

        # preview markers
        cv2.circle(frame, (int(self.s_idx[0]), int(self.s_idx[1])), 5, (0, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(frame, (int(self.s_thumb[0]), int(self.s_thumb[1])), 5, (255, 200, 0), -1, cv2.LINE_AA)
        cv2.circle(frame, (int(self.s_mid[0]), int(self.s_mid[1])), 5, (255, 0, 255), -1, cv2.LINE_AA)

        cv2.putText(frame, self.stable_mode, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 240, 0), 2, cv2.LINE_8)
        cv2.putText(frame, f"five_avg={five_avg:.2f}", (10, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1, cv2.LINE_AA)

        self.preview_bgr = frame

    def update_loop(self):
        if not self.running or self.cap is None:
            return

        ok, frame = self.cap.read()
        if not ok:
            self.stop()
            return

        self._process_frame(frame)
        self._render_board()
        self._update_ui_images()
        self._update_stats()

        self.root.after(UI_DELAY_MS, self.update_loop)

    def on_close(self):
        self.stop()
        if self.landmarker is not None:
            self.landmarker.close()
        self.root.destroy()


def main():
    root = tk.Tk()
    app = BlockWorkspaceApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
