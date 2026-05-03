import os
import sys
import time
import random
import urllib.request
import threading
from collections import deque, Counter

import cv2
import pygame
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# -----------------------------
# Config
# -----------------------------
GRID_SIZE = 20
GRID_W = 32
GRID_H = 24
WIDTH = GRID_W * GRID_SIZE
HEIGHT = GRID_H * GRID_SIZE

FPS = 10  # game update rate

BG_COLOR = (20, 20, 20)
SNAKE_COLOR = (0, 220, 120)
HEAD_COLOR = (0, 255, 180)
FOOD_COLOR = (255, 80, 80)
TEXT_COLOR = (235, 235, 235)

# Gesture stabilization
STABLE_FRAMES_REQUIRED = 3
DIRECTION_COOLDOWN_SEC = 0.12
HISTORY_LEN = 7

# Camera
CAM_W = 320
CAM_H = 240
PROC_SCALE = 1.0

# Model
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
MODEL_PATH = "hand_landmarker.task"


def ensure_model():
    if not os.path.exists(MODEL_PATH):
        print("Downloading hand_landmarker.task...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("Download complete.")


def random_food_position(snake):
    while True:
        pos = (random.randint(0, GRID_W - 1), random.randint(0, GRID_H - 1))
        if pos not in snake:
            return pos


def draw_cell(surface, color, grid_pos):
    x, y = grid_pos
    rect = pygame.Rect(x * GRID_SIZE, y * GRID_SIZE, GRID_SIZE, GRID_SIZE)
    pygame.draw.rect(surface, color, rect)


def is_reverse(current_dir, new_dir):
    opposites = {
        "UP": "DOWN",
        "DOWN": "UP",
        "LEFT": "RIGHT",
        "RIGHT": "LEFT",
    }
    return opposites[current_dir] == new_dir


class GestureController:
    """
    Camera+recognition runs in background thread for lower latency.
    Counts OPEN fingers (index/middle/ring/pinky).

    Mapping (updated):
      1 -> UP
      2 -> LEFT
      3 -> RIGHT
      4 -> DOWN
    """

    def __init__(self):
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

        self.cap = cv2.VideoCapture(0)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_W)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self.history = deque(maxlen=HISTORY_LEN)
        self.held_count = 0
        self.hold_streak = 0

        self._latest_direction = None
        self._latest_raw_open = 0
        self._lock = threading.Lock()

        self._running = False
        self._thread = None
        self._timestamp_ms = 0

    @staticmethod
    def map_count_to_direction(count):
        if count == 1:
            return "UP"
        if count == 2:
            return "LEFT"   # changed
        if count == 3:
            return "RIGHT"
        if count == 4:
            return "DOWN"   # changed
        return None

    @staticmethod
    def count_open_fingers(hand):
        open_count = 0
        # index
        if hand[8].y < hand[6].y:
            open_count += 1
        # middle
        if hand[12].y < hand[10].y:
            open_count += 1
        # ring
        if hand[16].y < hand[14].y:
            open_count += 1
        # pinky
        if hand[20].y < hand[18].y:
            open_count += 1
        return open_count

    def start(self):
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        if self.cap:
            self.cap.release()
        self.landmarker.close()
        cv2.destroyAllWindows()

    def get_latest_direction(self):
        with self._lock:
            return self._latest_direction, self._latest_raw_open

    def _loop(self):
        while self._running:
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.005)
                continue

            frame = cv2.flip(frame, 1)

            if PROC_SCALE != 1.0:
                h, w, _ = frame.shape
                frame = cv2.resize(frame, (int(w * PROC_SCALE), int(h * PROC_SCALE)), interpolation=cv2.INTER_AREA)

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            self._timestamp_ms += 33
            result = self.landmarker.detect_for_video(mp_image, self._timestamp_ms)

            raw_open = 0
            if result.hand_landmarks:
                hand = result.hand_landmarks[0]
                raw_open = self.count_open_fingers(hand)

                # Draw finger tips for feedback
                ph, pw, _ = frame.shape
                for idx in [8, 12, 16, 20]:
                    x = int(hand[idx].x * pw)
                    y = int(hand[idx].y * ph)
                    cv2.circle(frame, (x, y), 5, (0, 255, 0), 2)

            usable = raw_open if 1 <= raw_open <= 4 else 0

            # rolling majority
            self.history.append(usable)
            majority = Counter(self.history).most_common(1)[0][0] if self.history else 0

            # hold logic
            if majority == self.held_count:
                self.hold_streak += 1
            else:
                self.held_count = majority
                self.hold_streak = 1

            stable_dir = None
            if 1 <= self.held_count <= 4 and self.hold_streak >= STABLE_FRAMES_REQUIRED:
                stable_dir = self.map_count_to_direction(self.held_count)

            with self._lock:
                self._latest_direction = stable_dir
                self._latest_raw_open = raw_open

            cv2.putText(frame, f"Open raw: {raw_open}", (8, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.putText(frame, f"Open stable: {self.held_count}", (8, 48),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 220, 0), 2)
            cv2.putText(frame, "1=UP 2=LEFT 3=RIGHT 4=DOWN", (8, 72),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1)

            cv2.imshow("Gesture Input (Low Latency)", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                self._running = False
                break


def main():
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("Gesture Snake (Low Latency)")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("Arial", 24)

    snake = [(8, 10), (7, 10), (6, 10)]
    direction = "RIGHT"
    pending_direction = "RIGHT"
    food = random_food_position(snake)
    score = 0
    game_over = False

    controller = GestureController()
    controller.start()

    last_dir_change_time = time.time()

    try:
        while True:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    raise KeyboardInterrupt

                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_q:
                        raise KeyboardInterrupt
                    if event.key == pygame.K_r and game_over:
                        snake = [(8, 10), (7, 10), (6, 10)]
                        direction = "RIGHT"
                        pending_direction = "RIGHT"
                        food = random_food_position(snake)
                        score = 0
                        game_over = False

                    # keyboard fallback
                    if event.key == pygame.K_UP:
                        pending_direction = "UP"
                    elif event.key == pygame.K_DOWN:
                        pending_direction = "DOWN"
                    elif event.key == pygame.K_LEFT:
                        pending_direction = "LEFT"
                    elif event.key == pygame.K_RIGHT:
                        pending_direction = "RIGHT"

            # non-blocking gesture read
            gesture_dir, raw_open = controller.get_latest_direction()
            if gesture_dir is not None:
                pending_direction = gesture_dir

            # direction update
            now = time.time()
            if (
                pending_direction != direction
                and not is_reverse(direction, pending_direction)
                and (now - last_dir_change_time) > DIRECTION_COOLDOWN_SEC
            ):
                direction = pending_direction
                last_dir_change_time = now

            # game update
            if not game_over:
                hx, hy = snake[0]
                if direction == "UP":
                    hy -= 1
                elif direction == "DOWN":
                    hy += 1
                elif direction == "LEFT":
                    hx -= 1
                elif direction == "RIGHT":
                    hx += 1

                new_head = (hx, hy)

                if hx < 0 or hx >= GRID_W or hy < 0 or hy >= GRID_H or new_head in snake:
                    game_over = True
                else:
                    snake.insert(0, new_head)
                    if new_head == food:
                        score += 1
                        food = random_food_position(snake)
                    else:
                        snake.pop()

            # draw
            screen.fill(BG_COLOR)
            draw_cell(screen, FOOD_COLOR, food)
            for i, part in enumerate(snake):
                draw_cell(screen, HEAD_COLOR if i == 0 else SNAKE_COLOR, part)

            score_text = font.render(f"Score: {score}", True, TEXT_COLOR)
            screen.blit(score_text, (10, 8))

            status = font.render(f"Open fingers raw: {raw_open}", True, (180, 180, 180))
            screen.blit(status, (10, 36))

            hint = font.render("1U 2L 3R 4D | R=Restart | Q=Quit", True, (180, 180, 180))
            screen.blit(hint, (10, HEIGHT - 32))

            if game_over:
                over = font.render("GAME OVER - Press R to Restart", True, (255, 120, 120))
                screen.blit(over, (WIDTH // 2 - over.get_width() // 2, HEIGHT // 2 - 20))

            clock.tick(FPS)
            pygame.display.flip()

            # if camera thread stopped by q/esc in OpenCV window
            if not controller._running:
                raise KeyboardInterrupt

    except KeyboardInterrupt:
        pass
    finally:
        controller.stop()
        pygame.quit()
        sys.exit()


if __name__ == "__main__":
    main()
