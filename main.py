import pygame
import numpy as np
import sounddevice as sd
import sys
import time
import os

pygame.init()

W, H = 700, 700
screen = pygame.display.set_mode((W, H))
pygame.display.set_caption("lissajous")
clock = pygame.time.Clock()
font     = pygame.font.SysFont("Courier New", 11)
font_big = pygame.font.SysFont("Courier New", 13, bold=True)


CHUNK = 1024
audio_data = np.zeros(CHUNK)

def audio_callback(indata, frames, time_, status):
    global audio_data
    audio_data = np.copy(indata[:, 0])

stream = sd.InputStream(callback=audio_callback, blocksize=CHUNK, channels=1)
stream.start()


trail        = []
TRAIL_LENS   = [200, 600, 3000]  
trail_mode   = 1                   
trail_labels = ["short", "long", "infinite"]

frozen       = False
inverted     = False
sensitivity  = 1.0

COLORS = [
    (255, 255, 255),   # white
    (255,  60,  60),   # red
    (0,   255, 120),   # green
    (80,  140, 255),   # blue
]
color_idx = 0

peak_val   = 0.0
PEAK_DECAY = 0.002


ENERGY_HISTORY = 43
energy_buf  = np.zeros(ENERGY_HISTORY)
energy_idx  = 0
beat_times  = []
bpm_display = 0
last_beat_time = 0.0
BEAT_COOLDOWN  = 0.3

def detect_bpm(rms):
    global energy_idx, last_beat_time, bpm_display
    energy_buf[energy_idx % ENERGY_HISTORY] = rms
    energy_idx += 1
    local_avg = np.mean(energy_buf)
    now = time.time()
    if rms > local_avg * 1.4 and rms > 0.01 and (now - last_beat_time) > BEAT_COOLDOWN:
        beat_times.append(now)
        last_beat_time = now
        while len(beat_times) > 8:
            beat_times.pop(0)
        if len(beat_times) >= 2:
            intervals = [beat_times[i+1] - beat_times[i] for i in range(len(beat_times)-1)]
            avg = np.mean(intervals)
            if avg > 0:
                bpm_display = int(60 / avg)

screenshot_msg     = ""
screenshot_msg_ttl = 0

def take_screenshot():
    global screenshot_msg, screenshot_msg_ttl
    ts = time.strftime("%Y%m%d_%H%M%S")
    path = os.path.join(os.path.expanduser("~"), f"lissajous_{ts}.png")
    pygame.image.save(screen, path)
    screenshot_msg     = f"> saved {os.path.basename(path)}"
    screenshot_msg_ttl = 180 


def dim(color, t):
    """Return color scaled by t (0-1)."""
    return tuple(int(c * t) for c in color)

def tint(color, inverted):
    if not inverted:
        return color

    return tuple(255 - c for c in color)


running = True
while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_q:
                running = False

            elif event.key == pygame.K_t:
                trail_mode = (trail_mode + 1) % len(TRAIL_LENS)

            elif event.key == pygame.K_i:
                inverted = not inverted

            elif event.key == pygame.K_f:
                frozen = not frozen

            elif event.key == pygame.K_r:
                trail.clear()
                peak_val = 0.0

            elif event.key == pygame.K_c:
                color_idx = (color_idx + 1) % len(COLORS)

            elif event.key == pygame.K_SPACE:
                take_screenshot()

            elif event.key in (pygame.K_EQUALS, pygame.K_PLUS, pygame.K_KP_PLUS):
                sensitivity = min(5.0, round(sensitivity + 0.25, 2))

            elif event.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                sensitivity = max(0.25, round(sensitivity - 0.25, 2))


    bg_col = (255, 255, 255) if inverted else (0, 0, 0)
    screen.fill(bg_col)


    border_base = (0, 0, 0) if inverted else (255, 255, 255)
    for offset, alpha in [(6, 30), (3, 60), (1, 180), (0, 255)]:
        col = tuple(int(border_base[c] * alpha / 255) for c in range(3))
        pygame.draw.rect(screen, col,
                         (20 - offset, 20 - offset, W - 40 + offset*2, H - 40 + offset*2), 1)


    data = np.copy(audio_data)
    rms  = float(np.sqrt(np.mean(data**2)))
    db   = 20 * np.log10(rms) if rms > 1e-9 else -100.0

    detect_bpm(rms)
    peak_val = rms if rms > peak_val else max(0.0, peak_val - PEAK_DECAY)

    if not frozen:
        half = len(data) // 2
        xd, yd = data[:half], data[half:]
        cx, cy = W // 2, H // 2
        amp = ((W // 2) - 60) * sensitivity

        for i in range(0, min(half, len(yd)), 3):
            trail.append((cx + int(xd[i] * amp), cy + int(yd[i] * amp)))

        max_len = TRAIL_LENS[trail_mode]
        if len(trail) > max_len:
            trail = trail[-max_len:]

    base_color = COLORS[color_idx]
    for i in range(1, len(trail)):
        t   = i / len(trail)
        col = dim(base_color, t)
        if inverted:
            col = tuple(255 - c for c in col)
        size = 1 if t < 0.7 else 2
        pygame.draw.circle(screen, col, trail[i], size)


    cx, cy = W // 2, H // 2
    amp    = ((W // 2) - 60) * sensitivity
    peak_y = max(30, min(H - 30, cy - int(peak_val * amp)))
    dot_col = (0, 0, 0) if inverted else (255, 255, 255)
    pygame.draw.circle(screen, dot_col, (W - 30, peak_y), 3)

    text_col  = (40,  40,  40)  if inverted else (120, 120, 120)
    text_bold = (10,  10,  10)  if inverted else (200, 200, 200)
    dim_col   = (160, 160, 160) if inverted else (60,  60,  60)

    info = [
        (f"> bpm   {bpm_display if bpm_display else '---':>4}", text_bold, font_big),
        (f"> db    {db:>6.1f}",                                 text_col,  font),
        (f"> peak  {peak_val:>5.3f}",                           text_col,  font),
    ]
    for i, (text, col, f) in enumerate(info):
        screen.blit(f.render(text, True, col), (30, H - 30 - (len(info) - i) * 18))

    
    hints = [
        f"[T] trail  : {trail_labels[trail_mode]}",
        f"[I] invert : {'on' if inverted else 'off'}",
        f"[F] freeze : {'on' if frozen else 'off'}",
        f"[+/-] sens : {sensitivity:.2f}x",
        f"[C] color  : {'wht' if color_idx==0 else 'red' if color_idx==1 else 'grn' if color_idx==2 else 'blu'}",
        f"[R] reset",
        f"[SPC] screenshot",
        f"[Q] quit",
    ]
    for i, h in enumerate(hints):
        screen.blit(font.render(h, True, dim_col), (W - 185, 30 + i * 16))

    
    if screenshot_msg_ttl > 0:
        screen.blit(font.render(screenshot_msg, True, text_bold), (30, H - 30 - len(info) * 18 - 20))
        screenshot_msg_ttl -= 1

    pygame.display.flip()
    clock.tick(60)

stream.stop()
stream.close()
pygame.quit()
sys.exit()
