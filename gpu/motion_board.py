"""Independent moving stimulus on the disposable X server. Only a receipt can reveal a click outcome."""

from __future__ import annotations

import math
import secrets
import select
import sys
import time

from Xlib import X, display

from practice_board import send

RATE = 60
PALETTE = (0x114EEF, 0xE52924, 0x00945C, 0x9A30DC)


class Display:
    def __init__(self) -> None:
        self.conn = display.Display()
        root = self.conn.screen().root
        geo = root.get_geometry()
        if (geo.width, geo.height) != (1000, 1000):
            raise RuntimeError("移动练习窗口大小不符")
        self.window = root.create_window(
            0,
            0,
            1000,
            1000,
            0,
            X.CopyFromParent,
            X.InputOutput,
            X.CopyFromParent,
            background_pixel=0xF6F8FC,
            event_mask=X.ButtonPressMask | X.ButtonReleaseMask,
        )
        self.window.set_wm_name("Motion study")
        self.canvas = self.window.create_pixmap(1000, 1000, geo.depth)
        self.paper = self.canvas.create_gc(foreground=0xF6F8FC)
        self.grid = self.canvas.create_gc(foreground=0xE4EAF1)
        self.paint = self.window.create_gc(foreground=0)
        self.paints = [self.canvas.create_gc(foreground=color) for color in PALETTE]
        self.dots = [(11 + 28 * (n % 36), 11 + 28 * (n // 36), 5, 5) for n in range(36 * 36)]
        self.window.map()
        self.conn.sync()
        self.draw([])

    def draw(self, blocks: list[tuple[int, int, int, int]]) -> None:
        self.canvas.fill_rectangle(self.paper, 0, 0, 1000, 1000)
        self.canvas.poly_fill_rectangle(self.grid, self.dots)
        for x, y, color, side in blocks:
            self.canvas.fill_rectangle(self.paints[color], x, y, side, side)
        self.window.copy_area(self.paint, self.canvas, 0, 0, 1000, 1000, 0, 0)
        self.conn.sync()

    def clear(self) -> None:
        self.draw([])
        while self.conn.pending_events():
            self.conn.next_event()

    def show(self, color: int) -> bool:
        rng = secrets.SystemRandom()
        speed = rng.uniform(120.0, 430.0)
        side = rng.randrange(48, 69, 4)
        left = rng.randrange(220, 780 - side)
        top = rng.randrange(220, 780 - side)
        angle = rng.random() * math.tau
        vx, vy = speed * math.cos(angle), speed * math.sin(angle)
        fixed = []
        for shade in range(len(self.paints)):
            if shade == color:
                continue
            for _ in range(100):
                x, y = rng.randrange(40, 890), rng.randrange(40, 890)
                if math.hypot(x - left, y - top) < 260:
                    continue
                if any(math.hypot(x - a, y - b) < 145 for a, b, _, _ in fixed):
                    continue
                fixed.append((x, y, shade, side))
                break
        time.sleep(rng.uniform(0.17, 0.41))
        shown = time.perf_counter_ns()
        pressed = False
        tick = -1
        while True:
            age = (time.perf_counter_ns() - shown) / 1e9
            if age > 1.8:
                send(timeout=True)
                return True
            if int(age * RATE) > tick:
                tick = int(age * RATE)
                x = min(996 - side, max(4, round(left + vx * tick / RATE)))
                y = min(996 - side, max(4, round(top + vy * tick / RATE)))
                self.draw([*fixed, (x, y, color, side)])
            if not self.conn.pending_events():
                wait = max(0.0, (tick + 1) / RATE - (time.perf_counter_ns() - shown) / 1e9)
                read, _, _ = select.select([self.conn.fileno(), sys.stdin], [], [], wait)
                if sys.stdin in read:
                    return False
            if not self.conn.pending_events():
                continue
            event = self.conn.next_event()
            if event.type not in (X.ButtonPress, X.ButtonRelease) or event.detail != 1:
                continue
            inside = x <= event.event_x < x + side and y <= event.event_y < y + side and not event.send_event
            if event.type == X.ButtonPress:
                pressed = inside
                continue
            send(
                hit=bool(pressed and inside),
                xy=[event.event_x, event.event_y],
                shown_ns=shown,
                click_ms=round((time.perf_counter_ns() - shown) / 1e6, 2),
                speed=round(speed),
            )
            return True


def main() -> None:
    screen = Display()
    send(ready=True)
    try:
        for line in sys.stdin:
            cmd = line.strip()
            if cmd == "clear":
                screen.clear()
                send(clear=True)
            elif cmd in ("show 0", "show 1", "show 2", "show 3"):
                if not screen.show(int(cmd[-1])):
                    break
            else:
                break
    finally:
        screen.conn.close()


if __name__ == "__main__":
    main()
