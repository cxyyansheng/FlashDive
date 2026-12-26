"""Independent X11 target and click judge. Never send the target location over the control pipe."""

from __future__ import annotations

import json
import secrets
import select
import sys
import time

from Xlib import X, display


def send(**fields: object) -> None:
    print(json.dumps(fields), flush=True)


def main() -> None:
    conn = display.Display()
    root = conn.screen().root
    if root.get_geometry().width != 1000 or root.get_geometry().height != 1000:
        raise RuntimeError("练习窗口尺寸错误")
    win = root.create_window(
        0,
        0,
        1000,
        1000,
        0,
        X.CopyFromParent,
        X.InputOutput,
        X.CopyFromParent,
        background_pixel=0xF4F6FA,
        event_mask=X.ButtonPressMask | X.ButtonReleaseMask,
    )
    win.set_wm_name("MiniSkydive Visual Test")
    win.map()
    conn.sync()
    paper = win.create_gc(foreground=0xF4F6FA)
    blank = win.create_gc(foreground=0xE1E6EE)
    blue = win.create_gc(foreground=0x1155ED)
    rects = [(22 + i % 16 * 60, 22 + i // 16 * 60, 56, 56) for i in range(256)]

    def clear() -> None:
        win.fill_rectangle(paper, 0, 0, 1000, 1000)
        win.poly_fill_rectangle(blank, rects)
        conn.sync()
        while conn.pending_events():
            conn.next_event()

    clear()
    send(ready=True)
    for line in sys.stdin:
        cmd = line.strip()
        if cmd == "close":
            break
        if cmd == "clear":
            clear()
            send(clear=True)
            continue
        if cmd != "show":
            break
        # The agent sees neither the time schedule nor the random coordinates before the click.
        time.sleep(0.18 + secrets.randbelow(380) / 1000)
        x, y = 22 + secrets.randbelow(901), 22 + secrets.randbelow(901)
        shown = time.perf_counter_ns()
        win.fill_rectangle(blue, x, y, 56, 56)
        conn.sync()
        pressed = False
        while True:
            if not conn.pending_events():
                read, _, _ = select.select([conn.fileno(), sys.stdin], [], [], 15)
                if not read or sys.stdin in read:
                    return
            if not conn.pending_events():
                continue
            e = conn.next_event()
            if e.type not in (X.ButtonPress, X.ButtonRelease) or e.detail != 1:
                continue
            inside = x <= e.event_x < x + 56 and y <= e.event_y < y + 56
            if e.type == X.ButtonPress:
                pressed = inside and not e.send_event
                continue
            elapsed = time.perf_counter_ns() - shown
            send(
                hit=bool(pressed and inside and not e.send_event),
                xy=[e.event_x, e.event_y],
                click_ms=round(elapsed / 1e6, 2),
                shown_ns=shown,
            )
            break
    conn.close()


if __name__ == "__main__":
    main()
