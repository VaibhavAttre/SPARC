"""Interactive pygame viewer for the cache simulator.

Run from the repo root (inside WSL, where libcachesim is installed):

    python -m visualization --workload mixed --capacity 64
    python -m visualization --trace data/zipf.csv --capacity 2000

Keys:  space pause | right/N step | up/down speed | 1 LRU 2 LFU 3 FIFO | 4 WT 5 WB
       C colour mode | F flush dirty | R reset | Esc/Q quit.   Hover a block for details.
"""

import argparse
import math
import sys
import time

import pygame

from simulator.cache import Cache
from visualization.model import CacheModel, describe_request, grid_layout

BG = (18, 20, 26)
PANEL = (28, 31, 40)
TEXT = (222, 226, 234)
MUTED = (140, 148, 165)
EMPTY = (38, 42, 54)
CLEAN = (70, 120, 200)
DIRTY = (235, 190, 60)
FLASH_COLORS = {"hit": (80, 225, 125), "insert": (250, 250, 250)}
RING_COLORS = {"evict": (240, 70, 70), "wt": (60, 215, 225), "flush": (185, 110, 240)}
OP_COLORS = {"R": (90, 150, 230), "W": (240, 150, 70)}
POLICY_COLORS = {
    ("LRU", "WT"): (76, 120, 168), ("LRU", "WB"): (158, 202, 233),
    ("LFU", "WT"): (245, 133, 24), ("LFU", "WB"): (255, 191, 121),
    ("FIFO", "WT"): (84, 162, 75), ("FIFO", "WB"): (182, 215, 168),
}
PHASE_PALETTE = [(98, 114, 164), (164, 118, 98), (98, 164, 130), (164, 150, 98),
                 (140, 98, 164), (98, 150, 164)]
SPEEDS = [1, 2, 5, 10, 30, 100, 300, 1000, 3000, 10000, 30000, 100000]
COLOR_MODES = ("state", "age", "frequency")
MAX_STEP_SECONDS = 0.03   # per-frame simulation budget so the UI stays responsive


def lerp(a, b, t):
    t = max(0.0, min(1.0, t))
    return tuple(int(x + (y - x) * t) for x, y in zip(a, b))


class Fonts:
    def __init__(self):
        self._cache = {}

    def get(self, size: int):
        size = max(8, int(size))
        if size not in self._cache:
            self._cache[size] = pygame.font.SysFont("dejavusansmono,consolas,menlo", size)
        return self._cache[size]


class Viewer:
    def __init__(self, trace, capacity, replacement, write_policy, speed_index):
        self.trace = trace
        self.n = len(trace)
        self.ids = trace["request_id"].tolist()
        self.ops = trace["op"].tolist()
        self.keys = trace["key"].tolist()
        self.sizes = trace["size"].tolist()
        self.phases = trace["phase"].tolist()
        self.capacity = capacity
        self.init_policy = (replacement, write_policy)
        self.speed_index = speed_index
        self.color_mode = 0
        self.fonts = Fonts()
        self.phase_spans = self._phase_spans()
        self.reset()

    # --- state -------------------------------------------------------------
    def reset(self):
        if getattr(self, "model", None):
            self.model.close()
        self.cache = Cache(self.capacity, *self.init_policy)
        self.model = CacheModel(self.cache)
        self.i = 0
        self.acc = 0.0
        self.paused = True
        self.done = False

    def _phase_spans(self):
        spans, start = [], 0
        for j in range(1, self.n + 1):
            if j == self.n or self.phases[j] != self.phases[start]:
                spans.append((start, j, self.phases[start]))
                start = j
        return spans

    @property
    def speed(self):
        return SPEEDS[self.speed_index]

    def step(self, count: int = 1):
        deadline = time.perf_counter() + MAX_STEP_SECONDS
        for _ in range(count):
            if self.i >= self.n:
                self.finish()
                return
            self.cache.access({"request_id": self.ids[self.i], "op": self.ops[self.i],
                               "key": self.keys[self.i], "size": self.sizes[self.i]})
            self.i += 1
            if time.perf_counter() > deadline:
                self.acc = 0.0
                break
        if self.i >= self.n:
            self.finish()

    def finish(self):
        if not self.done:
            self.cache.end_trace()   # flush leftover dirty blocks into the totals
            self.done = True
            self.paused = True

    def advance(self, dt: float):
        if self.paused or self.done:
            return
        self.acc += self.speed * dt
        count = int(self.acc)
        self.acc -= count
        if count:
            self.step(count)

    def switch(self, replacement=None, write_policy=None):
        self.cache.set_policy(replacement, write_policy)

    def handle_key(self, key) -> bool:
        """Returns False to quit."""
        if key in (pygame.K_ESCAPE, pygame.K_q):
            return False
        if key == pygame.K_SPACE:
            if self.done:
                self.reset()
            self.paused = not self.paused
        elif key in (pygame.K_RIGHT, pygame.K_n):
            self.paused = True
            self.step(1)
        elif key in (pygame.K_UP, pygame.K_EQUALS, pygame.K_PLUS):
            self.speed_index = min(len(SPEEDS) - 1, self.speed_index + 1)
        elif key in (pygame.K_DOWN, pygame.K_MINUS):
            self.speed_index = max(0, self.speed_index - 1)
        elif key == pygame.K_1:
            self.switch("LRU")
        elif key == pygame.K_2:
            self.switch("LFU")
        elif key == pygame.K_3:
            self.switch("FIFO")
        elif key == pygame.K_4:
            self.switch(write_policy="WT")
        elif key == pygame.K_5:
            self.switch(write_policy="WB")
        elif key == pygame.K_c:
            self.color_mode = (self.color_mode + 1) % len(COLOR_MODES)
        elif key == pygame.K_f:
            self.cache.flush_all()
        elif key == pygame.K_r:
            self.reset()
        return True

    # --- drawing -----------------------------------------------------------
    def text(self, surf, s, pos, size=14, color=TEXT, center=False, right=False):
        img = self.fonts.get(size).render(str(s), True, color)
        rect = img.get_rect()
        if center:
            rect.center = pos
        elif right:
            rect.topright = pos
        else:
            rect.topleft = pos
        surf.blit(img, rect)
        return rect


    def draw(self, screen, mouse):
        w, h = screen.get_size()
        panel_w = max(260, min(340, w // 4))
        bottom_h = max(150, min(230, h // 4))
        top_h = 44
        screen.fill(BG)
        main = pygame.Rect(10, top_h + 6, w - panel_w - 30, h - top_h - bottom_h - 22)
        self.model.prune_flashes()
        self.draw_request_strip(screen, pygame.Rect(10, 6, main.w, top_h - 6))
        hover = self.draw_cache(screen, main, mouse)
        self.draw_panel(screen, pygame.Rect(w - panel_w - 10, 6, panel_w, h - 12))
        self.draw_bottom(screen, pygame.Rect(10, h - bottom_h - 6, main.w, bottom_h))
        if hover is not None:
            self.draw_tooltip(screen, hover, mouse)

    def draw_request_strip(self, screen, rect):
        chip_w = 78
        count = max(1, rect.w // (chip_w + 4))
        for j in range(count):
            idx = self.i + j
            if idx >= self.n:
                break
            r = pygame.Rect(rect.x + j * (chip_w + 4), rect.y, chip_w, rect.h)
            op = self.ops[idx]
            pygame.draw.rect(screen, lerp(PANEL, OP_COLORS[op], 0.55 if j else 0.95), r,
                             border_radius=5)
            if j == 0:
                pygame.draw.rect(screen, TEXT, r, 2, border_radius=5)
            self.text(screen, f"{op}:{self.keys[idx]}", r.center, 15, center=True)

    def block_color(self, entry):
        mode = COLOR_MODES[self.color_mode]
        if mode == "state":
            return DIRTY if entry["dirty"] else CLEAN
        if mode == "age":
            age = self.model.cur_request_id - entry["last_access"]
            return lerp((90, 190, 230), (30, 45, 75), age / max(1, 2 * self.capacity))
        top = math.log1p(self.model.max_freq)
        return lerp((40, 60, 95), (255, 210, 90), math.log1p(entry["freq"]) / max(top, 1e-9))

    def draw_cache(self, screen, rect, mouse):
        m = self.model
        caption_y = rect.bottom - 20
        rect = pygame.Rect(rect.x, rect.y, rect.w, rect.h - 24)   # room for the caption
        lay = grid_layout(self.capacity, rect.w, rect.h)
        cell = lay.cell
        ox = rect.x + (rect.w - lay.cols * cell) // 2
        oy = rect.y + (rect.h - lay.rows * cell) // 2
        gap = 1 if cell >= 5 else 0
        inner = max(1, cell - gap)
        radius = 4 if cell >= 20 else 0

        pygame.draw.rect(screen, PANEL, rect, border_radius=6)
        def cell_rect(slot):
            return pygame.Rect(ox + (slot % lay.cols) * cell, oy + (slot // lay.cols) * cell,
                               inner, inner)

        # Empty slots as one plate, then only the occupied/flashing ones on top.
        plate = pygame.Rect(ox, oy, lay.cols * cell, lay.rows * cell)
        pygame.draw.rect(screen, EMPTY, plate.clip(rect))

        label_size = cell // 3
        for slot, entry in enumerate(m.slots):
            if entry is None:
                continue
            r = cell_rect(slot)
            color = self.block_color(entry)
            for kind, base in FLASH_COLORS.items():
                color = lerp(color, base, m.flash_strength(slot, kind) * 0.85)
            pygame.draw.rect(screen, color, r, border_radius=radius)
            if entry["dirty"] and cell >= 6 and COLOR_MODES[self.color_mode] != "state":
                pygame.draw.rect(screen, DIRTY, (r.right - max(3, cell // 4), r.y,
                                                 max(3, cell // 4), max(3, cell // 4)))
            if cell >= 28:
                self.text(screen, entry["key"], (r.centerx, r.centery - (cell // 6 if cell >= 56 else 0)),
                          label_size, (10, 12, 18) if entry["dirty"] else (245, 247, 252), center=True)
                if cell >= 56:
                    self.text(screen, f"f{entry['freq']}", (r.centerx, r.centery + cell // 5),
                              max(9, cell // 6), (225, 230, 240), center=True)

        for slot, kinds in m.flashes.items():
            r = cell_rect(slot)
            for kind, ring in RING_COLORS.items():
                s = m.flash_strength(slot, kind)
                if s > 0:
                    width = max(1, cell // 8)
                    pygame.draw.rect(screen, lerp(EMPTY, ring, s), r, width, border_radius=radius)

        recent = list(m.recent)
        if self.i < self.n and self.keys[self.i] in m.slot_of:
            pygame.draw.rect(screen, (120, 190, 255), cell_rect(m.slot_of[self.keys[self.i]]),
                             max(1, cell // 14) + 1, border_radius=radius)    # next request
        if recent and recent[-1]["key"] in m.slot_of:
            pygame.draw.rect(screen, (255, 255, 255), cell_rect(m.slot_of[recent[-1]["key"]]),
                             max(1, cell // 14) + 1, border_radius=radius)    # current request

        if not lay.fits:
            self.text(screen, "capacity larger than window: grid clipped", (rect.x + 8, rect.y + 6),
                      13, RING_COLORS["evict"])
        self.text(screen, f"{self.capacity:,} blocks · {lay.cols}x{lay.rows} · {cell}px"
                  f" · colour: {COLOR_MODES[self.color_mode]}", (rect.x + 8, caption_y), 12, MUTED)
        lx = rect.x + 330
        for name, col, ring in (("hit", FLASH_COLORS["hit"], False), ("miss/insert", (250, 250, 250), False),
                                ("evicted", RING_COLORS["evict"], True), ("WT write", RING_COLORS["wt"], True),
                                ("flush", RING_COLORS["flush"], True), ("current", (255, 255, 255), True),
                                ("next", (120, 190, 255), True)):
            pygame.draw.rect(screen, col, (lx, caption_y + 2, 11, 11), 0 if not ring else 2)
            lx += 16 + self.text(screen, name, (lx + 16, caption_y), 12, MUTED).w + 10

        mx, my = mouse
        if plate.collidepoint(mx, my):
            slot = m.slot_at((mx - ox) // cell, (my - oy) // cell, lay)
            if slot is not None and m.slots[slot] is not None:
                return m.slots[slot]
        return None

    def draw_tooltip(self, screen, entry, mouse):
        lines = [f"key {entry['key']}", f"{'DIRTY' if entry['dirty'] else 'clean'}",
                 f"accesses {entry['freq']}", f"last access #{entry['last_access']}",
                 f"inserted #{entry['inserted']}"]
        box = pygame.Rect(0, 0, 170, 8 + 18 * len(lines))
        box.topleft = (mouse[0] + 14, mouse[1] + 14)
        box.clamp_ip(screen.get_rect())
        pygame.draw.rect(screen, (12, 14, 20), box, border_radius=6)
        pygame.draw.rect(screen, MUTED, box, 1, border_radius=6)
        for k, line in enumerate(lines):
            self.text(screen, line, (box.x + 8, box.y + 5 + 18 * k), 14)

    def tile(self, screen, rect, label, value):
        pygame.draw.rect(screen, (36, 40, 52), rect, border_radius=6)
        self.text(screen, label, (rect.x + 8, rect.y + 5), 12, MUTED)
        self.text(screen, value, (rect.x + 8, rect.y + 21), 20)

    def draw_panel(self, screen, rect):
        pygame.draw.rect(screen, PANEL, rect, border_radius=8)
        s = self.cache.get_stats()
        x, y = rect.x + 12, rect.y + 10
        self.text(screen, "SPARC cache simulator", (x, y), 16, MUTED)
        repl, write = self.cache.policy
        self.text(screen, f"{repl} + {write}", (x, y + 24), 30, POLICY_COLORS[self.cache.policy])
        state = "DONE (flushed)" if self.done else ("PAUSED" if self.paused else "RUNNING")
        self.text(screen, f"{state} · {self.speed:,} req/s", (x, y + 62), 14, MUTED)
        self.text(screen, f"request {self.i:,} / {self.n:,}", (x, y + 80), 14)

        tiles = [
            ("hit rate", f"{s['hits'] / s['requests']:.1%}" if s["requests"] else "-"),
            ("rolling hit rate", f"{self.model.rolling_hit_rate:.1%}"),
            ("occupancy", f"{s['n_objects']:,}/{self.capacity:,}"),
            ("dirty blocks", f"{s['dirty_blocks']:,}"),
            ("backing reads", f"{s['backing_store_reads']:,}"),
            ("backing writes", f"{s['backing_store_writes']:,}"),
            ("evictions", f"{s['evictions']:,}"),
            ("dirty evictions", f"{s['dirty_evictions']:,}"),
            ("I/O latency", f"{s['estimated_io_latency']:,.0f}"),
            ("policy switches", f"{s['switches']:,}"),
        ]
        tw, th = (rect.w - 36) // 2, 46
        for k, (label, value) in enumerate(tiles):
            r = pygame.Rect(x + (k % 2) * (tw + 12), y + 108 + (k // 2) * (th + 6), tw, th)
            self.tile(screen, r, label, value)

        ly = y + 108 + 5 * (th + 6) + 6
        self.text(screen, "legend", (x, ly), 12, MUTED)
        for k, (pol, col) in enumerate(POLICY_COLORS.items()):
            px = x + (k % 2) * (tw + 12)
            py = ly + 18 + (k // 2) * 18
            pygame.draw.rect(screen, col, (px, py + 2, 12, 12), border_radius=3)
            self.text(screen, f"{pol[0]}+{pol[1]}", (px + 18, py), 13)
        self.draw_request_log(screen, x, ly + 18 + 3 * 18 + 10, rect.w - 24)
        keys = ("space pause · >/N step", "up/down speed · C colour mode",
                "1 LRU 2 LFU 3 FIFO · 4 WT 5 WB", "F flush · R reset · Esc quit")
        ky = rect.bottom - 10 - 16 * len(keys)
        for k, line in enumerate(keys):
            self.text(screen, line, (x, ky + k * 16), 12, MUTED)

    def wrap(self, s, size, width):
        font, lines, cur = self.fonts.get(size), [], ""
        for word in s.split():
            trial = f"{cur} {word}".strip()
            if cur and font.size(trial)[0] > width:
                lines.append(cur)
                cur = word
            else:
                cur = trial
        return lines + [cur] if cur else lines

    def request_rows(self):
        """(label, op, key, description) for previous / current / next request."""
        recent = list(self.model.recent)
        rows = []
        prev = recent[-2] if len(recent) == 2 else None
        cur = recent[-1] if recent else None
        for label, rec in (("previous", prev), ("current", cur)):
            if rec is None:
                rows.append((label, None, None, "-"))
            else:
                rows.append((label, rec["op"], rec["key"], describe_request(rec)))
        if self.i < self.n:
            key, op = self.keys[self.i], self.ops[self.i]
            hit = key in self.model.slot_of
            rows.append(("next", op, key, "cached, will HIT" if hit else "not cached, will MISS"))
        else:
            rows.append(("next", None, None, "end of trace"))
        return rows

    def draw_request_log(self, screen, x, y, width):
        self.text(screen, "requests (key = block address)", (x, y), 12, MUTED)
        y += 18
        for label, op, key, desc in self.request_rows():
            tag = pygame.Rect(x, y, 62, 18)
            pygame.draw.rect(screen, (36, 40, 52), tag, border_radius=4)
            self.text(screen, label, tag.center, 12, TEXT, center=True)
            if op is not None:
                chip = pygame.Rect(x + 68, y, 86, 18)
                pygame.draw.rect(screen, OP_COLORS[op], chip, border_radius=4)
                self.text(screen, f"{'READ' if op == 'R' else 'WRITE'} {key}", chip.center, 12,
                          (12, 14, 20), center=True)
            y += 22
            for line in self.wrap(desc, 12, width)[:3]:
                self.text(screen, line, (x + 6, y), 12, MUTED)
                y += 14
            y += 6

    def draw_bottom(self, screen, rect):
        pygame.draw.rect(screen, PANEL, rect, border_radius=8)
        inner = rect.inflate(-20, -16)
        strip_h = 22
        chart = pygame.Rect(inner.x, inner.y + 16, inner.w, inner.h - 16 - 2 * (strip_h + 18))
        self.text(screen, "rolling hit rate", (inner.x, inner.y), 12, MUTED)
        pygame.draw.rect(screen, (22, 25, 33), chart)
        for frac in (0.25, 0.5, 0.75):
            gy = chart.bottom - int(chart.h * frac)
            pygame.draw.line(screen, (40, 44, 56), (chart.x, gy), (chart.right, gy))
        hist = self.model.hit_history
        if len(hist) > 1 and self.n:
            pts = [(chart.x + chart.w * idx / self.n, chart.bottom - chart.h * rate)
                   for idx, rate in hist]
            pygame.draw.lines(screen, (90, 225, 130), False, pts, 2)

        py = chart.bottom + 16
        self.text(screen, "policy over time", (inner.x, chart.bottom + 2), 12, MUTED)
        pol_rect = pygame.Rect(inner.x, py, inner.w, strip_h)
        pygame.draw.rect(screen, (22, 25, 33), pol_rect)
        hist = self.model.policy_history
        for k, (start, pol) in enumerate(hist):
            end = hist[k + 1][0] if k + 1 < len(hist) else self.i
            if end <= start:
                continue
            x0 = pol_rect.x + pol_rect.w * start / self.n
            x1 = pol_rect.x + pol_rect.w * end / self.n
            pygame.draw.rect(screen, POLICY_COLORS[pol], (x0, pol_rect.y, max(1, x1 - x0), strip_h))

        ph_y = py + strip_h + 16
        self.text(screen, "workload phase (display only, never given to an agent)",
                  (inner.x, py + strip_h + 2), 12, MUTED)
        ph_rect = pygame.Rect(inner.x, ph_y, inner.w, strip_h)
        names = {}
        for start, end, name in self.phase_spans:
            col = PHASE_PALETTE[names.setdefault(name, len(names)) % len(PHASE_PALETTE)]
            x0 = ph_rect.x + ph_rect.w * start / self.n
            x1 = ph_rect.x + ph_rect.w * end / self.n
            r = pygame.Rect(x0, ph_rect.y, max(1, x1 - x0), strip_h)
            pygame.draw.rect(screen, col, r)
            if r.w > 70:
                self.text(screen, name, (r.x + 4, r.y + 4), 12, (15, 17, 22))
        cx = inner.x + inner.w * self.i / self.n
        for yy0, yy1 in ((chart.y, chart.bottom), (pol_rect.y, pol_rect.bottom),
                         (ph_rect.y, ph_rect.bottom)):
            pygame.draw.line(screen, TEXT, (cx, yy0), (cx, yy1), 1)


def load_trace(args):
    if args.trace:
        from workloads.generators import load_trace
        return load_trace(args.trace)
    from workloads.generators import generate_all
    return generate_all(num_requests=args.requests, num_keys=args.keys, seed=args.seed,
                        only=[args.workload])[args.workload]


def parse_args(argv=None):
    p = argparse.ArgumentParser(prog="python -m visualization", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--trace", help="CSV trace (README schema). Overrides --workload.")
    p.add_argument("--workload", default="mixed", help="synthetic workload name (default: mixed)")
    p.add_argument("--requests", type=int, default=20_000)
    p.add_argument("--keys", type=int, default=500, help="size of the key universe")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--capacity", type=int, default=64, help="cache size in blocks")
    p.add_argument("--replacement", default="LRU", choices=["LRU", "LFU", "FIFO"])
    p.add_argument("--write-policy", default="WT", choices=["WT", "WB"])
    p.add_argument("--speed", type=int, default=10, help="initial requests per second")
    p.add_argument("--size", default="1280x800", help="window size WxH")
    p.add_argument("--frames", type=int, help="run N fixed-step frames then exit (testing)")
    p.add_argument("--screenshot", help="with --frames: save the last frame to this PNG")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    trace = load_trace(args)
    pygame.init()
    w, h = (int(v) for v in args.size.lower().split("x"))
    screen = pygame.display.set_mode((w, h), pygame.RESIZABLE)
    pygame.display.set_caption("SPARC cache visualizer")
    speed_index = min(range(len(SPEEDS)), key=lambda k: abs(SPEEDS[k] - args.speed))
    viewer = Viewer(trace, args.capacity, args.replacement, args.write_policy, speed_index)
    viewer.paused = args.frames is None
    clock = pygame.time.Clock()
    frame, running = 0, True
    while running:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                running = False
            elif ev.type == pygame.KEYDOWN:
                running = viewer.handle_key(ev.key) and running
        dt = 1 / 60 if args.frames is not None else clock.get_time() / 1000
        viewer.advance(dt)
        viewer.draw(pygame.display.get_surface(), pygame.mouse.get_pos())
        pygame.display.flip()
        clock.tick(60)
        frame += 1
        if args.frames is not None and frame >= args.frames:
            break
    if args.screenshot:
        pygame.image.save(pygame.display.get_surface(), args.screenshot)
    pygame.quit()
    return 0


if __name__ == "__main__":
    sys.exit(main())
