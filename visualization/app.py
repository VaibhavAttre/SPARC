"""Interactive pygame viewer for the cache simulator.

Run from the repo root (inside WSL, where libcachesim is installed):

    python -m visualization --workload mixed --capacity 64
    python -m visualization --trace data/zipf.csv --capacity 2000
    python -m visualization --agent results/tabular_q.npz --trace data/<some>.csv

With --agent, a trained tabular Q agent picks the policy every window (greedy, no
learning); window and capacity default to the values saved at training time.

Keys:  space pause | right/N step | up/down speed | 1 LRU 2 LFU 3 FIFO | 4 WT 5 WB
       C colour mode | G next graph | B baseline comparison | M comparison metric
       F flush dirty | R reset | Esc/Q quit.   Hover a block for details; click the
       graph and metric tabs to select them.
"""

import argparse
import math
import sys
import time

import pygame

from simulator.cache import Cache
from visualization.agent_driver import AgentDriver, read_settings
from visualization.model import (VICTIM_REASONS, CacheModel, Comparison, grid_layout,
                                 policy_metrics)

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
LOG_COLORS = {**OP_COLORS, "policy": (200, 130, 235), "flush": (185, 110, 240)}
VICTIM = (255, 95, 180)
POLICY_COLORS = {
    ("LRU", "WT"): (76, 120, 168), ("LRU", "WB"): (158, 202, 233),
    ("LFU", "WT"): (245, 133, 24), ("LFU", "WB"): (255, 191, 121),
    ("FIFO", "WT"): (84, 162, 75), ("FIFO", "WB"): (182, 215, 168),
}
PHASE_PALETTE = [(98, 114, 164), (164, 118, 98), (98, 164, 130), (164, 150, 98),
                 (140, 98, 164), (98, 150, 164)]
SPEEDS = [1, 2, 5, 10, 30, 100, 300, 1000, 3000, 10000, 30000, 100000]
COLOR_MODES = ("state", "age", "frequency")
# (Sample field, tab label, caption, line colour, is a 0-100% ratio)
GRAPHS = (
    ("hit_rate", "hit rate", "rolling hit rate", (90, 225, 130), True),
    ("latency", "latency", "rolling I/O latency per request", (240, 150, 70), False),
    ("backing_writes", "backing writes", "rolling backing writes per request", (60, 215, 225), False),
    ("dirty_ratio", "dirty ratio", "dirty share of cached blocks", (235, 190, 60), True),
)
# (policy_metrics key, tab label, higher is better, value format)
COMPARE_METRICS = (
    ("hit_rate", "hit rate", True, "{:.1%}"),
    ("avg_latency", "avg latency", False, "{:,.1f}"),
    ("backing_writes", "backing writes", False, "{:,.0f}"),
    ("total_cost", "total I/O cost", False, "{:,.0f}"),
)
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
    def __init__(self, trace, capacity, replacement, write_policy, speed_index,
                 driver=None):
        self.driver = driver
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
        self.graph = 0
        self.compare_open = False
        self.compare_metric = 0
        self.hitboxes = []          # (rect, callback) for clickable tabs, rebuilt each draw
        self.fonts = Fonts()
        self.phase_spans = self._phase_spans()
        self.reset()

    # --- state -------------------------------------------------------------
    def reset(self):
        if getattr(self, "model", None):
            self.model.close()
        self.cache = Cache(self.capacity, *self.init_policy)
        self.model = CacheModel(self.cache)
        self.comparison = Comparison(self.capacity, self.cache.cost_model)
        if self.driver:
            self.driver.reset()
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

    def request_at(self, j: int) -> dict:
        return {"request_id": self.ids[j], "op": self.ops[j],
                "key": self.keys[j], "size": self.sizes[j]}

    def sync_comparison(self, deadline: float) -> bool:
        """While the comparison view is open, bring the baselines up to the live
        position. Returns False if they are still behind."""
        if not self.compare_open:
            return True
        caught_up = self.comparison.advance_to(self.i, self.request_at, deadline)
        if caught_up and self.done:
            self.comparison.finish()
        return caught_up

    def step(self, count: int = 1):
        deadline = time.perf_counter() + MAX_STEP_SECONDS
        for _ in range(count):
            # Playback waits for the baselines, so all compared caches stay level.
            if not self.sync_comparison(deadline) or self.i >= self.n:
                break
            if self.driver:
                self.driver.decide(self.cache, self.i)
            self.cache.access(self.request_at(self.i))
            if self.driver:
                self.driver.note_request(self.keys[self.i])
            self.i += 1
            if time.perf_counter() > deadline:
                self.acc = 0.0
                break
        if self.i >= self.n:
            self.finish()
        self.sync_comparison(deadline)

    def finish(self):
        if not self.done:
            self.cache.end_trace()   # flush leftover dirty blocks into the totals
            self.done = True
            self.paused = True

    def advance(self, dt: float):
        if not self.sync_comparison(time.perf_counter() + MAX_STEP_SECONDS):
            self.acc = 0.0
            return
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
        elif key == pygame.K_g:
            self.graph = (self.graph + 1) % len(GRAPHS)
        elif key == pygame.K_b:
            self.compare_open = not self.compare_open
        elif key == pygame.K_m:
            self.compare_metric = (self.compare_metric + 1) % len(COMPARE_METRICS)
        elif key == pygame.K_f:
            self.cache.flush_all()
        elif key == pygame.K_r:
            self.reset()
        return True

    def handle_click(self, pos):
        for rect, action in self.hitboxes:
            if rect.collidepoint(pos):
                action()
                return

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


    def tabs(self, screen, x, y, labels, selected, select) -> int:
        """A row of clickable tabs; `select(index)` is called on click. Returns
        the x position after the last tab."""
        for k, label in enumerate(labels):
            r = pygame.Rect(x, y, self.fonts.get(12).size(label)[0] + 16, 18)
            pygame.draw.rect(screen, (70, 80, 108) if k == selected else (36, 40, 52), r,
                             border_radius=4)
            self.text(screen, label, r.center, 12, TEXT if k == selected else MUTED, center=True)
            self.hitboxes.append((r, lambda k=k: select(k)))
            x = r.right + 6
        return x

    def draw(self, screen, mouse):
        w, h = screen.get_size()
        panel_w = max(260, min(340, w // 4))
        bottom_h = max(170, min(250, h // 4 + 10))
        top_h = 44
        screen.fill(BG)
        main = pygame.Rect(10, top_h + 6, w - panel_w - 30, h - top_h - bottom_h - 22)
        self.hitboxes = []
        self.model.prune_flashes()
        self.draw_request_strip(screen, pygame.Rect(10, 6, main.w, top_h - 6))
        hover = None
        if self.compare_open:
            self.draw_comparison(screen, main)
        else:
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
            age = self.model.age(entry)
            return lerp((90, 190, 230), (30, 45, 75), age / max(1, 2 * self.capacity))
        top = math.log1p(self.model.max_freq)
        return lerp((40, 60, 95), (255, 210, 90), math.log1p(entry["freq"]) / max(top, 1e-9))

    def draw_cache(self, screen, rect, mouse):
        m = self.model
        victim_y, caption_y = rect.bottom - 36, rect.bottom - 17
        rect = pygame.Rect(rect.x, rect.y, rect.w, rect.h - 42)   # room for the captions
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

        victim = m.victim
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
                self.draw_block_label(screen, r, entry, entry["key"] == victim)

        for slot, kinds in m.flashes.items():
            r = cell_rect(slot)
            for kind, ring in RING_COLORS.items():
                s = m.flash_strength(slot, kind)
                if s > 0:
                    width = max(1, cell // 8)
                    pygame.draw.rect(screen, lerp(EMPTY, ring, s), r, width, border_radius=radius)

        if victim is not None:
            pygame.draw.rect(screen, VICTIM, cell_rect(m.slot_of[victim]),
                             max(2, cell // 14) + 1, border_radius=radius)
        if self.i < self.n and self.keys[self.i] in m.slot_of:
            pygame.draw.rect(screen, (120, 190, 255), cell_rect(m.slot_of[self.keys[self.i]]),
                             max(1, cell // 14) + 1, border_radius=radius)    # next request
        if m.last_key in m.slot_of:
            pygame.draw.rect(screen, (255, 255, 255), cell_rect(m.slot_of[m.last_key]),
                             max(1, cell // 14) + 1, border_radius=radius)    # current request

        if not lay.fits:
            self.text(screen, "capacity larger than window: grid clipped", (rect.x + 8, rect.y + 6),
                      13, RING_COLORS["evict"])
        repl = self.cache.replacement
        if victim is None:
            note = f"no eviction candidate yet: {self.capacity - len(m.slot_of):,} free slots"
        else:
            note = f"{repl} victim: {victim} — {VICTIM_REASONS[repl]}"
        self.text(screen, note, (rect.x + 8, victim_y), 13, MUTED if victim is None else VICTIM)
        self.text(screen, f"{self.capacity:,} blocks · colour: {COLOR_MODES[self.color_mode]}",
                  (rect.right - 8, victim_y), 12, MUTED, right=True)
        lx = rect.x + 8
        for name, col, ring in (("hit", FLASH_COLORS["hit"], False), ("miss/insert", (250, 250, 250), False),
                                ("evicted", RING_COLORS["evict"], True), ("WT write", RING_COLORS["wt"], True),
                                ("flush", RING_COLORS["flush"], True), ("current", (255, 255, 255), True),
                                ("next", (120, 190, 255), True), ("victim", VICTIM, True)):
            pygame.draw.rect(screen, col, (lx, caption_y + 2, 11, 11), 0 if not ring else 2)
            lx += 16 + self.text(screen, name, (lx + 16, caption_y), 12, MUTED).w + 10

        mx, my = mouse
        if plate.collidepoint(mx, my):
            slot = m.slot_at((mx - ox) // cell, (my - oy) // cell, lay)
            if slot is not None and m.slots[slot] is not None:
                return m.slots[slot]
        return None

    def draw_block_label(self, screen, r, entry, is_victim):
        """Text inside a block; shows as much as the cell size allows."""
        cell = r.w
        ink = (10, 12, 18) if entry["dirty"] else (245, 247, 252)
        if cell < 52:
            self.text(screen, entry["key"], r.center, cell // 3, ink, center=True)
            return
        state = "VICTIM" if is_victim else ("Dirty" if entry["dirty"] else "Clean")
        small = max(9, min(13, cell // 6))
        rows = ((entry["key"], max(12, min(19, cell // 4)), 0.20),
                (f"Freq {entry['freq']}", small, 0.45),
                (f"Age {self.model.age(entry)}", small, 0.64),
                (state, small, 0.83))
        for k, (s, size, frac) in enumerate(rows):
            center = (r.centerx, r.y + int(cell * frac))
            color = ink
            if is_victim and k == 3:
                band = pygame.Rect(r.x + 3, center[1] - small // 2 - 2, r.w - 6, small + 4)
                pygame.draw.rect(screen, VICTIM, band, border_radius=3)
                color = (10, 12, 18)
            self.text(screen, s, center, size, color, center=True)

    def draw_tooltip(self, screen, entry, mouse):
        lines = [f"key {entry['key']}", f"{'DIRTY' if entry['dirty'] else 'clean'}",
                 f"accesses {entry['freq']}", f"age {self.model.age(entry)}",
                 f"last access #{entry['last_access']}", f"inserted #{entry['inserted']}"]
        if entry["key"] == self.model.victim:
            lines.append("next eviction victim")
        box = pygame.Rect(0, 0, 190, 8 + 18 * len(lines))
        box.topleft = (mouse[0] + 14, mouse[1] + 14)
        box.clamp_ip(screen.get_rect())
        pygame.draw.rect(screen, (12, 14, 20), box, border_radius=6)
        pygame.draw.rect(screen, MUTED, box, 1, border_radius=6)
        for k, line in enumerate(lines):
            self.text(screen, line, (box.x + 8, box.y + 5 + 18 * k), 14)

    def draw_comparison(self, screen, rect):
        pygame.draw.rect(screen, PANEL, rect, border_radius=8)
        x, y = rect.x + 14, rect.y + 12
        self.text(screen, "baseline comparison: fixed policies on the same trace", (x, y), 16)
        self.tabs(screen, x, y + 28, [m[1] for m in COMPARE_METRICS], self.compare_metric,
                  lambda k: setattr(self, "compare_metric", k))
        comp = self.comparison
        if comp.position < self.i:
            self.text(screen, f"catching up: {comp.position:,} / {self.i:,} requests"
                      " (playback waits)", (x, y + 56), 14, MUTED)
            return
        status = "complete trace, after final flush" if comp.finished else "so far"
        self.text(screen, f"after {self.i:,} requests · {status}", (x, y + 54), 12, MUTED)

        key, _, higher, fmt = COMPARE_METRICS[self.compare_metric]
        rows = [(f"{r}+{w}", POLICY_COLORS[(r, w)], v) for (r, w), v in comp.results().items()]
        rows.append(("your run", TEXT, policy_metrics(self.cache)))

        def pending_part(v):
            """Share of the value that comes from writes not yet flushed."""
            if key == "backing_writes":
                return v["pending_writes"]
            cost = v["pending_writes"] * self.cache.cost_model.backing_write_cost
            if key == "total_cost":
                return cost
            if key == "avg_latency" and v["requests"]:
                return cost / v["requests"]
            return 0

        # policy_metrics' latency and cost already include pending writes; the
        # backing write count does not.
        totals = [v[key] + (v["pending_writes"] if key == "backing_writes" else 0)
                  for _, _, v in rows]
        top = 1.0 if key == "hit_rate" else max(max(totals), 1e-9)
        best = (max if higher else min)(totals[:-1])       # among the fixed policies
        row_h = max(20, min(46, (rect.h - 128) // len(rows)))
        bar_x = x + 100
        bar_w = max(40, rect.w - 128 - 250)
        for k, ((name, color, v), total) in enumerate(zip(rows, totals)):
            ry = y + 76 + k * row_h + (10 if name == "your run" else 0)
            self.text(screen, name, (x, ry + 2), 14)
            solid = total - pending_part(v)
            pygame.draw.rect(screen, (36, 40, 52), (bar_x, ry, bar_w, row_h - 8))
            pygame.draw.rect(screen, lerp(PANEL, color, 0.45),
                             (bar_x, ry, int(bar_w * total / top), row_h - 8))
            pygame.draw.rect(screen, color, (bar_x, ry, int(bar_w * solid / top), row_h - 8))
            if key == "backing_writes" and v["pending_writes"]:
                value = f"{v[key]:,} (+{v['pending_writes']:,} pending)"
            else:
                value = fmt.format(total)
            if self.i and name != "your run" and math.isclose(total, best):
                value += "  best"
            self.text(screen, value, (bar_x + bar_w + 10, ry + 2), 14)
        if key != "hit_rate":
            self.text(screen, "lighter segment = dirty blocks not yet written back"
                      " (ranking includes them)", (x, rect.bottom - 20), 12, MUTED)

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
        tw, th = (rect.w - 36) // 2, 44
        for k, (label, value) in enumerate(tiles):
            r = pygame.Rect(x + (k % 2) * (tw + 12), y + 108 + (k // 2) * (th + 6), tw, th)
            self.tile(screen, r, label, value)

        keys = ("space pause · >/N step", "up/down speed · C colour",
                "1 LRU 2 LFU 3 FIFO · 4 WT 5 WB", "G graph · B compare · M metric",
                "F flush · R reset · Esc quit")
        ky = rect.bottom - 8 - 16 * len(keys)
        for k, line in enumerate(keys):
            self.text(screen, line, (x, ky + k * 16), 12, MUTED)
        top = y + 108 + 5 * (th + 6) + 4
        self.draw_event_log(screen, pygame.Rect(x, top, rect.w - 24, ky - top - 6))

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

    def draw_event_log(self, screen, rect):
        """The next request, then as many recent events as fit (newest at the bottom)."""
        if self.i < self.n:
            key, op = self.keys[self.i], self.ops[self.i]
            outcome = "will HIT" if key in self.model.slot_of else "will MISS"
            upcoming = f"next: {'READ' if op == 'R' else 'WRITE'} {key} · {outcome}"
        else:
            upcoming = "next: end of trace"
        self.text(screen, upcoming, (rect.x, rect.y), 13, (120, 190, 255))
        self.text(screen, "event log", (rect.x, rect.y + 22), 12, MUTED)

        fitting, used = [], 0
        for entry in reversed(self.model.log):
            lines = self.wrap(entry.detail, 12, rect.w - 8)
            height = 17 + 14 * len(lines) + 5
            if used + height > rect.h - 40:
                break
            used += height
            fitting.append((entry, lines, height))
        y = rect.y + 40
        for k, (entry, lines, height) in enumerate(reversed(fitting)):
            if k == len(fitting) - 1:                # highlight the newest
                pygame.draw.rect(screen, (40, 45, 60), (rect.x - 4, y - 2, rect.w + 8, height - 2),
                                 border_radius=4)
            number = self.text(screen, f"#{entry.number}", (rect.x, y), 12, MUTED)
            self.text(screen, entry.title, (number.right + 8, y), 13, LOG_COLORS[entry.kind])
            for j, line in enumerate(lines):
                self.text(screen, line, (rect.x + 6, y + 17 + 14 * j), 12, MUTED)
            y += height

    def draw_bottom(self, screen, rect):
        pygame.draw.rect(screen, PANEL, rect, border_radius=8)
        inner = rect.inflate(-20, -16)
        strip_h = 22
        chart = pygame.Rect(inner.x, inner.y + 22, inner.w, inner.h - 22 - 2 * (strip_h + 18))
        field, _, caption, color, is_ratio = GRAPHS[self.graph]
        end = self.tabs(screen, inner.x, inner.y - 2, [g[1] for g in GRAPHS], self.graph,
                        lambda k: setattr(self, "graph", k))
        history = self.model.history
        values = [getattr(p, field) for p in history]
        peak = max(values, default=0.0)
        top = 1.0 if is_ratio else max(peak * 1.1, 1e-9)

        def fmt(v):
            if is_ratio:
                return f"{v:.1%}"
            return f"{v:,.2f}" if v < 10 else f"{v:,.1f}"

        scale = "" if is_ratio or not peak else f" · axis max {fmt(top)}"
        self.text(screen, f"{caption}: {fmt(getattr(self.model.sample(), field))}{scale}",
                  (end + 8, inner.y), 12, MUTED)
        pygame.draw.rect(screen, (22, 25, 33), chart)
        for frac in (0.25, 0.5, 0.75):
            gy = chart.bottom - int(chart.h * frac)
            pygame.draw.line(screen, (40, 44, 56), (chart.x, gy), (chart.right, gy))
        if len(values) > 1 and self.n:
            pts = [(chart.x + chart.w * p.requests / self.n, chart.bottom - chart.h * v / top)
                   for p, v in zip(history, values)]
            pygame.draw.lines(screen, color, False, pts, 2)

        py = chart.bottom + 16
        label = self.text(screen, "policy over time", (inner.x, chart.bottom + 2), 12, MUTED)
        lx = label.right + 16
        for pol, col in POLICY_COLORS.items():
            pygame.draw.rect(screen, col, (lx, chart.bottom + 4, 10, 10), border_radius=2)
            lx = self.text(screen, f"{pol[0]}+{pol[1]}", (lx + 14, chart.bottom + 2),
                           12, MUTED).right + 10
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
    p.add_argument("--capacity", type=int, help="cache size in blocks (default 64, or the "
                   "training capacity with --agent)")
    p.add_argument("--agent", help="trained tabular agent .npz; it picks the policy each window")
    p.add_argument("--window", type=int, help="requests per agent decision (default: the "
                   "training window, else 1000)")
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
    driver = None
    saved = read_settings(args.agent) if args.agent else {}
    if args.capacity is None:
        args.capacity = saved.get("capacity", 64)
    if args.agent:
        driver = AgentDriver(args.agent, args.window or saved.get("window", 1000), args.capacity)
        args.replacement, args.write_policy = "LRU", "WT"   # CacheEnv's initial action
    pygame.init()
    w, h = (int(v) for v in args.size.lower().split("x"))
    screen = pygame.display.set_mode((w, h), pygame.RESIZABLE)
    pygame.display.set_caption("SPARC cache visualizer")
    speed_index = min(range(len(SPEEDS)), key=lambda k: abs(SPEEDS[k] - args.speed))
    viewer = Viewer(trace, args.capacity, args.replacement, args.write_policy, speed_index, driver)
    viewer.paused = args.frames is None
    clock = pygame.time.Clock()
    frame, running = 0, True
    while running:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                running = False
            elif ev.type == pygame.KEYDOWN:
                running = viewer.handle_key(ev.key) and running
            elif ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
                viewer.handle_click(ev.pos)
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
