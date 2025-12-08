from __future__ import annotations

import argparse
import csv
import bisect
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple


# --- Strategy interfaces -------------------------------------------------- #

class InsertionStrategy:
    """Chooses where to insert the next item (0..len(items))."""

    def choose_index(self, items: Sequence[int], dividers: Sequence[int], step: int) -> int:  # noqa: D401
        raise NotImplementedError

    def note_step_complete(self) -> None:
        """Hook for strategies that want to update internal state each step."""
        return


class DivisionStrategy:
    """Chooses where to place a divider inside a too-long segment."""

    def choose_divider(
        self, segment_start: int, segment_end: int, max_run: int, items: Sequence[int]
    ) -> int:  # noqa: D401
        raise NotImplementedError

    # Optional hooks for deferred strategies.
    def defer_division(self) -> bool:
        """Whether immediate division should be skipped."""
        return False

    def should_apply_deferred(self, insertion_strategy: InsertionStrategy) -> bool:
        return False

    def apply_deferred(self, layout: "Layout", max_run: int) -> None:
        return


# --- Concrete strategies -------------------------------------------------- #


@dataclass
class EvenRandomHammerInsertion(InsertionStrategy):
    """Pick a random rank, then reuse it for h steps."""

    h: int
    rng: random.Random
    _remaining: int = 0
    _current_rank: Optional[int] = None

    def choose_index(self, items: Sequence[int], dividers: Sequence[int], step: int) -> int:
        if self._remaining == 0 or self._current_rank is None:
            self._current_rank = self.rng.randrange(len(items) + 1)
            self._remaining = self.h
        # Clamp in case the list grew since the rank was chosen.
        index = min(self._current_rank, len(items))
        return index

    def note_step_complete(self) -> None:
        if self._remaining > 0:
            self._remaining -= 1


class MiddleDivision(DivisionStrategy):
    """Place a divider in the middle of the first (B+1) items, rounded down."""

    def choose_divider(
        self, segment_start: int, segment_end: int, max_run: int, items: Sequence[int]
    ) -> int:
        split_offset = (max_run + 1) // 2
        return segment_start + split_offset


class DeferredMiddleDivision(MiddleDivision):
    """
    Defer inserting dividers until an insertion hammer completes, then split
    each overfull segment into the minimal number of evenly sized pieces.
    """

    def choose_divider(
        self, segment_start: int, segment_end: int, max_run: int, items: Sequence[int]
    ) -> int:
        length = segment_end - segment_start
        return segment_start + length // 2

    def defer_division(self) -> bool:
        return True

    def should_apply_deferred(self, insertion_strategy: InsertionStrategy) -> bool:
        if isinstance(insertion_strategy, EvenRandomHammerInsertion):
            return insertion_strategy._remaining == 0
        return False

    def apply_deferred(self, layout: "Layout", max_run: int) -> None:
        while True:
            segment = layout.first_violating_segment(max_run)
            if not segment:
                return
            start, end = segment
            for divider_pos in self._balanced_dividers(start, end, max_run):
                layout.add_divider(divider_pos)

    def _balanced_dividers(self, segment_start: int, segment_end: int, max_run: int) -> List[int]:
        """
        Return divider positions that split the segment into the minimal number
        of pieces whose lengths differ by at most 1 and are <= max_run.
        """
        length = segment_end - segment_start
        if length <= max_run:
            return []

        parts = (length + max_run - 1) // max_run  # minimal piece count
        base = length // parts
        remainder = length % parts  # first 'remainder' pieces get +1

        dividers: List[int] = []
        pos = segment_start
        for i in range(parts - 1):
            piece_len = base + (1 if i < remainder else 0)
            pos += piece_len
            dividers.append(pos)
        return dividers


# --- Core simulation ------------------------------------------------------ #


@dataclass
class Layout:
    """Items plus divider positions expressed as indices between items."""

    items: List[int]
    dividers: List[int]

    def insert_item(self, index: int, value: int) -> None:
        """Insert the item and shift divider indices after the insertion point."""
        self.items.insert(index, value)
        # Update divider positions in-place to avoid rebuilding the list.
        for i, pos in enumerate(self.dividers):
            if pos >= index:
                self.dividers[i] = pos + 1

    def first_violating_segment(self, max_run: int) -> Optional[Tuple[int, int]]:
        """Return the first [start, end) segment whose length exceeds max_run."""
        prev = 0
        for split in self.dividers:
            if split - prev > max_run:
                return prev, split
            prev = split
        end = len(self.items)
        if end - prev > max_run:
            return prev, end
        return None

    def add_divider(self, position: int) -> None:
        """Insert a divider between items[position - 1] and items[position]."""
        if position <= 0 or position >= len(self.items):
            return
        if position not in self.dividers:
            bisect.insort(self.dividers, position)

    def render(self) -> str:
        if not self.items:
            return "<empty>"
        divider_set = set(self.dividers)
        tokens = []
        for i, value in enumerate(self.items):
            tokens.append(str(value))
            if i + 1 in divider_set:
                tokens.append("|")
        return " ".join(tokens)


@dataclass
class Simulation:
    max_run: int
    insertion_strategy: InsertionStrategy
    division_strategy: DivisionStrategy
    layout: Layout
    _next_item_id: int = 0

    def step(self, step_number: int) -> None:
        insert_at = self.insertion_strategy.choose_index(
            self.layout.items, self.layout.dividers, step_number
        )
        self.layout.insert_item(insert_at, self._next_item_id)
        self._next_item_id += 1

        if not self.division_strategy.defer_division():
            while True:
                segment = self.layout.first_violating_segment(self.max_run)
                if not segment:
                    break
                start, end = segment
                divider_pos = self.division_strategy.choose_divider(
                    start, end, self.max_run, self.layout.items
                )
                self.layout.add_divider(divider_pos)

        self.insertion_strategy.note_step_complete()

        if self.division_strategy.defer_division() and self.division_strategy.should_apply_deferred(
            self.insertion_strategy
        ):
            self.division_strategy.apply_deferred(self.layout, self.max_run)

    def fullness(self) -> float:
        effective_dividers = 1 + len(self.layout.dividers)
        return len(self.layout.items) / (effective_dividers * self.max_run)

    def run(self, steps: int) -> Iterable[Tuple[int, str, float]]:
        for i in range(steps):
            self.step(i)
            yield i + 1, self.layout.render(), self.fullness()

    def average_fullness_only(self, steps: int) -> float:
        """Run steps without string rendering, returning the mean fullness."""
        total = 0.0
        for i in range(steps):
            self.step(i)
            total += self.fullness()
        return total / steps if steps else 0.0


# --- CLI ------------------------------------------------------------------ #


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Simulate item insertion with dividers.")
    parser.add_argument("--steps", type=int, default=12, help="Number of insertion steps to run.")
    parser.add_argument("--max-run", type=int, default=4, help="Maximum items allowed per segment (B).")
    parser.add_argument(
        "--hammer",
        type=int,
        default=3,
        help="Number of steps to reuse a chosen insertion rank (h).",
    )
    parser.add_argument(
        "--deferred-division",
        action="store_true",
        help="Use deferred even splitting (insert dividers after each hammer completes).",
    )
    parser.add_argument("--seed", type=int, default=None, help="Random seed for reproducibility.")
    parser.add_argument(
        "--sweep-h",
        action="store_true",
        help="Sweep h from 1..B, output CSV and SVG of average fullness, and skip per-step logging.",
    )
    parser.add_argument(
        "--output-prefix",
        default="sweep_h",
        help="Filename prefix for sweep outputs (CSV and SVG).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of worker processes for sweep mode (1 runs serially).",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=1,
        help="When sweeping h, perform this many runs per h and aggregate min/max/mean.",
    )
    parser.add_argument(
        "--sweep-max-h",
        type=int,
        default=None,
        help="Upper bound (inclusive) for h during sweep. Default: B/2; set to B to sweep full range.",
    )
    parser.add_argument(
        "--sweep-min-h",
        type=int,
        default=1,
        help="Lower bound (inclusive) for h during sweep. Default: 1.",
    )
    parser.add_argument(
        "--sweep-step-h",
        type=int,
        default=1,
        help="Step size when sweeping h. Default: 1.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.sweep_h:
        if args.sweep_min_h < 1:
            print("--sweep-min-h must be at least 1.", file=sys.stderr)
            raise SystemExit(2)
        if args.sweep_step_h < 1:
            print("--sweep-step-h must be at least 1.", file=sys.stderr)
            raise SystemExit(2)
        sweep_max_h = args.sweep_max_h if args.sweep_max_h is not None else max(1, args.max_run // 2)
        if args.sweep_min_h > sweep_max_h:
            print("--sweep-min-h cannot be greater than --sweep-max-h.", file=sys.stderr)
            raise SystemExit(2)
        sweep_results = sweep_h_range(
            max_run=args.max_run,
            steps=args.steps,
            seed=args.seed,
            output_prefix=args.output_prefix,
            runs=args.runs,
            workers=args.workers,
            deferred=args.deferred_division,
            h_min=args.sweep_min_h,
            h_max=sweep_max_h,
            h_step=args.sweep_step_h,
        )
        print(f"Wrote CSV to {sweep_results.csv_path}")
        print(f"Wrote SVG plot to {sweep_results.svg_path}")
        for h, mean_f, min_f, max_f in sweep_results.data:
            print(f"h={h:02d} | mean F={mean_f:.3f} min F={min_f:.3f} max F={max_f:.3f}")
        return

    step_results, average_fullness = run_single_simulation(
        steps=args.steps,
        max_run=args.max_run,
        hammer=args.hammer,
        seed=args.seed,
        deferred=args.deferred_division,
    )
    for step_number, snapshot, fullness in step_results:
        print(f"Step {step_number:02d}: {snapshot} | F={fullness:.3f}")

    print(f"Average F over {len(step_results)} steps: {average_fullness:.3f}")


def run_single_simulation(
    *,
    steps: int,
    max_run: int,
    hammer: int,
    seed: Optional[int],
    collect_snapshots: bool = True,
    deferred: bool = False,
) -> Tuple[List[Tuple[int, str, float]], float]:
    rng = random.Random(seed)
    insertion = EvenRandomHammerInsertion(h=hammer, rng=rng)
    division: DivisionStrategy = DeferredMiddleDivision() if deferred else MiddleDivision()
    layout = Layout(items=[], dividers=[])
    sim = Simulation(
        max_run=max_run,
        insertion_strategy=insertion,
        division_strategy=division,
        layout=layout,
    )
    if collect_snapshots:
        step_results = list(sim.run(steps))
        average_fullness = (
            sum(f for _, _, f in step_results) / len(step_results) if step_results else 0.0
        )
        return step_results, average_fullness

    average_fullness = sim.average_fullness_only(steps)
    return [], average_fullness


@dataclass
class SweepResult:
    data: List[Tuple[int, float, float, float]]
    csv_path: Path
    svg_path: Path


def sweep_h_range(
    *,
    max_run: int,
    steps: int,
    seed: Optional[int],
    output_prefix: str,
    runs: int,
    workers: int,
    deferred: bool,
    h_min: int,
    h_max: int,
    h_step: int,
) -> SweepResult:
    jobs = [
        (h, max_run, steps, seed, runs, deferred)
        for h in range(max(1, h_min), h_max + 1, h_step)
    ]
    results: List[Tuple[int, float, float, float]]
    total_jobs = len(jobs)
    if total_jobs:
        _print_progress(0, total_jobs, label="sweep")
    if workers and workers > 1:
        try:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                results = []
                for res in pool.map(_compute_h_stats, jobs):
                    results.append(res)
                    _print_progress(len(results), total_jobs, label="sweep")
        except Exception as exc:  # fall back if the environment disallows forking/spawning
            print(f"[warn] Parallel sweep disabled ({exc}); running serially.", file=sys.stderr)
            results = []
            for job in jobs:
                results.append(_compute_h_stats(job))
                _print_progress(len(results), total_jobs, label="sweep")
    else:
        results = []
        for job in jobs:
            results.append(_compute_h_stats(job))
            _print_progress(len(results), total_jobs, label="sweep")
    if total_jobs:
        _print_progress(total_jobs, total_jobs, label="sweep")
        sys.stderr.write("\n")

    csv_path = Path(f"{output_prefix}.csv")
    write_csv(results, csv_path)
    svg_path = Path(f"{output_prefix}.svg")
    # Use the mean values for the plot.
    mean_data = [(h, mean_f) for h, mean_f, _, _ in results]
    h_values = [h for h, _ in mean_data]
    h_plot_min = min(h_values) if h_values else 1
    h_plot_max = max(h_values) if h_values else 1
    write_svg_line_chart(mean_data, svg_path, h_min=h_plot_min, h_max=h_plot_max)
    return SweepResult(data=results, csv_path=csv_path, svg_path=svg_path)


def write_csv(data: List[Tuple[int, float, float, float]], path: Path) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["hammer_h", "mean_fullness", "min_fullness", "max_fullness"])
        writer.writerows(data)


def write_svg_line_chart(
    data: List[Tuple[int, float]],
    path: Path,
    *,
    width: int = 720,
    height: int = 420,
    margin: int = 50,
    h_min: int,
    h_max: int,
) -> None:
    if not data:
        path.write_text("<svg xmlns='http://www.w3.org/2000/svg'/>", encoding="ascii")
        return

    y_max = max(avg for _, avg in data)
    y_max = max(y_max, 1e-6) * 1.05

    def scale_x(h: int) -> float:
        if h_min == h_max:
            return margin + (width - 2 * margin) / 2
        return margin + (h - h_min) * (width - 2 * margin) / (h_max - h_min)

    def scale_y(value: float) -> float:
        return height - margin - value * (height - 2 * margin) / y_max

    points = " ".join(f"{scale_x(h):.1f},{scale_y(avg):.1f}" for h, avg in data)
    circles = "\n".join(
        f"<circle cx='{scale_x(h):.1f}' cy='{scale_y(avg):.1f}' r='4' fill='#1f77b4' />"
        for h, avg in data
    )
    labels = "\n".join(
        f"<text x='{scale_x(h):.1f}' y='{scale_y(avg)-8:.1f}' font-size='12' text-anchor='middle' fill='#1f77b4'>{avg:.2f}</text>"
        for h, avg in data
    )

    svg = f"""<svg xmlns='http://www.w3.org/2000/svg' width='{width}' height='{height}' viewBox='0 0 {width} {height}'>
  <style>
    text {{ font-family: Arial, sans-serif; }}
  </style>
  <rect x='0' y='0' width='{width}' height='{height}' fill='#fafafa' stroke='none' />
  <line x1='{margin}' y1='{height - margin}' x2='{width - margin}' y2='{height - margin}' stroke='#444' stroke-width='1.5' />
  <line x1='{margin}' y1='{height - margin}' x2='{margin}' y2='{margin}' stroke='#444' stroke-width='1.5' />
  <text x='{width/2:.1f}' y='{height - margin/2:.1f}' text-anchor='middle' font-size='14'>h (hammer length)</text>
  <text x='{margin/2:.1f}' y='{margin/2:.1f}' text-anchor='middle' font-size='14' transform='rotate(-90 {margin/2:.1f},{margin/2:.1f})'>average fullness</text>
  <polyline points='{points}' fill='none' stroke='#1f77b4' stroke-width='2.5' />
  {circles}
  {labels}
</svg>
"""
    path.write_text(svg, encoding="ascii")


def _compute_h_stats(job: Tuple[int, int, int, Optional[int], int, bool]) -> Tuple[int, float, float, float]:
    h, max_run, steps, seed, runs, deferred = job
    run_values: List[float] = []
    for r in range(runs):
        run_seed = derive_seed(seed, h, r)
        _, avg = run_single_simulation(
            steps=steps,
            max_run=max_run,
            hammer=h,
            seed=run_seed,
            collect_snapshots=False,
            deferred=deferred,
        )
        run_values.append(avg)
    mean_f = sum(run_values) / len(run_values) if run_values else 0.0
    min_f = min(run_values) if run_values else 0.0
    max_f = max(run_values) if run_values else 0.0
    return h, mean_f, min_f, max_f


def _print_progress(done: int, total: int, *, label: str) -> None:
    if total <= 0:
        return
    pct = 100.0 * done / total
    bar_len = 24
    filled = int(bar_len * done / total)
    bar = "#" * filled + "-" * (bar_len - filled)
    sys.stderr.write(f"\r[{bar}] {pct:5.1f}% ({done}/{total}) {label}")
    sys.stderr.flush()


def derive_seed(base_seed: Optional[int], h: int, run_index: int) -> Optional[int]:
    """
    Return a distinct seed per (h, run_index). If base_seed is provided, the
    mapping is deterministic; otherwise a system-random seed is generated.
    """
    if base_seed is None:
        return random.SystemRandom().randrange(0, 2**63)
    return (base_seed * 1_000_003 + h * 1_009 + run_index) % (2**63)


if __name__ == "__main__":
    main()
