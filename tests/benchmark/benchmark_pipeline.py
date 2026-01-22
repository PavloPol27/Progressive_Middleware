from __future__ import annotations
import asyncio, json, time, os, math, statistics as stats
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List, Literal, Optional, Dict, Any, Tuple
import logging

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

import psutil
import pyarrow as pa
import sys
root = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
sys.path.insert(0, os.path.join(root, "src"))

print (sys.path)
from progressive_middleware.core.progressive_streamer import ProgressiveStreamer
from progressive_middleware.core.middleware import Middleware
from progressive_middleware.core.timed_window_manager import TimedWindowManager
from progressive_middleware.core.chunk_sliding_buffer import ChunkSlidingBufferManager

try:
    from progressive_middleware.core.row_sliding_buffer import RowSlidingBufferManager
except Exception:
    RowSlidingBufferManager = None


class SimulatedNetworkMiddleware(Middleware):
    def __init__(self, *args, rows_per_sec: float = 200_000.0, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.rows_per_sec = float(rows_per_sec)
        self._sleep_total = 0.0

    async def _sleep_rows(self, rows: int) -> None:
        if self.rows_per_sec > 0 and rows > 0:
            s = rows / self.rows_per_sec
            self._sleep_total += s
            await asyncio.sleep(s)

    async def _throttle_to_rows_per_sec(self, rows: int, read_elapsed: float) -> None:
        if self.rows_per_sec <= 0 or rows <= 0:
            return
        target = rows / self.rows_per_sec
        to_sleep = target - read_elapsed
        if to_sleep > 0:
            self._sleep_total += to_sleep
            await asyncio.sleep(to_sleep)

    async def _open_and_read_first(self, rid: int, url: str,
                                   convert_opts: pa.csv.ConvertOptions,
                                   skip_header: int = 1) -> Tuple[int, pa.csv.CSVStreamingReader, pa.RecordBatch]:
        t0 = time.perf_counter()
        rid, reader, chunk = await super()._open_and_read_first(rid, url, convert_opts, skip_header)
        read_elapsed = time.perf_counter() - t0
        await self._throttle_to_rows_per_sec(chunk.num_rows, read_elapsed)
        return rid, reader, chunk

    def _safe_read(self, reader):
        return super()._safe_read(reader)

    async def stream_next_chunks(self, readers: Dict[int, pa.csv.CSVStreamingReader],
                                queue: asyncio.Queue, deadline: float = 5.0) -> None:
        from collections import deque
        ids = deque(sorted(readers))
        reader_done = set()
        while True:
            if len(reader_done) == len(readers):
                break
            rid = ids.popleft()
            reader = readers[rid]
            t0 = time.perf_counter()
            chunk = await asyncio.to_thread(self._safe_read, reader)
            read_elapsed = time.perf_counter() - t0
            if chunk is None:
                reader_done.add(rid)
                continue
            if chunk.num_rows > 0:
                await self._throttle_to_rows_per_sec(chunk.num_rows, read_elapsed)
                await queue.put((rid, chunk))
            ids.append(rid)
        await queue.put(None)

    @property
    def network_sleep_total(self) -> float:
        return self._sleep_total


class BenchmarkStreamer(ProgressiveStreamer):
    def __init__(self, *args, rows_per_sec: float = 200_000.0,
                 strategy: Literal["windowed", "chunk_sliding_buffer", "row_sliding"] = "windowed",
                 **kwargs) -> None:
        super().__init__(*args, strategy=strategy, **kwargs)
        self._rows_per_sec = float(rows_per_sec)
        self._first_arrival_at: Optional[float] = None
        self._t0_rows: int = 0
        self._t0_chunks: int = 0
        self._net_sleep_total: float = 0.0

    async def _init_stream(self):
        queue = asyncio.Queue()
        middleware = SimulatedNetworkMiddleware(
            self.url, self.files_mix_seed, self.chunk_size,
            rows_per_sec=self._rows_per_sec
        )
        if self.strategy_name == "windowed":
            strategy = TimedWindowManager(self.t0, self.delta_t)
        elif self.strategy_name == "chunk_sliding_buffer":
            strategy = ChunkSlidingBufferManager(t0=self.t0, delta_t=self.delta_t,
                                                 seed=self.files_mix_seed)
        elif self.strategy_name == "row_sliding":
            if RowSlidingBufferManager is None:
                raise RuntimeError("RowSlidingBufferManager not found. "
                                   "Add it under progressive_middleware.core.row_sliding_buffer.")
            strategy = RowSlidingBufferManager(t0=self.t0, delta_t=self.delta_t,
                                               schema=pa.schema([]),
                                               seed=self.files_mix_seed)
        else:
            raise ValueError(f"Unknown strategy: {self.strategy_name}")

        expected_readers, unified_schema = await middleware.create_readers(queue)

        if self.strategy_name == "row_sliding":
            strategy._schema = unified_schema

        bg_task = self._start_background_streaming_task(middleware, expected_readers, queue)

        self._middleware_ref = middleware
        return queue, middleware, strategy, expected_readers, unified_schema, bg_task

    async def stream(self):
        (queue, middleware, strategy, expected_readers, unified_schema, bg_task) = await self._init_stream()

        import io
        import pyarrow.ipc as ipc
        sink_io = io.BytesIO()
        arrow_out = pa.output_stream(sink_io)
        writer = ipc.new_stream(arrow_out, unified_schema)
        last_pos = 0

        start_time = time.perf_counter()
        last_report = start_time
        rows_seen = 0

        try:
            while True:
                timeout = strategy.get_current_timeout()
                try:
                    item = await asyncio.wait_for(queue.get(), timeout=timeout)
                except asyncio.TimeoutError:
                    batches = await self._process_window_to_batches(strategy, unified_schema)
                    result = await self._write_and_yield(batches, writer, sink_io, last_pos)
                    if result is not None:
                        last_pos, data = result
                        yield data
                    continue

                if item is None:
                    break

                tag, body = item
                if tag == "__metadata__":
                    expected_readers = body["num_readers"]
                    continue

                reader_id, chunk = tag, body

                rows_seen += chunk.num_rows

                now = time.perf_counter()
                if now - last_report >= 5:
                    elapsed = now - start_time
                    rps = rows_seen / elapsed
                    logger.info(f"[THROUGHPUT] {rows_seen:,} rows in {elapsed:.2f}s = {rps:,.0f} rows/sec")
                    last_report = now

                if self._first_arrival_at is None:
                    self._first_arrival_at = now
                if (now - self._first_arrival_at) < self.t0:
                    self._t0_chunks += 1
                    self._t0_rows += chunk.num_rows

                if hasattr(strategy, "add_batch") and asyncio.iscoroutinefunction(strategy.add_batch):
                    await strategy.add_batch(reader_id, chunk)
                else:
                    strategy.add_batch(reader_id, chunk)

                if strategy.check_window_is_expired():
                    batches = await self._process_window_to_batches(strategy, unified_schema)
                    result = await self._write_and_yield(batches, writer, sink_io, last_pos)
                    if result is not None:
                        last_pos, data = result
                        yield data

            if strategy.check_window_has_batches():
                batches = await self._process_window_to_batches(strategy, unified_schema)
                result = await self._write_and_yield(batches, writer, sink_io, last_pos)
                if result is not None:
                    last_pos, data = result
                    yield data

        finally:
            if isinstance(strategy, ChunkSlidingBufferManager):
                drained = await strategy.drain_all()
                if drained:
                    table = pa.Table.from_batches([b for _, b in drained], schema=unified_schema)
                    if not table.schema.equals(unified_schema):
                        table = table.cast(unified_schema)
                    shuffled = self._shuffle_or_passthrough(table)
                    for b in shuffled.to_batches():
                        writer.write_batch(b)
            elif RowSlidingBufferManager is not None and isinstance(strategy, RowSlidingBufferManager):
                drained = await strategy.drain_all()
                if drained:
                    table = pa.Table.from_batches([b for _, b in drained], schema=unified_schema)
                    writer.write_batch(table.to_batches()[0])

            try:
                writer.close()
            except Exception:
                pass

            data_all = sink_io.getvalue()
            if len(data_all) > last_pos:
                yield data_all[last_pos:]

            await bg_task
            self._net_sleep_total = getattr(self._middleware_ref, "network_sleep_total", 0.0)

    def _shuffle_or_passthrough(self, table: pa.Table) -> pa.Table:
        from progressive_middleware.core.utils import shuffle_arrow_rows
        if self.write_mode == "direct":
            return table
        return shuffle_arrow_rows(table)

    @property
    def t0_rows(self) -> int: return self._t0_rows
    @property
    def t0_chunks(self) -> int: return self._t0_chunks
    @property
    def net_sleep_total(self) -> float: return self._net_sleep_total


class PeakMemSampler:
    def __init__(self, period_sec: float = 0.1) -> None:
        self.period = period_sec
        self._task: Optional[asyncio.Task] = None
        self._peak_rss = 0
        self._vm_total = psutil.virtual_memory().total
        self._proc = psutil.Process(os.getpid())

    async def _loop(self):
        try:
            while True:
                rss = self._proc.memory_info().rss
                self._peak_rss = max(self._peak_rss, rss)
                await asyncio.sleep(self.period)
        except asyncio.CancelledError:
            return

    async def __aenter__(self):
        self._task = asyncio.create_task(self._loop())
        return self

    async def __aexit__(self, exc_type, exc, tb):
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass

    @property
    def peak_bytes(self) -> int:
        return self._peak_rss

    @property
    def peak_pct(self) -> float:
        return 100.0 * (self._peak_rss / self._vm_total) if self._vm_total else 0.0


@dataclass
class BenchConfig:
    dataset_glob: str
    algorithms: List[Literal["TW","CS","RS"]]
    t0_values: List[float]
    delta_t_values: List[float]
    rows_per_sec: float
    chunk_size: int = 100_000
    files_mix_seed: Optional[int] = 42
    write_mode: Literal["merge_shuffle","direct"] = "merge_shuffle"
    output_json: str = "bench_results.json"


def algo_to_strategy_name(code: str) -> str:
    if code == "TW": return "windowed"
    if code == "CS": return "chunk_sliding_buffer"
    if code == "RS": return "row_sliding"
    raise ValueError(code)


def q_theoretical(algo: str, N: int, *,
                  window_rows: List[int] | None,
                  B_rows: Optional[int]) -> float:
    if N <= 0:
        return 0.0
    if algo == "TW":
        assert window_rows is not None
        return sum((w / N) ** 2 for w in window_rows)
    if algo == "CS":
        b = max(0, B_rows or 0)
        return min(1.0, b / N)
    if algo == "RS":
        b = max(0, B_rows or 0)
        return min(1.0, b / N)
    return 0.0


async def run_one(dataset_glob: str, algo: str, t0: float, dt: float,
                  rows_per_sec: float, chunk_size: int, seed: Optional[int],
                  write_mode: str) -> Dict[str, Any]:
    url = f"file://{dataset_glob}"

    strategy_name = algo_to_strategy_name(algo)
    streamer = BenchmarkStreamer(
        url=url,
        files_mix_seed=seed,
        t0=t0,
        delta_t=dt,
        chunk_size=chunk_size,
        strategy=strategy_name,
        write_mode=write_mode,
        rows_per_sec=rows_per_sec,
    )

    start = time.perf_counter()
    async with PeakMemSampler(0.1) as mem:
        async for _ in streamer.stream():
            pass
    runtime = time.perf_counter() - start

    N = streamer.total_rows
    windows = len(streamer.window_rows_counts)
    window_rows = list(streamer.window_rows_counts) if windows > 0 else []
    mean_rows_per_window = (sum(window_rows)/windows) if windows else 0
    emissions = streamer._process_window_call_count if hasattr(streamer, "_process_window_call_count") else windows

    B_rows = streamer.t0_rows
    B_ch = streamer.t0_chunks

    net_sleep = streamer.net_sleep_total

    Q = q_theoretical(algo, N, window_rows=window_rows if algo == "TW" else None,
                      B_rows=B_rows)

    result = {
        "algorithm": algo,
        "N": N,
        "t0": t0,
        "delta_t": dt,
        "rows_per_sec": rows_per_sec,
        "chunk_size": chunk_size,
        "write_mode": write_mode,
        "exec_time_sec": round(runtime, 6),
        "peak_ram_bytes": mem.peak_bytes,
        "peak_ram_pct": round(mem.peak_pct, 3),
        "windows_or_emissions": emissions,
        "mean_rows_per_window": mean_rows_per_window,
        "t0_buffer_rows": B_rows,
        "t0_buffer_chunks": B_ch,
        "buffer_pct_of_N": (100.0 * B_rows / N) if N else 0.0,
        "Q_theoretical": Q,
        "network_sleep_total_sec": round(net_sleep, 6),
        "window_rows": window_rows,
    }
    return result


async def run_grid(cfg: BenchConfig) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for algo in cfg.algorithms:
        for t0 in cfg.t0_values:
            for dt in cfg.delta_t_values:
                res = await run_one(
                    dataset_glob=cfg.dataset_glob,
                    algo=algo,
                    t0=t0,
                    dt=dt,
                    rows_per_sec=cfg.rows_per_sec,
                    chunk_size=cfg.chunk_size,
                    seed=cfg.files_mix_seed,
                    write_mode=cfg.write_mode,
                )
                out.append(res)
                print(f"[OK] {algo} t0={t0} Δt={dt} -> N={res['N']}, Q_th={res['Q_theoretical']:.4f}, "
                      f"time={res['exec_time_sec']:.3f}s, peakRAM={res['peak_ram_pct']:.2f}%")
    return out


def main():
    dataset_glob = str(Path("BenchmarkDataset").expanduser().resolve() / "*.csv.bz2")

    cfg = BenchConfig(
        dataset_glob=dataset_glob,
        algorithms=["TW","CS","RS"],
        t0_values=[0.5, 1.0, 2.0],
        delta_t_values=[0.5, 1.0],
        rows_per_sec=200_000.0,
        chunk_size=1_000_000,
        files_mix_seed=42,
        write_mode="merge_shuffle",
        output_json="bench_results.json",
    )

    results = asyncio.run(run_grid(cfg))


if __name__ == "__main__":
    main()
