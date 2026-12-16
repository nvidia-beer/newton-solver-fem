# SPDX-License-Identifier: Apache-2.0
"""Parallel CPU contact work for the Apple Silicon solver.

Warp executes a CPU launch serially. Record independent launches on the calling
thread, then run their native loops concurrently. In particular, CPU atomics
are *not* synchronization between launches: each worker needs private reductions.
"""

import os
from concurrent.futures import ThreadPoolExecutor, wait

import warp as wp

WORKERS = min(8, os.cpu_count() or 1)
# Threads start on the first submission. Share them across topology rebuilds.
_pool = ThreadPoolExecutor(max_workers=max(1, WORKERS - 1), thread_name_prefix="fem-contact")


def run(commands, finish):
    """Join all workers before reducing their results or propagating an exception."""
    futures = [_pool.submit(command.launch) for command in commands[1:]]
    try:
        commands[0].launch()
    finally:
        wait(futures)
    for future in futures:
        future.result()
    finish.launch()


def record_pairs(kernel, inputs, partial, reduction, target):
    """Record one serial loop per list partition, followed by a reduction that resets the scratch."""
    workers = len(partial)
    commands = [
        wp.launch(kernel, 1, [*inputs, i, workers, partial[i]], device="cpu", record_cmd=True) for i in range(workers)
    ]
    finish = wp.launch(reduction, len(target), [partial, target], device="cpu", record_cmd=True)
    return commands, finish


@wp.func
def partition(count: int, worker: int, workers: int):
    """Consecutive, balanced ranges even when count * workers would overflow int32."""
    if workers == 1:
        return 0, count
    size, extra = count // workers, count % workers
    first = worker * size + wp.min(worker, extra)
    return first, first + size + int(worker < extra)


@wp.kernel(enable_backward=False)
def reduce_fractions(partial: wp.array2d[float], fraction: wp.array[float]):
    node = wp.tid()
    value = fraction[node]
    for worker in range(partial.shape[0]):
        value = wp.min(value, partial[worker, node])
        partial[worker, node] = 1.0
    fraction[node] = value
