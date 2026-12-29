import json
from pathlib import Path
from shutil import which
from subprocess import check_output
from threading import Event, Thread
from time import perf_counter
from types import TracebackType
from typing import Self

import psutil
import torch
from matplotlib import pyplot as plt


def sample(seconds: float) -> dict[str, float]:
    reading: dict[str, float] = {
        "seconds": seconds,
        "cpu_pct": psutil.cpu_percent(),
        "ram_gib": psutil.virtual_memory().used / 2**30,
        "disk_gib": psutil.disk_usage(".").used / 2**30,
    }
    if which("nvidia-smi"):
        rows = check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,temperature.gpu,memory.used,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=10,
        )
        for row in rows.splitlines():
            number, temp, memory, util = row.split(",")
            index = int(number)
            reading.update(
                {
                    f"gpu{index}_c": float(temp),
                    f"gpu{index}_mib": float(memory),
                    f"gpu{index}_pct": float(util),
                }
            )
    else:
        for index in range(torch.cuda.device_count()):
            reading[f"gpu{index}_mib"] = torch.cuda.memory_allocated(index) / 2**20
    return reading


class Monitor:
    def __init__(self, folder: Path) -> None:
        self.path = folder / "hardware.jsonl"
        self.stop = Event()
        self.thread = Thread(target=self._collect)
        self.start = perf_counter()

    def _record(self) -> None:
        with self.path.open("a") as log:
            print(json.dumps(sample(perf_counter() - self.start)), file=log)

    def _collect(self) -> None:
        while not self.stop.wait(1):
            self._record()

    def __enter__(self) -> Self:
        self._record()
        self.thread.start()
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        self.stop.set()
        self.thread.join()
        self._record()


def plot(folder: Path, tokens: list[int], latencies: list[float]) -> None:
    data = [json.loads(row) for row in (folder / "hardware.jsonl").read_text().splitlines()]
    fig, axes = plt.subplots(3, 2, figsize=(12, 9), layout="constrained")
    fig.suptitle("TelcoRetrieve   /   " + folder.name, fontsize=16)
    for ax, suffix, title in zip(
        axes.flat,
        ["_pct", "_mib", "_c", "_gib"],
        ["Utilization (%)", "GPU memory (MiB)", "GPU temperature (C)", "RAM and disk used (GiB)"],
    ):
        for key in data[0]:
            if key.endswith(suffix):
                ax.plot(
                    [row["seconds"] for row in data],
                    [row[key] for row in data],
                    label=key.split("_")[0].upper(),
                )
        ax.set(title=title, xlabel="Elapsed seconds")
        if ax.lines:
            ax.legend()
    for ax, values, title in zip(
        axes[2], [[float(t) for t in tokens], latencies], ["Prompt tokens", "Generation time (s)"]
    ):
        ax.bar(range(1, len(values) + 1), values, color="teal")
        ax.set(title=title, xlabel="Question")
    fig.savefig(folder / "performance.png", dpi=140)
    plt.close(fig)
