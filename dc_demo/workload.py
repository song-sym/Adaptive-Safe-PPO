from __future__ import annotations

import csv
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class Job:
    Job_ID: str
    Arrival_Time: int
    Duration: int
    Deadline: int
    CPU_Util: float
    Mem_Util: float

    @property
    def latest_start_time(self) -> int:
        return self.Deadline - self.Duration

    @property
    def is_delayable(self) -> bool:
        return self.latest_start_time > self.Arrival_Time


class RandomJobGenerator:
    """Generate one-day jobs for an online data-center scheduling episode.

    Time is represented by hourly boundaries:
    - Arrival_Time is an integer hour in [0, 23].
    - Duration is an integer number of hours.
    - Deadline is a completion deadline in [1, 24].

    The generator always enforces:
        Arrival_Time + Duration <= Deadline <= 24
    so a job never crosses the day boundary.
    """

    def __init__(
        self,
        *,
        seed: int | None = None,
        mean_jobs_per_day: int = 180,
        min_duration: int = 1,
        max_duration: int = 4,
        cpu_util_range: tuple[float, float] = (5.0, 35.0),
        mem_util_range: tuple[float, float] = (5.0, 35.0),
        delayable_probability: float = 0.65,
        deadline_slack_cap_hours: int = 24,
        deadline_mode: str = "cap",
    ) -> None:
        if mean_jobs_per_day <= 0:
            raise ValueError("mean_jobs_per_day must be positive")
        if not (0.0 <= delayable_probability <= 1.0):
            raise ValueError("delayable_probability must be in [0, 1]")
        if min_duration < 1 or max_duration < min_duration:
            raise ValueError("Duration bounds must satisfy 1 <= min <= max")
        if deadline_slack_cap_hours < 0:
            raise ValueError("deadline_slack_cap_hours must be non-negative")
        if deadline_mode not in ("cap", "fixed_slack"):
            raise ValueError("deadline_mode must be 'cap' or 'fixed_slack'")

        self.rng = random.Random(seed)
        self.mean_jobs_per_day = mean_jobs_per_day
        self.min_duration = min_duration
        self.max_duration = max_duration
        self.cpu_util_range = cpu_util_range
        self.mem_util_range = mem_util_range
        self.delayable_probability = delayable_probability
        self.deadline_slack_cap_hours = deadline_slack_cap_hours
        self.deadline_mode = deadline_mode

    def generate_day(self, *, date: str | None = None, day_index: int = 0) -> list[Job]:
        hourly_rates = self._hourly_arrival_rates()
        jobs: list[Job] = []
        next_id = 1

        for arrival_hour, rate in enumerate(hourly_rates):
            for _ in range(self._poisson(rate)):
                max_duration = min(self.max_duration, 24 - arrival_hour)
                if max_duration < self.min_duration:
                    continue

                duration = self.rng.randint(self.min_duration, max_duration)
                earliest_deadline = arrival_hour + duration

                can_be_delayable = earliest_deadline < 24
                make_delayable = (
                    can_be_delayable and self.rng.random() < self.delayable_probability
                )

                if make_delayable:
                    deadline = self.rng.randint(earliest_deadline + 1, 24)
                else:
                    deadline = earliest_deadline
                if self.deadline_mode == "fixed_slack":
                    if self.deadline_slack_cap_hours == 0 or not make_delayable:
                        deadline = earliest_deadline
                    else:
                        deadline = min(
                            24,
                            earliest_deadline + self.deadline_slack_cap_hours,
                        )
                else:
                    deadline = min(
                        deadline,
                        earliest_deadline + self.deadline_slack_cap_hours,
                    )

                job_prefix = date or f"day{day_index:03d}"
                jobs.append(
                    Job(
                        Job_ID=f"{job_prefix}_J{next_id:04d}",
                        Arrival_Time=arrival_hour,
                        Duration=duration,
                        Deadline=deadline,
                        CPU_Util=round(self.rng.uniform(*self.cpu_util_range), 2),
                        Mem_Util=round(self.rng.uniform(*self.mem_util_range), 2),
                    )
                )
                next_id += 1

        return jobs

    def _hourly_arrival_rates(self) -> list[float]:
        """Create a daily arrival profile with higher daytime intensity."""

        weights: list[float] = []
        for hour in range(24):
            daytime_peak = math.exp(-((hour - 14) / 5.5) ** 2)
            evening_peak = 0.55 * math.exp(-((hour - 20) / 3.0) ** 2)
            night_floor = 0.25
            weights.append(night_floor + daytime_peak + evening_peak)

        scale = self.mean_jobs_per_day / sum(weights)
        return [w * scale for w in weights]

    def _poisson(self, lam: float) -> int:
        """Sample a Poisson random variable using Knuth's method."""

        threshold = math.exp(-lam)
        k = 0
        product = 1.0
        while product > threshold:
            k += 1
            product *= self.rng.random()
        return k - 1


def write_jobs_csv(jobs: list[Job], output_path: Path | str) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["Job_ID", "Arrival_Time", "Duration", "Deadline", "CPU_Util", "Mem_Util"]

    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for job in jobs:
            writer.writerow(asdict(job))


def summarize_jobs(jobs: list[Job]) -> dict[str, float | int]:
    if not jobs:
        return {
            "jobs": 0,
            "delayable_jobs": 0,
            "immediate_jobs": 0,
            "avg_duration": 0.0,
            "avg_cpu": 0.0,
            "avg_mem": 0.0,
            "max_deadline": 0,
        }

    delayable_jobs = sum(job.is_delayable for job in jobs)
    return {
        "jobs": len(jobs),
        "delayable_jobs": delayable_jobs,
        "immediate_jobs": len(jobs) - delayable_jobs,
        "avg_duration": sum(job.Duration for job in jobs) / len(jobs),
        "avg_cpu": sum(job.CPU_Util for job in jobs) / len(jobs),
        "avg_mem": sum(job.Mem_Util for job in jobs) / len(jobs),
        "max_deadline": max(job.Deadline for job in jobs),
    }

