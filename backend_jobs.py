from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


TERMINAL_STATUSES = {"completed", "failed"}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class JobRecord:
    job_id: str
    name: str
    command: list[str]
    cwd: str
    status: str = "queued"
    created_at: str = field(default_factory=utc_now_iso)
    started_at: str | None = None
    finished_at: str | None = None
    return_code: int | None = None
    stdout_path: str | None = None
    stderr_path: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    error: str | None = None


class JobManager:
    """Small in-process job manager for long-running analysis CLI commands."""

    def __init__(self, jobs_dir: str | Path = "logs/backend_jobs") -> None:
        self.jobs_dir = Path(jobs_dir)
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._jobs: dict[str, JobRecord] = {}
        self._load_existing_jobs()

    def _job_json_path(self, job_id: str) -> Path:
        return self.jobs_dir / f"{job_id}.json"

    def _job_stdout_path(self, job_id: str) -> Path:
        return self.jobs_dir / f"{job_id}.stdout.log"

    def _job_stderr_path(self, job_id: str) -> Path:
        return self.jobs_dir / f"{job_id}.stderr.log"

    def _save_job(self, job: JobRecord) -> None:
        path = self._job_json_path(job.job_id)
        path.write_text(json.dumps(asdict(job), ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")

    def _load_existing_jobs(self) -> None:
        for path in sorted(self.jobs_dir.glob("*.json")):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                job = JobRecord(**data)
                if job.status not in TERMINAL_STATUSES:
                    job.status = "failed"
                    job.error = job.error or "Backend server restarted before this job finished."
                    job.finished_at = job.finished_at or utc_now_iso()
                self._jobs[job.job_id] = job
            except Exception:
                continue

    def start_job(
        self,
        command: list[str],
        cwd: str | Path,
        name: str = "job",
        metadata: dict[str, Any] | None = None,
    ) -> JobRecord:
        job_id = uuid.uuid4().hex[:12]
        stdout_path = self._job_stdout_path(job_id)
        stderr_path = self._job_stderr_path(job_id)
        job = JobRecord(
            job_id=job_id,
            name=name,
            command=[str(part) for part in command],
            cwd=str(Path(cwd)),
            stdout_path=str(stdout_path),
            stderr_path=str(stderr_path),
            metadata=metadata or {},
        )
        with self._lock:
            self._jobs[job_id] = job
            self._save_job(job)
        thread = threading.Thread(target=self._run_job, args=(job,), daemon=True)
        thread.start()
        return job

    def _run_job(self, job: JobRecord) -> None:
        with self._lock:
            job.status = "running"
            job.started_at = utc_now_iso()
            self._save_job(job)
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUTF8"] = "1"
        try:
            proc = subprocess.Popen(
                job.command,
                cwd=job.cwd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=env,
            )
            stdout, stderr = proc.communicate()
            Path(job.stdout_path or self._job_stdout_path(job.job_id)).write_text(stdout or "", encoding="utf-8", newline="\n")
            Path(job.stderr_path or self._job_stderr_path(job.job_id)).write_text(stderr or "", encoding="utf-8", newline="\n")
            with self._lock:
                job.return_code = int(proc.returncode)
                job.status = "completed" if proc.returncode == 0 else "failed"
                job.finished_at = utc_now_iso()
                if proc.returncode != 0:
                    job.error = f"Command exited with code {proc.returncode}."
                self._save_job(job)
        except Exception as exc:
            with self._lock:
                job.status = "failed"
                job.finished_at = utc_now_iso()
                job.error = str(exc)
                self._save_job(job)

    def get_job(self, job_id: str) -> JobRecord | None:
        with self._lock:
            return self._jobs.get(job_id)

    def list_jobs(self, limit: int = 100) -> list[JobRecord]:
        with self._lock:
            jobs = sorted(self._jobs.values(), key=lambda item: item.created_at, reverse=True)
            return jobs[: max(1, limit)]

    def job_to_dict(self, job: JobRecord, include_logs: bool = False) -> dict[str, Any]:
        data = asdict(job)
        if include_logs:
            for key, path_key in (("stdout", "stdout_path"), ("stderr", "stderr_path")):
                path_value = data.get(path_key)
                if path_value and Path(path_value).exists():
                    text = Path(path_value).read_text(encoding="utf-8", errors="replace")
                    data[key] = text[-12000:]
                else:
                    data[key] = ""
        return data

    def get_job_dict(self, job_id: str, include_logs: bool = False) -> dict[str, Any] | None:
        job = self.get_job(job_id)
        if job is None:
            return None
        return self.job_to_dict(job, include_logs=include_logs)
