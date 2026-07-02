from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


TERMINAL_STATUSES = {"completed", "failed", "cancelled"}
PROGRESS_PATTERNS = [
    re.compile(r"処理中:\s*(?P<frame>\d+)\s*frames", re.IGNORECASE),
    re.compile(r"processed\s*(?P<frame>\d+)\s*frames", re.IGNORECASE),
    re.compile(r"frame\s*(?P<frame>\d+)\s*/\s*(?P<total>\d+)", re.IGNORECASE),
]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def parse_iso(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value)
    except Exception:
        return None


@dataclass
class JobRecord:
    job_id: str
    type: str
    command: list[str]
    cwd: str
    status: str = "queued"
    progress: float | None = None
    current_frame: int | None = None
    total_frames: int | None = None
    created_at: str = field(default_factory=utc_now_iso)
    started_at: str | None = None
    ended_at: str | None = None
    return_code: int | None = None
    stdout_path: str | None = None
    stderr_path: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    error_message: str | None = None
    pid: int | None = None
    log_tail: list[str] = field(default_factory=list)

    @property
    def name(self) -> str:
        return self.type


class JobManager:
    """Small in-process job manager for long-running analysis CLI commands."""

    def __init__(self, jobs_dir: str | Path = "logs/backend_jobs") -> None:
        self.jobs_dir = Path(jobs_dir)
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._jobs: dict[str, JobRecord] = {}
        self._processes: dict[str, subprocess.Popen[str]] = {}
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
                job = self._job_from_dict(data)
                if job.status not in TERMINAL_STATUSES:
                    job.status = "failed"
                    job.error_message = job.error_message or "Backend server restarted before this job finished."
                    job.ended_at = job.ended_at or utc_now_iso()
                job.log_tail = self._read_log_tail(job, max_lines=100)
                self._jobs[job.job_id] = job
            except Exception:
                continue

    def _job_from_dict(self, data: dict[str, Any]) -> JobRecord:
        normalized = dict(data)
        normalized["type"] = normalized.get("type") or normalized.get("name") or "job"
        normalized["ended_at"] = normalized.get("ended_at") or normalized.get("finished_at")
        normalized["error_message"] = normalized.get("error_message") or normalized.get("error")
        allowed = set(JobRecord.__dataclass_fields__.keys())
        normalized = {key: value for key, value in normalized.items() if key in allowed}
        return JobRecord(**normalized)

    def _infer_total_frames(self, command: list[str], metadata: dict[str, Any]) -> int | None:
        for key in ("max_frames", "total_frames"):
            value = metadata.get(key)
            if value not in (None, "", 0, "0"):
                try:
                    return int(value)
                except Exception:
                    pass
        for index, part in enumerate(command):
            if part == "--max-frames" and index + 1 < len(command):
                try:
                    value = int(float(command[index + 1]))
                    return value if value > 0 else None
                except Exception:
                    return None
            if part.startswith("--max-frames="):
                try:
                    value = int(float(part.split("=", 1)[1]))
                    return value if value > 0 else None
                except Exception:
                    return None
        return None

    def start_job(
        self,
        command: list[str],
        cwd: str | Path,
        name: str = "job",
        metadata: dict[str, Any] | None = None,
    ) -> JobRecord:
        metadata = metadata or {}
        job_id = uuid.uuid4().hex[:12]
        stdout_path = self._job_stdout_path(job_id)
        stderr_path = self._job_stderr_path(job_id)
        command = [str(part) for part in command]
        total_frames = self._infer_total_frames(command, metadata)
        job = JobRecord(
            job_id=job_id,
            type=name,
            command=command,
            cwd=str(Path(cwd)),
            stdout_path=str(stdout_path),
            stderr_path=str(stderr_path),
            metadata=metadata,
            total_frames=total_frames,
            progress=0.0 if total_frames else None,
        )
        with self._lock:
            self._jobs[job_id] = job
            self._save_job(job)
        thread = threading.Thread(target=self._run_job, args=(job,), daemon=True)
        thread.start()
        return job

    def _append_log_tail(self, job: JobRecord, line: str) -> None:
        text = line.rstrip("\r\n")
        if not text:
            return
        job.log_tail.append(text)
        if len(job.log_tail) > 100:
            job.log_tail = job.log_tail[-100:]

    def _parse_progress_line(self, job: JobRecord, line: str) -> bool:
        updated = False
        for pattern in PROGRESS_PATTERNS:
            match = pattern.search(line)
            if not match:
                continue
            frame_text = match.groupdict().get("frame")
            total_text = match.groupdict().get("total")
            if frame_text:
                frame = int(frame_text)
                if job.current_frame is None or frame >= job.current_frame:
                    job.current_frame = frame
                    updated = True
            if total_text:
                job.total_frames = int(total_text)
                updated = True
            break
        if job.current_frame is not None and job.total_frames:
            job.progress = max(0.0, min(1.0, float(job.current_frame) / float(job.total_frames)))
            updated = True
        return updated

    def _read_stream(self, job: JobRecord, stream, output_path: Path, is_stdout: bool) -> None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8", newline="\n") as file:
            for line in iter(stream.readline, ""):
                file.write(line)
                file.flush()
                with self._lock:
                    self._append_log_tail(job, line)
                    progress_updated = self._parse_progress_line(job, line) if is_stdout else False
                    if progress_updated:
                        self._save_job(job)
            stream.close()

    def _track_log_path(self, job: JobRecord) -> Path | None:
        project = job.metadata.get("project")
        if not project:
            return None
        project_path = Path(project)
        if not project_path.is_absolute():
            project_path = Path(job.cwd) / project_path
        run_name = job.metadata.get("run_name")
        if run_name:
            return project_path / "runs" / str(run_name) / "cache" / "track_log.json"
        return project_path / "cache" / "track_log.json"

    def _update_from_track_log(self, job: JobRecord) -> None:
        path = self._track_log_path(job)
        if path is None or not path.exists():
            return
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return
        processed = data.get("total_processed_frames") or data.get("processed_frames")
        if processed is not None:
            try:
                job.current_frame = int(processed)
            except Exception:
                pass
        if job.total_frames is None and processed is not None:
            try:
                job.total_frames = int(processed)
            except Exception:
                pass
        if job.total_frames and job.current_frame is not None:
            job.progress = max(0.0, min(1.0, float(job.current_frame) / float(job.total_frames)))

    def _run_job(self, job: JobRecord) -> None:
        with self._lock:
            job.status = "running"
            job.started_at = utc_now_iso()
            self._save_job(job)
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUTF8"] = "1"
        creationflags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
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
                creationflags=creationflags,
            )
            with self._lock:
                job.pid = proc.pid
                self._processes[job.job_id] = proc
                self._save_job(job)
            stdout_thread = threading.Thread(target=self._read_stream, args=(job, proc.stdout, Path(job.stdout_path), True), daemon=True)
            stderr_thread = threading.Thread(target=self._read_stream, args=(job, proc.stderr, Path(job.stderr_path), False), daemon=True)
            stdout_thread.start()
            stderr_thread.start()
            return_code = proc.wait()
            stdout_thread.join(timeout=5)
            stderr_thread.join(timeout=5)
            with self._lock:
                self._processes.pop(job.job_id, None)
                job.return_code = int(return_code)
                if job.status == "cancelled":
                    job.error_message = job.error_message or "Job was cancelled."
                else:
                    job.status = "completed" if return_code == 0 else "failed"
                    if return_code != 0:
                        job.error_message = f"Command exited with code {return_code}."
                job.ended_at = utc_now_iso()
                self._update_from_track_log(job)
                if job.status == "completed":
                    job.progress = 1.0 if job.total_frames else job.progress
                job.log_tail = self._read_log_tail(job, max_lines=100)
                self._save_job(job)
        except Exception as exc:
            with self._lock:
                self._processes.pop(job.job_id, None)
                if job.status != "cancelled":
                    job.status = "failed"
                    job.error_message = str(exc)
                job.ended_at = utc_now_iso()
                self._save_job(job)

    def _read_log_tail(self, job: JobRecord, max_lines: int = 100) -> list[str]:
        lines: list[str] = []
        for path_value in (job.stdout_path, job.stderr_path):
            if not path_value:
                continue
            path = Path(path_value)
            if not path.exists():
                continue
            try:
                lines.extend(path.read_text(encoding="utf-8", errors="replace").splitlines()[-max_lines:])
            except Exception:
                continue
        return lines[-max_lines:]

    def cancel_job(self, job_id: str) -> bool:
        with self._lock:
            job = self._jobs.get(job_id)
            proc = self._processes.get(job_id)
            if job is None:
                return False
            if job.status in TERMINAL_STATUSES:
                return True
            job.status = "cancelled"
            job.error_message = "Job cancellation requested."
            job.ended_at = utc_now_iso()
            self._save_job(job)
        if proc is not None and proc.poll() is None:
            try:
                if os.name == "nt" and proc.pid:
                    subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True, text=True)
                else:
                    proc.terminate()
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
            except Exception:
                try:
                    proc.terminate()
                except Exception:
                    pass
        return True

    def get_job(self, job_id: str) -> JobRecord | None:
        with self._lock:
            return self._jobs.get(job_id)

    def list_jobs(self, limit: int = 100) -> list[JobRecord]:
        with self._lock:
            jobs = sorted(self._jobs.values(), key=lambda item: item.created_at, reverse=True)
            return jobs[: max(1, limit)]

    def elapsed_sec(self, job: JobRecord) -> float | None:
        started = parse_iso(job.started_at)
        if started is None:
            return None
        ended = parse_iso(job.ended_at) or datetime.now(timezone.utc)
        return max(0.0, (ended - started).total_seconds())

    def job_to_dict(self, job: JobRecord, include_logs: bool = False) -> dict[str, Any]:
        data = asdict(job)
        data["name"] = job.type
        data["elapsed_sec"] = self.elapsed_sec(job)
        data["error_message"] = job.error_message
        data["log_tail"] = self._read_log_tail(job, max_lines=100) or job.log_tail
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

    def get_job_log(self, job_id: str, max_lines: int = 100) -> list[str] | None:
        job = self.get_job(job_id)
        if job is None:
            return None
        return self._read_log_tail(job, max_lines=max_lines) or job.log_tail[-max_lines:]
