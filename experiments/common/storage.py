"""Crash-safe local checkpoints and bounded retries for transient Windows locks."""
from contextlib import contextmanager
import csv
import io
import json
import os
from pathlib import Path
import tempfile
import time


def _retry(operation):
    """Only retry a replace/open, never repeat an append that might have succeeded."""
    for delay in (0.04, 0.08, 0.16, 0.32, 0.5, 0.7, 1.0, 1.2, 1.5):
        try:
            return operation()
        except PermissionError:
            time.sleep(delay)
    return operation()


def atomic_write(path, data):
    path = Path(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix="." + path.name + ".",
                                     suffix=".tmp", delete=False) as stream:
        stage = Path(stream.name)
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    try:
        _retry(lambda: stage.replace(path))
    except PermissionError as exc:
        raise SystemExit(f"파일 교체가 계속 거부됩니다. {path}\n"
                         f"새 파일은 {stage}에 보관했습니다. 파일 사용을 종료한 뒤 같은 명령으로 재개하세요.") from exc


def save_json(path, data):
    atomic_write(path, json.dumps(data, ensure_ascii=False, separators=(",", ":"),
                                  allow_nan=False).encode("utf8"))


def save_csv(path, rows):
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    atomic_write(path, buf.getvalue().encode("utf-8-sig"))


@contextmanager
def run_lock(directory, run_id):
    """The OS releases this lock on process exit, including after a crash."""
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ("." + run_id + ".lock")).open("a+b") as f:
        if f.tell() == 0:
            f.write(b"0")
            f.flush()
        f.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise SystemExit(f"{run_id} 결과를 다른 프로세스가 사용 중이거나 잠글 수 없습니다.") from exc
        try:
            yield
        finally:
            if os.name == "nt":
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(f, fcntl.LOCK_UN)


def normalized_protocol(protocol):
    # Permit only this specific, audited storage-only revision. Other code and settings
    # still have to match, including all methods, dataset, simulator and scorer.
    manifest = json.loads(Path(__file__).with_name("storage_upgrade.json").read_text(encoding="utf8"))
    if protocol["sources"] == manifest["before"]:
        return dict(protocol, sources=manifest["after"])
    return protocol


def has_log(path):
    return any(p.exists() for p in [path, path.with_suffix(".tmp"), path.with_suffix(".journal")])


def load_rows(path, mode, cases, repeats):
    rows = json.loads(path.read_bytes()) if path.exists() else []
    if not isinstance(rows, list):
        raise SystemExit(f"로그가 배열 형식이 아닙니다. {path}")
    tmp = path.with_suffix(".tmp")
    if tmp.exists():
        try:
            candidate = json.loads(tmp.read_bytes())
        except (UnicodeDecodeError, json.JSONDecodeError):
            if not path.exists():
                raise SystemExit(f"임시 파일이 불완전합니다. 원본을 보관합니다. {tmp}")
            print(f"불완전한 임시 파일을 남겨 두고 확정 기록으로 재개합니다. {tmp}")
        else:
            if not isinstance(candidate, list):
                raise SystemExit(f"임시 파일의 형식이 잘못되었습니다. {tmp}")
            n = min(len(candidate), len(rows))
            if rows[:n] != candidate[:n]:
                raise SystemExit(f"원본과 임시 기록이 다릅니다. 두 파일을 그대로 보관합니다. {tmp}")
            if len(candidate) > len(rows):
                print(f"기존 임시 기록 {len(candidate) - len(rows)}건 복구", flush=True)
                rows = candidate

    journal = path.with_suffix(".journal")
    if journal.exists():
        data = journal.read_bytes()
        complete = data.rfind(b"\n") + 1
        for line in data[:complete].splitlines():
            entry = json.loads(line)
            pos, row = entry["position"], entry["row"]
            if type(pos) is not int or not 0 <= pos <= len(rows) or (pos < len(rows) and row != rows[pos]):
                raise SystemExit(f"누락되거나 충돌한 기록이 있습니다. {journal}")
            if pos == len(rows):
                rows.append(row)
        if complete < len(data):
            # Retain the entire input before discarding an interrupted final line.
            with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".partial-", suffix=".tmp",
                                             delete=False) as backup:
                backup.write(data)
            atomic_write(journal, data[:complete])
            print("마지막 미완성 기록은 백업하고 해당 문항만 다시 측정합니다.")
    expected = [(i, c) for i in range(1, repeats + 1) for c in cases]
    if len(rows) > len(expected):
        raise SystemExit(f"평가 문항 수를 초과한 기록입니다. {path}")
    for row, (i, case) in zip(rows, expected):
        if (not isinstance(row, dict) or row.get("method") != mode or row.get("repeat") != i
                or row.get("id") != case["id"] or row.get("text") != case["text"]
                or row.get("task") != case["task"] or type(row.get("correct")) is not bool
                or not {"ms", "status", "route", "trace"}.issubset(row)):
            raise SystemExit(f"실험 조건이나 문항 순서가 다릅니다. {path}")
    return rows


def append_row(path, position, row):
    entry = {"position": position, "row": row}
    data = json.dumps(entry, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    journal = path.with_suffix(".journal")
    with _retry(lambda: journal.open("ab")) as log:
        log.write(data.encode("utf8") + b"\n")
        log.flush()
        os.fsync(log.fileno())


def commit_rows(path, rows):
    if not rows:
        return
    save_json(path, rows)
    # Only retire the write-ahead log once the snapshot has been published.
    # A locked journal is safe to replay because positions and row values are checked.
    try:
        path.with_suffix(".journal").unlink(missing_ok=True)
    except PermissionError:
        pass
