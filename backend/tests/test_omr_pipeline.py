"""Tests for isolated homr command resolution and subprocess execution."""

import ast
import hashlib
import shutil
import subprocess
from pathlib import Path
from typing import BinaryIO
from unittest.mock import Mock

import pytest
from PIL import Image

from core.data import omr_pipeline
from core.data.omr_pipeline import (
    OMRExecutionError,
    OMRPageResult,
    OMRTimeoutError,
    OMRUnavailableError,
    RenderedPage,
    check_homr_health,
    prepare_sheet_images,
    resolve_homr_command,
    render_and_run_homr,
    render_pdf_pages_to_png,
    run_homr_on_image,
)


class _FakeProcess:
    pid = 12345

    def __init__(
        self, returncode: int = 0, timeout_on_first_wait: bool = False
    ) -> None:
        self.returncode = returncode
        self.timeout_on_first_wait = timeout_on_first_wait
        self.wait_calls = 0
        self.wait_timeouts: list[int | None] = []
        self.log_handles_closed_at_wait: list[tuple[bool, bool]] = []
        self.stdout: BinaryIO | None = None
        self.stderr: BinaryIO | None = None

    def wait(self, timeout: int | None = None) -> int:
        self.wait_calls += 1
        self.wait_timeouts.append(timeout)
        self.log_handles_closed_at_wait.append(
            (
                self.stdout.closed if self.stdout is not None else True,
                self.stderr.closed if self.stderr is not None else True,
            )
        )
        if self.timeout_on_first_wait and self.wait_calls == 1:
            raise subprocess.TimeoutExpired(cmd=["fake-homr"], timeout=timeout)
        return self.returncode

    def kill(self) -> None:
        raise AssertionError("The process-tree helper should terminate the process")


def test_command_resolution_prefers_environment_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    venv_homr = tmp_path / ".venv-omr" / "Scripts" / "homr.exe"
    venv_homr.parent.mkdir(parents=True)
    venv_homr.touch()
    override = tmp_path / "custom homr.exe"
    override.touch()
    monkeypatch.setenv("HOMR_CLI_PATH", str(override))

    strategy, command = resolve_homr_command(repo_root=tmp_path)

    assert strategy == "env_override"
    assert command == [str(override)]


def test_command_resolution_prefers_venv_over_uvx(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    venv_homr = tmp_path / ".venv-omr" / "Scripts" / "homr.exe"
    venv_homr.parent.mkdir(parents=True)
    venv_homr.touch()
    monkeypatch.delenv("HOMR_CLI_PATH", raising=False)
    monkeypatch.setattr(
        omr_pipeline.shutil, "which", Mock(return_value="uvx.exe")
    )

    strategy, command = resolve_homr_command(repo_root=tmp_path)

    assert strategy == "venv_omr"
    assert command == [str(venv_homr)]


def test_command_resolution_uses_uvx_with_python_312(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("HOMR_CLI_PATH", raising=False)
    monkeypatch.setattr(
        omr_pipeline.shutil, "which", Mock(return_value="uvx.exe")
    )

    strategy, command = resolve_homr_command(repo_root=tmp_path)

    assert strategy == "uvx"
    assert command == ["uvx", "--python", "3.12", "--from", "homr[cpu]", "homr"]


def test_missing_runtime_has_windows_setup_instructions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("HOMR_CLI_PATH", raising=False)
    monkeypatch.setattr(omr_pipeline.shutil, "which", Mock(return_value=None))

    with pytest.raises(OMRUnavailableError) as error:
        resolve_homr_command(repo_root=tmp_path)

    message = str(error.value)
    assert "winget install astral-sh.uv" in message
    assert 'uvx --python 3.12 --from "homr[cpu]" homr' in message
    assert (
        'py -3.12 -m venv .venv-omr && '
        '.venv-omr\\Scripts\\pip install "homr[cpu]"'
    ) in message
    health = check_homr_health(repo_root=tmp_path)
    assert health["available"] is False
    assert health["strategy"] is None
    assert health["command"] is None
    assert "winget install astral-sh.uv" in health["detail"]


def test_run_homr_uses_temporary_directory_and_copies_xml(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    image_path = tmp_path / "input score.png"
    image_path.write_bytes(b"png data")
    output_path = tmp_path / "nested" / "result.musicxml"
    captured_cwds: list[Path] = []
    captured_commands: list[list[str]] = []
    captured_envs: list[dict[str, str]] = []
    processes: list[_FakeProcess] = []
    thread_variables = (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    )
    monkeypatch.setenv("CASCADE_OMR_THREADS", "3")
    for variable in thread_variables:
        monkeypatch.delenv(variable, raising=False)

    monkeypatch.setattr(
        omr_pipeline,
        "resolve_homr_command",
        Mock(return_value=("test", ["fake-homr"])),
    )

    def fake_run(
        command: list[str],
        *,
        cwd: Path,
        stdin: int,
        stdout: BinaryIO,
        stderr: BinaryIO,
        env: dict[str, str],
    ) -> _FakeProcess:
        working_directory = cwd
        captured_cwds.append(working_directory)
        captured_commands.append(command)
        captured_envs.append(env)
        assert stdin == subprocess.DEVNULL
        assert stdout.closed is False
        assert stderr.closed is False
        assert all(env[variable] == "3" for variable in thread_variables)
        assert "--no-title" in command
        (Path(command[-1]).parent / "page.musicxml").write_text(
            "<score-partwise/>", encoding="utf-8"
        )
        process = _FakeProcess()
        processes.append(process)
        return process

    monkeypatch.setattr(omr_pipeline.subprocess, "Popen", fake_run)

    result = run_homr_on_image(image_path, output_path, repo_root=tmp_path)

    temporary_directory = captured_cwds[0]
    assert temporary_directory != tmp_path
    assert not temporary_directory.exists()
    assert captured_commands[0][0] == "fake-homr"
    assert captured_commands[0][1] == "--no-title"
    assert Path(captured_commands[0][2]).name == "page.png"
    assert Path(captured_commands[0][2]).parent.name == "input"
    assert captured_envs[0]["CASCADE_OMR_THREADS"] == "3"
    assert processes[0].wait_timeouts == [600]
    assert result == output_path
    assert output_path.read_text(encoding="utf-8") == "<score-partwise/>"
    assert list(tmp_path.glob("cascade_homr_*")) == []


def test_nonzero_exit_includes_stderr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    image_path = tmp_path / "page.jpg"
    image_path.write_bytes(b"jpeg data")
    monkeypatch.setattr(
        omr_pipeline,
        "resolve_homr_command",
        Mock(return_value=("test", ["fake-homr"])),
    )
    def failed_run(
        command: list[str],
        *,
        stdout: BinaryIO,
        stderr: BinaryIO,
        **kwargs: object,
    ) -> _FakeProcess:
        assert command[-1].endswith("page.jpg")
        assert kwargs["cwd"]
        assert kwargs["stdin"] == subprocess.DEVNULL
        stdout.write(b"standard output")
        stderr.write(b"model failed")
        return _FakeProcess(returncode=2)

    monkeypatch.setattr(omr_pipeline.subprocess, "Popen", failed_run)

    with pytest.raises(OMRExecutionError, match="model failed"):
        run_homr_on_image(image_path, tmp_path / "output.xml")


def test_missing_xml_output_includes_process_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    image_path = tmp_path / "page.jpeg"
    image_path.write_bytes(b"jpeg data")
    monkeypatch.setattr(
        omr_pipeline,
        "resolve_homr_command",
        Mock(return_value=("test", ["fake-homr"])),
    )
    def finished_without_xml(
        command: list[str],
        *,
        stdout: BinaryIO,
        **kwargs: object,
    ) -> _FakeProcess:
        assert command[-1].endswith("page.jpeg")
        assert kwargs["cwd"]
        stdout.write(b"finished without XML")
        return _FakeProcess()

    monkeypatch.setattr(omr_pipeline.subprocess, "Popen", finished_without_xml)

    with pytest.raises(OMRExecutionError, match="finished without XML"):
        run_homr_on_image(image_path, tmp_path / "output.xml")


@pytest.mark.parametrize("is_windows", [True, False])
def test_timeout_kills_process_tree_and_cleans_temporary_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    is_windows: bool,
) -> None:
    image_path = tmp_path / "page.png"
    image_path.write_bytes(b"png data")
    monkeypatch.setattr(
        omr_pipeline,
        "resolve_homr_command",
        Mock(return_value=("test", ["fake-homr"])),
    )

    process = _FakeProcess(returncode=-9, timeout_on_first_wait=True)

    def timeout_popen(
        command: list[str],
        *,
        stdout: BinaryIO,
        stderr: BinaryIO,
        **kwargs: object,
    ) -> _FakeProcess:
        assert kwargs["cwd"]
        assert kwargs["stdin"] == subprocess.DEVNULL
        process.stdout = stdout
        process.stderr = stderr
        stdout.write(b"partial output")
        stderr.write(b"still running")
        assert command[-1].endswith("page.png")
        return process

    monkeypatch.setattr(omr_pipeline.subprocess, "Popen", timeout_popen)
    cleanup_calls: list[list[str]] = []
    monkeypatch.setattr(omr_pipeline, "_is_windows", lambda: is_windows)
    if is_windows:
        def fake_taskkill(
            command: list[str],
            *,
            stdout: int,
            stderr: int,
            check: bool,
        ) -> subprocess.CompletedProcess[bytes]:
            cleanup_calls.append(command)
            assert stdout == subprocess.DEVNULL
            assert stderr == subprocess.DEVNULL
            assert check is False
            return subprocess.CompletedProcess(command, 0)

        monkeypatch.setattr(omr_pipeline.subprocess, "run", fake_taskkill)
    else:
        monkeypatch.setattr(
            omr_pipeline.signal, "SIGKILL", 9, raising=False
        )

        def fake_killpg(pid: int, sig: int) -> None:
            cleanup_calls.append([str(pid), str(sig)])

        monkeypatch.setattr(
            omr_pipeline.os, "killpg", fake_killpg, raising=False
        )

    with pytest.raises(OMRTimeoutError, match="partial output"):
        run_homr_on_image(image_path, tmp_path / "output.xml", timeout_sec=1)
    assert len(cleanup_calls) == 1
    if is_windows:
        assert cleanup_calls[0][:4] == ["taskkill", "/F", "/T", "/PID"]
        assert cleanup_calls[0][-1] == str(process.pid)
    assert process.log_handles_closed_at_wait == [(False, False), (False, False)]
    assert process.wait_timeouts == [1, 10]
    assert process.stdout is not None and process.stdout.closed
    assert process.stderr is not None and process.stderr.closed
    assert list(tmp_path.glob("cascade_homr_*")) == []


def test_homr_is_not_imported_or_added_to_main_requirements() -> None:
    backend_dir = Path(__file__).resolve().parents[1]
    source_path = backend_dir / "core" / "data" / "omr_pipeline.py"
    requirements_path = backend_dir / "requirements.txt"
    syntax_tree = ast.parse(source_path.read_text(encoding="utf-8"))

    imported_modules = []
    for node in ast.walk(syntax_tree):
        if isinstance(node, ast.Import):
            imported_modules.extend(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_modules.append(node.module.split(".")[0])

    assert "homr" not in imported_modules
    requirement_names = [
        line.strip().lower()
        for line in requirements_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    assert not any(name.startswith("homr") for name in requirement_names)


def _write_two_page_pdf(pdf_path: Path) -> None:
    first_page = Image.new("RGB", (72, 48), "white")
    second_page = Image.new("RGB", (96, 60), "black")
    try:
        first_page.save(
            pdf_path,
            format="PDF",
            save_all=True,
            append_images=[second_page],
            resolution=72.0,
        )
    finally:
        first_page.close()
        second_page.close()


def test_render_pdf_pages_to_rgb_png_and_closes_file_handles(
    tmp_path: Path,
) -> None:
    render_workspace = tmp_path / "pdf-render-test"
    render_workspace.mkdir()
    pdf_path = render_workspace / "two-pages.pdf"
    _write_two_page_pdf(pdf_path)

    pages_72dpi, total_pages = render_pdf_pages_to_png(
        pdf_path, render_workspace / "72dpi", dpi=72
    )
    pages_200dpi, total_pages_200dpi = render_pdf_pages_to_png(
        pdf_path, render_workspace / "200dpi", dpi=200
    )

    assert total_pages == total_pages_200dpi == 2
    assert len(pages_72dpi) == len(pages_200dpi) == 2
    assert pages_72dpi[0].width == 72
    assert pages_72dpi[0].height == 48
    assert pages_200dpi[0].width > pages_72dpi[0].width
    assert pages_200dpi[0].height > pages_72dpi[0].height
    for rendered_page in pages_200dpi:
        with Image.open(rendered_page.image_path) as page_image:
            assert page_image.format == "PNG"
            assert page_image.mode == "RGB"
            assert page_image.size == (rendered_page.width, rendered_page.height)

    shutil.rmtree(render_workspace)
    assert not render_workspace.exists()


def test_pdf_render_page_limit_and_invalid_page_index(tmp_path: Path) -> None:
    pdf_path = tmp_path / "two-pages.pdf"
    _write_two_page_pdf(pdf_path)

    rendered_pages, total_pages = render_pdf_pages_to_png(
        pdf_path, tmp_path / "limited", dpi=72, max_pages=1
    )

    assert len(rendered_pages) == 1
    assert rendered_pages[0].page_index == 0
    assert total_pages == 2
    with pytest.raises(ValueError, match="Page indices"):
        render_pdf_pages_to_png(
            pdf_path, tmp_path / "invalid", page_indices=[2]
        )


def test_prepare_sheet_images_rejects_unsupported_extension(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Unsupported score image format"):
        prepare_sheet_images(tmp_path / "score.tiff", tmp_path / "output")


def test_prepare_sheet_images_normalizes_jpeg_to_png(tmp_path: Path) -> None:
    jpeg_path = tmp_path / "score.jpg"
    source_image = Image.new("RGB", (123, 77), "navy")
    try:
        source_image.save(jpeg_path, format="JPEG")
    finally:
        source_image.close()

    pages, total_pages = prepare_sheet_images(
        jpeg_path, tmp_path / "normalized", dpi=144
    )

    assert total_pages == 1
    assert len(pages) == 1
    assert pages[0] == RenderedPage(
        page_index=0,
        image_path=tmp_path / "normalized" / "page_000.png",
        width=123,
        height=77,
        dpi=144,
    )
    with Image.open(pages[0].image_path) as normalized_image:
        assert normalized_image.format == "PNG"
        assert normalized_image.mode == "RGB"
        assert normalized_image.size == (123, 77)


def test_render_and_run_homr_passes_selected_pdf_page_png(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf_path = tmp_path / "two-pages.pdf"
    _write_two_page_pdf(pdf_path)
    calls: list[tuple[Path, Path, int, Path | None]] = []

    def fake_run_homr(
        image_path: Path,
        output_xml_path: Path,
        timeout_sec: int = 600,
        repo_root: Path | None = None,
    ) -> Path:
        calls.append((image_path, output_xml_path, timeout_sec, repo_root))
        output_xml_path.parent.mkdir(parents=True, exist_ok=True)
        output_xml_path.write_text("<score-partwise/>", encoding="utf-8")
        return output_xml_path

    monkeypatch.setattr(omr_pipeline, "run_homr_on_image", fake_run_homr)
    work_dir = tmp_path / "work"

    result = render_and_run_homr(
        pdf_path,
        work_dir,
        page_index=1,
        dpi=100,
        repo_root=tmp_path,
    )

    assert isinstance(result, OMRPageResult)
    assert result.page.page_index == 1
    assert result.total_pages == 2
    assert result.page.image_path == work_dir / "pages" / "page_001.png"
    assert calls == [
        (
            result.page.image_path,
            work_dir / "page_001.musicxml",
            600,
            tmp_path,
        )
    ]
    assert result.musicxml_path.read_text(encoding="utf-8") == "<score-partwise/>"
    assert len(result.warnings) == 1
    assert "page 2 of 2" in result.warnings[0]


def test_render_and_run_homr_uses_cached_page_without_spawning_homr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf_path = tmp_path / "two-pages.pdf"
    _write_two_page_pdf(pdf_path)
    cache_dir = tmp_path / ".omr_cache"
    commands: list[list[str]] = []

    monkeypatch.setattr(
        omr_pipeline,
        "resolve_homr_command",
        Mock(return_value=("test", ["fake-homr"])),
    )

    def fake_popen(
        command: list[str],
        **_kwargs: object,
    ) -> _FakeProcess:
        assert "env" in _kwargs
        commands.append(command)
        (Path(command[-1]).parent / "page.musicxml").write_text(
            "<score-partwise/>", encoding="utf-8"
        )
        return _FakeProcess()

    monkeypatch.setattr(omr_pipeline.subprocess, "Popen", fake_popen)
    first = render_and_run_homr(
        pdf_path,
        tmp_path / "cold-work",
        page_index=1,
        dpi=100,
        cache_dir=cache_dir,
    )
    second = render_and_run_homr(
        pdf_path,
        tmp_path / "warm-work",
        page_index=1,
        dpi=100,
        cache_dir=cache_dir,
    )

    cache_key = f"{hashlib.sha256(pdf_path.read_bytes()).hexdigest()[:16]}_p1_dpi100"
    cache_entry = cache_dir / cache_key
    assert len(commands) == 1
    assert commands[0][1] == "--no-title"
    assert isinstance(second, OMRPageResult)
    assert second.page.page_index == 1
    assert second.total_pages == 2
    assert second.page.image_path == tmp_path / "warm-work" / "pages" / "page_001.png"
    assert second.musicxml_path == tmp_path / "warm-work" / "page_001.musicxml"
    assert second.page.image_path.read_bytes() == first.page.image_path.read_bytes()
    assert second.musicxml_path.read_text(encoding="utf-8") == "<score-partwise/>"
    assert (cache_entry / "page.png").stat().st_size > 0
    assert (cache_entry / "score.musicxml").read_text(encoding="utf-8") == "<score-partwise/>"


def test_frontend_does_not_depend_on_pdfjs_dist() -> None:
    frontend_package = Path(__file__).resolve().parents[2] / "frontend" / "package.json"

    assert "pdfjs-dist" not in frontend_package.read_text(encoding="utf-8")
