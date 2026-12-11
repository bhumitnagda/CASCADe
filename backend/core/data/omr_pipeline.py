"""Run isolated homr conversion from raster images to MusicXML."""

from __future__ import annotations

import hashlib
import logging
import os
import platform
import signal
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import pypdfium2 as pdfium
from PIL import Image


logger = logging.getLogger(__name__)


class OMRUnavailableError(RuntimeError):
    """Raised when no isolated homr runtime is configured or available."""


class OMRTimeoutError(TimeoutError):
    """Raised when homr does not finish within the configured timeout."""


class OMRExecutionError(RuntimeError):
    """Raised when homr fails or does not produce MusicXML output."""


@dataclass
class RenderedPage:
    """A normalized page image and its rendered pixel dimensions."""

    page_index: int
    image_path: Path
    width: int
    height: int
    dpi: int


@dataclass
class OMRPageResult:
    """The MusicXML and rendering metadata produced for one selected page."""

    page: RenderedPage
    total_pages: int
    musicxml_path: Path
    warnings: list[str]


def _default_repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def resolve_homr_command(
    repo_root: Path | None = None,
) -> tuple[str, list[str]]:
    """Resolve the isolated homr CLI, preferring explicit configuration."""
    env_path = os.environ.get("HOMR_CLI_PATH")
    if env_path and (Path(env_path).is_file() or shutil.which(env_path)):
        return "env_override", [env_path]

    root = repo_root if repo_root is not None else _default_repo_root()
    if platform.system().casefold() == "windows":
        homr_path = root / ".venv-omr" / "Scripts" / "homr.exe"
    else:
        homr_path = root / ".venv-omr" / "bin" / "homr"
    if homr_path.is_file():
        return "venv_omr", [str(homr_path)]

    if shutil.which("uvx"):
        return "uvx", ["uvx", "--python", "3.12", "--from", "homr[cpu]", "homr"]

    raise OMRUnavailableError(
        "No isolated homr runtime was found. On Windows, either install uv with "
        '`winget install astral-sh.uv` and run '
        '`uvx --python 3.12 --from "homr[cpu]" homr`, or run '
        '`py -3.12 -m venv .venv-omr && '
        '.venv-omr\\Scripts\\pip install "homr[cpu]"` from the repository root.'
    )


def check_homr_health(repo_root: Path | None = None) -> dict[str, object]:
    """Report isolated homr availability without raising resolver errors."""
    try:
        strategy, command = resolve_homr_command(repo_root=repo_root)
    except OMRUnavailableError as error:
        return {
            "available": False,
            "strategy": None,
            "command": None,
            "detail": str(error),
        }

    return {
        "available": True,
        "strategy": strategy,
        "command": command,
        "detail": f"Isolated homr runtime is available via {strategy}.",
    }


def render_pdf_pages_to_png(
    pdf_path: Path,
    output_dir: Path,
    dpi: int = 150,
    page_indices: list[int] | None = None,
    max_pages: int = 5,
) -> tuple[list[RenderedPage], int]:
    """Render selected PDF pages as RGB PNGs while closing all PDFium handles."""
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF file does not exist: {pdf_path}")
    if dpi <= 0:
        raise ValueError("dpi must be greater than zero")
    if max_pages < 1:
        raise ValueError("max_pages must be at least one")

    output_dir.mkdir(parents=True, exist_ok=True)
    document = pdfium.PdfDocument(str(pdf_path))
    try:
        total_pages = len(document)
        if page_indices is None:
            target_pages = list(range(min(total_pages, max_pages)))
        else:
            if len(page_indices) > max_pages:
                raise ValueError(f"page_indices cannot contain more than {max_pages} pages")
            invalid_indices = [
                index for index in page_indices if index < 0 or index >= total_pages
            ]
            if invalid_indices:
                raise ValueError(
                    f"Page indices must be between 0 and {total_pages - 1}; "
                    f"got {invalid_indices}"
                )
            target_pages = page_indices

        rendered_pages: list[RenderedPage] = []
        scale = dpi / 72.0
        for page_index in target_pages:
            page = document[page_index]
            try:
                bitmap = page.render(scale=scale)
                try:
                    pil_image = bitmap.to_pil()
                    try:
                        rgb_image = pil_image.convert("RGB")
                        try:
                            width, height = rgb_image.size
                            image_path = output_dir / f"page_{page_index:03d}.png"
                            rgb_image.save(image_path, format="PNG")
                        finally:
                            rgb_image.close()
                    finally:
                        pil_image.close()
                finally:
                    bitmap.close()
            finally:
                page.close()

            rendered_pages.append(
                RenderedPage(
                    page_index=page_index,
                    image_path=image_path,
                    width=width,
                    height=height,
                    dpi=dpi,
                )
            )
        return rendered_pages, total_pages
    finally:
        document.close()


def prepare_sheet_images(
    input_path: Path,
    output_dir: Path,
    dpi: int = 250,
    page_indices: list[int] | None = None,
    max_pages: int = 5,
) -> tuple[list[RenderedPage], int]:
    """Render PDF pages or normalize a raster score page to RGB PNG."""
    if dpi <= 0:
        raise ValueError("dpi must be greater than zero")
    if max_pages < 1:
        raise ValueError("max_pages must be at least one")

    suffix = input_path.suffix.lower()
    if suffix == ".pdf":
        return render_pdf_pages_to_png(
            input_path,
            output_dir,
            dpi=dpi,
            page_indices=page_indices,
            max_pages=max_pages,
        )
    if suffix not in {".png", ".jpg", ".jpeg"}:
        raise ValueError(f"Unsupported score image format: {input_path.suffix}")
    if page_indices is not None:
        if len(page_indices) > max_pages:
            raise ValueError(f"page_indices cannot contain more than {max_pages} pages")
        if any(index != 0 for index in page_indices):
            raise ValueError("A raster image only has page index 0")

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "page_000.png"
    with Image.open(input_path) as source_image:
        rgb_image = source_image.convert("RGB")
        try:
            width, height = rgb_image.size
            rgb_image.save(output_path, format="PNG")
        finally:
            rgb_image.close()

    return [RenderedPage(0, output_path, width, height, dpi)], 1


def render_and_run_homr(
    input_path: Path,
    work_dir: Path,
    page_index: int = 0,
    dpi: int = 150,
    timeout_sec: int = 600,
    repo_root: Path | None = None,
    cache_dir: Path | None = None,
) -> OMRPageResult:
    """Render one selected score page and run isolated homr on that exact PNG."""
    cache_entry: Path | None = None
    cache_key: str | None = None
    if cache_dir is not None and input_path.suffix.lower() == ".pdf":
        if not input_path.is_file():
            raise FileNotFoundError(f"PDF file does not exist: {input_path}")
        pdf_hash = hashlib.sha256(input_path.read_bytes()).hexdigest()[:16]
        cache_key = f"{pdf_hash}_p{page_index}_dpi{dpi}"
        cache_entry = cache_dir / cache_key
        cached_page = cache_entry / "page.png"
        cached_musicxml = cache_entry / "score.musicxml"
        if (
            cached_page.is_file()
            and cached_page.stat().st_size > 0
            and cached_musicxml.is_file()
            and cached_musicxml.stat().st_size > 0
        ):
            total_pages = _pdf_page_count(input_path)
            if page_index < 0 or page_index >= total_pages:
                raise ValueError(
                    f"Page indices must be between 0 and {total_pages - 1}; "
                    f"got [{page_index}]"
                )
            try:
                with Image.open(cached_page) as image:
                    width, height = image.size
                    image.verify()
            except OSError:
                logger.warning("Ignoring invalid cached OMR page at %s", cached_page)
            else:
                page_path = work_dir / "pages" / f"page_{page_index:03d}.png"
                musicxml_path = work_dir / f"page_{page_index:03d}.musicxml"
                page_path.parent.mkdir(parents=True, exist_ok=True)
                musicxml_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(cached_page, page_path)
                shutil.copy2(cached_musicxml, musicxml_path)
                page = RenderedPage(page_index, page_path, width, height, dpi)
                warnings = (
                    [
                        f"Processed page {page_index + 1} of {total_pages}; "
                        "other pages were skipped."
                    ]
                    if total_pages > 1
                    else []
                )
                return OMRPageResult(page, total_pages, musicxml_path, warnings)

    rendered_pages, total_pages = prepare_sheet_images(
        input_path,
        work_dir / "pages",
        dpi=dpi,
        page_indices=[page_index],
    )
    page = rendered_pages[0]
    musicxml_path = work_dir / f"page_{page_index:03d}.musicxml"
    run_homr_on_image(
        page.image_path,
        musicxml_path,
        timeout_sec=timeout_sec,
        repo_root=repo_root,
    )
    if cache_entry is not None and cache_key is not None:
        try:
            _store_cached_page(
                cache_dir,
                cache_entry,
                cache_key,
                page.image_path,
                musicxml_path,
            )
        except OSError:
            logger.warning(
                "Could not write OMR results to cache entry %s",
                cache_entry,
                exc_info=True,
            )
    warnings = (
        [f"Processed page {page_index + 1} of {total_pages}; other pages were skipped."]
        if total_pages > 1
        else []
    )
    return OMRPageResult(page, total_pages, musicxml_path, warnings)


def _pdf_page_count(pdf_path: Path) -> int:
    document = pdfium.PdfDocument(str(pdf_path))
    try:
        return len(document)
    finally:
        document.close()


def _store_cached_page(
    cache_dir: Path | None,
    cache_entry: Path,
    cache_key: str,
    page_path: Path,
    musicxml_path: Path,
) -> None:
    if cache_dir is None:
        return
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_entry.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=f".{cache_key}.", dir=cache_dir
    ) as staging_dir:
        staging_path = Path(staging_dir)
        staged_page = staging_path / "page.png"
        staged_musicxml = staging_path / "score.musicxml"
        shutil.copy2(page_path, staged_page)
        shutil.copy2(musicxml_path, staged_musicxml)
        os.replace(staged_page, cache_entry / "page.png")
        os.replace(staged_musicxml, cache_entry / "score.musicxml")


def _trim_output(output: str | bytes | None, limit: int = 2000) -> str:
    if output is None:
        return ""
    if isinstance(output, bytes):
        output = output.decode("utf-8", errors="replace")
    return output.strip()[-limit:]


def _execution_details(stdout: str | bytes | None, stderr: str | bytes | None) -> str:
    stdout_text = _trim_output(stdout)
    stderr_text = _trim_output(stderr)
    return (
        f"stderr: {stderr_text or '<empty>'}; "
        f"stdout: {stdout_text or '<empty>'}"
    )


def _read_log_tail(path: Path, limit: int = 2000) -> bytes:
    with path.open("rb") as log_file:
        log_file.seek(0, os.SEEK_END)
        size = log_file.tell()
        log_file.seek(max(0, size - limit), os.SEEK_SET)
        return log_file.read(limit)


def _is_windows() -> bool:
    return os.name == "nt"


def _terminate_process_tree(proc: subprocess.Popen[bytes]) -> None:
    if _is_windows():
        subprocess.run(
            [
                "taskkill",
                "/F",
                "/T",
                "/PID",
                str(proc.pid),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
    else:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass

    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=10)


def run_homr_on_image(
    image_path: Path,
    output_xml_path: Path,
    timeout_sec: int = 600,
    repo_root: Path | None = None,
) -> Path:
    """Run isolated homr on one raster image and copy its MusicXML output."""
    if not image_path.is_file():
        raise FileNotFoundError(f"Input image does not exist: {image_path}")
    suffix = image_path.suffix.lower()
    if suffix not in {".png", ".jpg", ".jpeg"}:
        raise ValueError(f"Unsupported raster image format: {image_path.suffix}")

    _, cmd_prefix = resolve_homr_command(repo_root=repo_root)

    with tempfile.TemporaryDirectory(prefix="cascade_homr_") as temporary_dir:
        temp_dir = Path(temporary_dir)
        image_dir = temp_dir / "input"
        image_dir.mkdir()
        temp_image = image_dir / f"page{suffix}"
        shutil.copy2(image_path, temp_image)
        stdout_path = temp_dir / "stdout.log"
        stderr_path = temp_dir / "stderr.log"

        timeout_error: subprocess.TimeoutExpired | None = None
        command = [*cmd_prefix, "--no-title", str(temp_image)]
        threads = os.environ.get("CASCADE_OMR_THREADS") or str(
            max(2, min(4, (os.cpu_count() or 4) // 2))
        )
        env = os.environ.copy()
        for variable in (
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
        ):
            env.setdefault(variable, threads)
        with stdout_path.open("wb") as stdout_file, stderr_path.open(
            "wb"
        ) as stderr_file:
            if _is_windows():
                proc = subprocess.Popen(
                    command,
                    cwd=temp_dir,
                    stdin=subprocess.DEVNULL,
                    stdout=stdout_file,
                    stderr=stderr_file,
                    env=env,
                )
            else:
                proc = subprocess.Popen(
                    command,
                    cwd=temp_dir,
                    stdin=subprocess.DEVNULL,
                    stdout=stdout_file,
                    stderr=stderr_file,
                    start_new_session=True,
                    env=env,
                )
            try:
                return_code = proc.wait(timeout=timeout_sec)
            except subprocess.TimeoutExpired as error:
                timeout_error = error
                _terminate_process_tree(proc)

        stdout_tail = _read_log_tail(stdout_path)
        stderr_tail = _read_log_tail(stderr_path)
        if timeout_error is not None:
            details = _execution_details(
                stdout_tail or timeout_error.stdout,
                stderr_tail or timeout_error.stderr,
            )
            raise OMRTimeoutError(
                f"homr exceeded timeout of {timeout_sec} seconds; {details}"
            ) from timeout_error
        if return_code != 0:
            raise OMRExecutionError(
                f"homr exited with status {return_code}; "
                f"{_execution_details(stdout_tail, stderr_tail)}"
            )

        output_roots = list(dict.fromkeys((temp_image.parent, temp_dir)))
        expected_outputs = [
            root / f"{temp_image.stem}{extension}"
            for root in output_roots
            for extension in (".musicxml", ".xml")
        ]
        xml_path = next((path for path in expected_outputs if path.is_file()), None)
        if xml_path is None:
            generated_outputs = sorted(
                {
                    path
                    for root in output_roots
                    for pattern in ("*.musicxml", "*.xml")
                    for path in root.rglob(pattern)
                    if path.is_file()
                }
            )
            xml_path = generated_outputs[0] if generated_outputs else None
        if xml_path is None:
            raise OMRExecutionError(
                "homr completed without producing a MusicXML or XML file; "
                f"{_execution_details(stdout_tail, stderr_tail)}"
            )

        output_xml_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(xml_path, output_xml_path)

    return output_xml_path
