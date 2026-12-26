"""Print an HTML page of docs/ to PDF with a headless Chromium browser (Edge or Chrome).

    python experiments/build_pdf.py                 # docs/paper.html -> docs/paper.pdf

build_paper.py calls this after it writes docs/, so normally you do not run it by hand. Set the BROWSER
environment variable to use a browser installed somewhere else.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"

CANDIDATES = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
]
NAMES = ["msedge", "microsoft-edge", "google-chrome", "chromium", "chromium-browser", "chrome"]


def find_browser() -> str | None:
    if os.environ.get("BROWSER") and Path(os.environ["BROWSER"]).exists():
        return os.environ["BROWSER"]
    for path in sorted(CANDIDATES, key=lambda p: "Chrome" not in p):
        if Path(path).exists():
            return path
    for name in NAMES:
        found = shutil.which(name)
        if found:
            return found
    return None


def print_pdf(html_path: Path, pdf_path: Path, metadata: dict | None = None) -> Path:
    browser = find_browser()
    if browser is None:
        raise RuntimeError("no Edge or Chrome found; set BROWSER to a Chromium-based browser")
    # Keep the previous edition intact until a complete new PDF is ready.
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as profile:
        target = Path(profile) / "draft.pdf"
        proc = subprocess.Popen(
            [browser, "--headless=new", "--disable-gpu", "--disable-background-networking", "--disable-extensions",
             "--no-default-browser-check", "--no-first-run", f"--user-data-dir={profile}", "--no-pdf-header-footer",
             "--run-all-compositor-stages-before-draw",
             "--virtual-time-budget=30000",  # time for MathJax to typeset
             f"--print-to-pdf={target}", html_path.resolve().as_uri()],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        # Some Windows Chromium builds keep the temporary profile open after printing, so wait for the end
        # marker and a stable length instead of the process.
        deadline = time.monotonic() + 180
        size = 0
        try:
            while time.monotonic() < deadline:
                try:
                    with target.open("rb") as fh:
                        length = fh.seek(0, os.SEEK_END)
                        if length == size and length > 20_000:
                            fh.seek(-128, os.SEEK_END)
                            if fh.read().rstrip().endswith(b"%%EOF"):
                                break
                        size = length
                except (FileNotFoundError, PermissionError):
                    pass
                if proc.poll() not in (None, 0):
                    raise RuntimeError(f"browser exited with code {proc.returncode}")
                time.sleep(.5)
            else:
                raise RuntimeError("the browser did not finish writing the PDF in three minutes")
        finally:
            try:
                proc.wait(timeout=4)
            except subprocess.TimeoutExpired:
                proc.terminate()  # this handle belongs only to the isolated headless exporter
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    print("The PDF is complete. The browser is still exiting.", file=sys.stderr)
        if metadata:
            set_metadata(target, metadata)
        staged = pdf_path.with_suffix(".pdf.tmp")
        shutil.copyfile(target, staged)
        staged.replace(pdf_path)
    return pdf_path


def set_metadata(pdf_path: Path, metadata: dict) -> None:
    """Replace the browser's page-title metadata with the document's own."""
    try:
        import logging

        from pypdf import PdfReader, PdfWriter

        logging.getLogger("pypdf").setLevel(logging.ERROR)
    except ImportError:
        print("note: pypdf not installed, so the PDF keeps the browser's metadata", file=sys.stderr)
        return
    writer = PdfWriter(clone_from=PdfReader(pdf_path))
    writer.add_metadata(metadata)
    with open(pdf_path, "wb") as fh:
        writer.write(fh)


if __name__ == "__main__":
    from build_paper import main

    main()
