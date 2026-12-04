"""Native file and folder pickers for the dashboard.

The dashboard server runs on the user's machine, so it can show the operating
system's own dialog (via tkinter) and read the chosen case in place. Browser
uploads cannot do this: they send only the selected files' contents, so an
OpenDSS master would arrive without the files it redirects to, and CSV cases
are whole folders.
"""

from __future__ import annotations

from typing import Optional

from distopf import CASES_DIR


def ask_case_path(kind: str) -> Optional[str]:
    """Open a native picker and return the chosen path, or None if cancelled.

    Parameters
    ----------
    kind : {"folder", "file"}
        ``"folder"`` for a CSV case directory, ``"file"`` for an OpenDSS master
        ``.dss`` or a CIM ``.xml`` file.

    Raises
    ------
    RuntimeError
        When no dialog can be shown (no display, e.g. a remote server, or
        tkinter is missing).
    """
    try:
        import tkinter as tk
        from tkinter import filedialog
    except ImportError as exc:
        raise RuntimeError(
            "File dialogs need tkinter, which is not installed."
        ) from exc

    try:
        root = tk.Tk()
    except tk.TclError as exc:
        raise RuntimeError(
            f"Cannot open a file dialog on the dashboard server ({exc}). "
            "Choose a built-in case, or start the dashboard with a case path."
        ) from exc
    root.withdraw()
    root.attributes("-topmost", True)  # show the dialog above the browser
    try:
        if kind == "folder":
            path = filedialog.askdirectory(
                parent=root,
                title="Choose a CSV case folder",
                initialdir=str(CASES_DIR / "csv"),
            )
        else:
            path = filedialog.askopenfilename(
                parent=root,
                title="Choose an OpenDSS master file or a CIM file",
                filetypes=[("OpenDSS or CIM", "*.dss *.xml"), ("All files", "*.*")],
            )
    finally:
        root.destroy()
    return path or None
