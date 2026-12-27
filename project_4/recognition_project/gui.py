"""Tkinter desktop interface for interactive OCR testing."""

from pathlib import Path
from threading import Thread
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageOps, ImageTk
from pytesseract import TesseractError, TesseractNotFoundError

from .processor import (
    Recognition,
    check_tesseract,
    load_image,
    preprocess_image,
    recognize_image,
)


def format_recognition_results(recognitions: list[Recognition]) -> str:
    """Format recognized words and confidence scores for the interface."""
    if not recognitions:
        return "No text met the confidence threshold."

    return "\n".join(
        f"{item.text} ({item.confidence:.1f}% confidence)"
        for item in recognitions
    )


class OCRInterface:
    """Interactive OCR window with image previews and result output."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Project 4 - AI Image Text Recognition")
        self.root.geometry("1100x760")
        self.root.minsize(900, 650)

        self.image_path = tk.StringVar()
        self.threshold_method = tk.StringVar(value="adaptive")
        self.min_confidence = tk.StringVar(value="80")
        self.status = tk.StringVar(value="Select an image to begin.")
        self.original_photo: ImageTk.PhotoImage | None = None
        self.processed_photo: ImageTk.PhotoImage | None = None

        self._build_interface()

    def _build_interface(self) -> None:
        title = ttk.Label(
            self.root,
            text="AI Image Text Recognition",
            font=("Segoe UI", 20, "bold"),
        )
        title.pack(pady=(14, 4))

        controls = ttk.Frame(self.root, padding=10)
        controls.pack(fill=tk.X, padx=14)

        ttk.Label(controls, text="Image:").grid(
            row=0, column=0, sticky=tk.W
        )
        ttk.Entry(controls, textvariable=self.image_path, width=55).grid(
            row=0, column=1, padx=8, sticky=tk.EW
        )
        ttk.Button(controls, text="Browse...", command=self._browse_image).grid(
            row=0, column=2
        )

        ttk.Label(controls, text="Threshold:").grid(
            row=1, column=0, sticky=tk.W, pady=(10, 0)
        )
        threshold = ttk.Combobox(
            controls,
            textvariable=self.threshold_method,
            values=("adaptive", "otsu"),
            state="readonly",
            width=16,
        )
        threshold.grid(row=1, column=1, sticky=tk.W, padx=8, pady=(10, 0))

        ttk.Label(controls, text="Minimum confidence:").grid(
            row=1, column=2, sticky=tk.W, padx=(20, 0), pady=(10, 0)
        )
        ttk.Entry(
            controls, textvariable=self.min_confidence, width=8
        ).grid(row=1, column=3, sticky=tk.W, padx=8, pady=(10, 0))

        buttons = ttk.Frame(controls)
        buttons.grid(row=2, column=0, columnspan=4, pady=(14, 0))
        ttk.Button(
            buttons, text="Recognize Text", command=self._start_recognition
        ).pack(side=tk.LEFT, padx=5)
        ttk.Button(
            buttons, text="Check Tesseract", command=self._check_tesseract
        ).pack(side=tk.LEFT, padx=5)
        ttk.Button(
            buttons, text="Copy Text", command=self._copy_text
        ).pack(side=tk.LEFT, padx=5)
        ttk.Button(
            buttons, text="Clear", command=self._clear
        ).pack(side=tk.LEFT, padx=5)

        controls.columnconfigure(1, weight=1)

        previews = ttk.Frame(self.root, padding=10)
        previews.pack(fill=tk.BOTH, expand=True, padx=14)

        original_frame = ttk.LabelFrame(previews, text="Original image")
        original_frame.grid(row=0, column=0, sticky=tk.NSEW, padx=(0, 6))
        self.original_label = ttk.Label(original_frame, anchor=tk.CENTER)
        self.original_label.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

        processed_frame = ttk.LabelFrame(previews, text="Processed image")
        processed_frame.grid(row=0, column=1, sticky=tk.NSEW, padx=(6, 0))
        self.processed_label = ttk.Label(processed_frame, anchor=tk.CENTER)
        self.processed_label.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

        previews.columnconfigure(0, weight=1)
        previews.columnconfigure(1, weight=1)
        previews.rowconfigure(0, weight=1)

        output_frame = ttk.LabelFrame(
            self.root, text="Extracted text and confidence", padding=8
        )
        output_frame.pack(fill=tk.X, padx=14, pady=(0, 10))
        self.output = tk.Text(output_frame, height=8, wrap=tk.WORD)
        self.output.pack(fill=tk.X)

        ttk.Label(self.root, textvariable=self.status).pack(
            padx=14, pady=(0, 10), anchor=tk.W
        )

    def _browse_image(self) -> None:
        selected = filedialog.askopenfilename(
            title="Select an image",
            filetypes=[
                ("Image files", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff"),
                ("All files", "*.*"),
            ],
        )
        if selected:
            self.image_path.set(selected)
            self.status.set("Image selected. Click Recognize Text.")

    def _start_recognition(self) -> None:
        image_path = self.image_path.get().strip()
        if not image_path:
            messagebox.showwarning("No image", "Please select an image.")
            return

        try:
            confidence = float(self.min_confidence.get())
            if not 0 <= confidence <= 100:
                raise ValueError
        except ValueError:
            messagebox.showerror(
                "Invalid confidence",
                "Minimum confidence must be a number from 0 to 100.",
            )
            return

        self.status.set("Recognizing text...")
        thread = Thread(
            target=self._recognize,
            args=(image_path, confidence),
            daemon=True,
        )
        thread.start()

    def _recognize(self, image_path: str, confidence: float) -> None:
        try:
            source = load_image(image_path)
            processed = preprocess_image(
                source,
                threshold_method=self.threshold_method.get(),
            )
            recognitions = recognize_image(
                processed,
                min_confidence=confidence,
                language="eng",
            )
            self.root.after(
                0,
                lambda: self._display_results(
                    source, processed, recognitions
                ),
            )
        except (
            ValueError,
            TesseractNotFoundError,
            TesseractError,
        ) as error:
            self.root.after(
                0,
                lambda: self._show_error(str(error)),
            )

    def _display_results(
        self,
        source: np.ndarray,
        processed: np.ndarray,
        recognitions: list[Recognition],
    ) -> None:
        self.original_photo = self._create_preview(source)
        self.processed_photo = self._create_preview(processed)
        self.original_label.configure(image=self.original_photo)
        self.processed_label.configure(image=self.processed_photo)

        self.output.delete("1.0", tk.END)
        self.output.insert(
            "1.0", format_recognition_results(recognitions)
        )
        self.status.set(
            f"Recognition complete: {len(recognitions)} text block(s) found."
        )

    def _create_preview(self, image: np.ndarray) -> ImageTk.PhotoImage:
        if image.ndim == 2:
            pil_image = Image.fromarray(image)
        else:
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(rgb)

        preview = ImageOps.contain(pil_image, (500, 300))
        return ImageTk.PhotoImage(preview)

    def _check_tesseract(self) -> None:
        try:
            version, recognized = check_tesseract()
            messagebox.showinfo(
                "Tesseract check",
                f"Working! Tesseract {version}\n"
                f"Recognized: {recognized}",
            )
        except (
            TesseractNotFoundError,
            TesseractError,
            RuntimeError,
        ) as error:
            messagebox.showerror("Tesseract check failed", str(error))

    def _copy_text(self) -> None:
        text = self.output.get("1.0", tk.END).strip()
        if not text:
            messagebox.showinfo("No text", "There is no extracted text to copy.")
            return
        self.root.clipboard_clear()
        self.root.clipboard_append(text)
        self.status.set("Extracted text copied to the clipboard.")

    def _clear(self) -> None:
        self.image_path.set("")
        self.output.delete("1.0", tk.END)
        self.original_label.configure(image="")
        self.processed_label.configure(image="")
        self.original_photo = None
        self.processed_photo = None
        self.status.set("Select an image to begin.")

    def _show_error(self, message: str) -> None:
        self.status.set("Recognition failed.")
        messagebox.showerror("Recognition error", message)


def launch_gui() -> None:
    """Launch the interactive OCR interface."""
    root = tk.Tk()
    OCRInterface(root)
    root.mainloop()
