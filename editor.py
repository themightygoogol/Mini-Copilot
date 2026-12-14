import io
import keyword
import pickle
import re
import time
import tkinter as tk
import tokenize
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from models.word_ngram import tokenize_code

MODEL_DIR = Path("trained_models")

MODEL_FILES = {
    "Word N-Gram (Interpolated)": "word_ngram.pkl",
    "Word N-Gram (Backoff)": "word_ngram.pkl",
    "Character N-Gram": "char_ngram.pkl",
    "AST": "ast_model.pkl",
}


class MiniCopilot:
    def __init__(self, root):
        self.root = root
        self.root.title("Mini-Copilot")
        self.root.geometry("1000x700")

        self.model = None
        self.suggestion = None
        self.prefix = ""
        self.pending = None
        self.current_file = None

        self.model_type = tk.StringVar(value="Word N-Gram (Interpolated)")
        self.order = tk.StringVar(value="4")

        self.create_interface()
        self.load_model()

    def create_interface(self):
        toolbar = ttk.Frame(self.root, padding=10)
        toolbar.pack(fill="x")

        ttk.Label(
            toolbar,
            text="Mini-Copilot",
            font=("Arial", 18, "bold"),
        ).pack(side="left", padx=10)

        ttk.Button(
            toolbar,
            text="Open",
            command=self.open_file,
        ).pack(side="left", padx=5)

        ttk.Button(
            toolbar,
            text="Save",
            command=self.save_file,
        ).pack(side="left", padx=5)

        ttk.Label(toolbar, text="Model:").pack(side="left", padx=(20, 5))

        self.model_selector = ttk.Combobox(
            toolbar,
            textvariable=self.model_type,
            values=list(MODEL_FILES),
            state="readonly",
            width=18,
        )
        self.model_selector.pack(side="left", padx=5)

        self.model_selector.bind(
            "<<ComboboxSelected>>",
            self.load_model,
        )

        ttk.Label(toolbar, text="N:").pack(side="left", padx=5)

        self.order_selector = ttk.Combobox(
            toolbar,
            textvariable=self.order,
            values=[str(n) for n in range(1, 11)],
            state="readonly",
            width=4,
        )
        self.order_selector.pack(side="left")

        self.order_selector.bind(
            "<<ComboboxSelected>>",
            self.update_prediction,
        )

        # Main code editor and scrollbar
        editor_frame = ttk.Frame(self.root)
        editor_frame.pack(fill="both", expand=True)

        scrollbar = ttk.Scrollbar(editor_frame)
        scrollbar.pack(side="right", fill="y")

        self.editor = tk.Text(
            editor_frame,
            font=("Menlo", 15),
            background="#050805",
            foreground="#7CFF7C",
            insertbackground="#A8FFA8",
            insertwidth=2,
            selectbackground="#103010",
            padx=15,
            pady=15,
            undo=True,
            wrap="none",
            yscrollcommand=scrollbar.set,
        )
        self.editor.pack(fill="both", expand=True)

        # Display predicted characters next to the cursor
        self.ghost_label = tk.Label(
            self.editor,
            font=("Menlo", 15),
            background="#050805",
            foreground="#2f7a2f",
            borderwidth=0,
            highlightthickness=0,
            padx=0,
            pady=0,
            anchor="w",
        )

        scrollbar.config(command=self.editor.yview)

        # Configure syntax highlighting colors
        self.editor.tag_configure("keyword", foreground="#9CFF9C")
        self.editor.tag_configure("string", foreground="#66FF66")
        self.editor.tag_configure("number", foreground="#B6FFB6")
        self.editor.tag_configure("comment", foreground="#3faa3f")

        # Suggestion bar
        self.suggestion_label = tk.Label(
            self.root,
            text="Start typing Python code",
            background="#081108",
            foreground="#7CFF7C",
            font=("Menlo", 14),
            anchor="w",
            padx=15,
            pady=12,
        )
        self.suggestion_label.pack(fill="x")

        # Status bar
        self.status_label = tk.Label(
            self.root,
            text="Loading model...",
            background="#0b140b",
            foreground="#7CFF7C",
            anchor="w",
            padx=10,
            pady=5,
        )
        self.status_label.pack(fill="x")

        # Non character event binders
        self.editor.bind("<KeyRelease>", self.schedule_prediction)
        self.editor.bind("<ButtonRelease-1>", self.schedule_prediction)
        self.editor.bind("<Control-Tab>", self.accept_prediction)
        self.editor.bind("<Tab>", self.indent_code)
        self.editor.bind("<Escape>", self.clear_suggestion)
        self.editor.bind("<MouseWheel>", self.clear_ghost_on_scroll)
        self.editor.bind("<Configure>", self.clear_ghost_on_scroll)

        self.root.bind("<Command-s>", self.save_file)
        self.root.bind("<Control-s>", self.save_file)

        self.editor.focus_set()

    # Added because the automatic indent is way too big (around 6 spaces)
    def indent_code(self, event=None):
        self.editor.insert("insert", "    ")
        return "break"

    # Hide ghost text when the editor layout changes
    def clear_ghost_on_scroll(self, event=None):
        self.cancel_pending()
        self.hide_ghost_text()
        self.suggestion = None

    # Display the remaining predicted characters beside the cursor
    def show_ghost_text(self):
        self.hide_ghost_text()

        if not self.suggestion:
            return

        completion = self.suggestion[len(self.prefix) :]

        if not completion:
            return

        self.editor.update_idletasks()

        cursor = self.editor.bbox("insert")

        if cursor is None:
            return

        x, y, width, height = cursor

        self.ghost_label.config(text=completion)

        self.ghost_label.place(
            x=x + 2,
            y=y,
            height=height,
            anchor="nw",
            bordermode="outside",
        )

    # Remove the current ghost text from the editor
    def hide_ghost_text(self):
        self.ghost_label.place_forget()

    # Load the selected model from disk
    def load_model(self, event=None):
        self.cancel_pending()
        self.suggestion = None

        model_name = self.model_type.get()
        path = MODEL_DIR / MODEL_FILES[model_name]

        self.status_label.config(text=f"Loading {model_name}...")
        self.root.update_idletasks()

        # Release the previous model before loading another
        self.model = None

        try:
            with open(path, "rb") as file:
                self.model = pickle.load(file)

        except (OSError, pickle.UnpicklingError) as error:
            messagebox.showerror("Model loading failed", str(error))
            self.status_label.config(text="Model loading failed")
            return

        if model_name == "AST":
            self.order_selector.config(state="disabled")
        else:
            self.order_selector.config(
                state="readonly",
                values=[str(n) for n in range(1, self.model.n + 1)],
            )

            # Default to the orders that performed well during evaluation
            if model_name == "Character N-Gram":
                self.order.set(str(min(10, self.model.n)))
            else:
                self.order.set(str(min(4, self.model.n)))

        self.update_prediction()

    # Cancel previously scheduled predictions
    def cancel_pending(self):
        if self.pending is not None:
            self.root.after_cancel(self.pending)
            self.pending = None

    # Delay prediction 150 ms to avoid running after every rapid keystroke
    # Example: typing "ret" to get "return" should not trigger 3 predictions, only 1 after the 't'
    def schedule_prediction(self, event=None):
        # Releasing Escape shouldn't generate another suggestion after dismissing it
        if event is not None and event.keysym in (
            "Escape",
            "Control_L",
            "Control_R",
        ):
            return

        self.cancel_pending()
        self.hide_ghost_text()
        self.suggestion = None

        self.pending = self.root.after(
            150,
            self.refresh_editor,
        )

    def refresh_editor(self):
        self.pending = None
        self.highlight_syntax()
        self.update_prediction()

    # Extract the context and partially typed word at the cursor
    def get_context(self):
        source = self.editor.get("1.0", "insert")

        match = re.search(r"\b[^\W\d]\w*$", source)

        if match:
            prefix = match.group()
            context = source[: match.start()]
        else:
            prefix = ""
            context = source

        return context, prefix

    # Request a prediction from the currently selected model
    def update_prediction(self, event=None):
        self.cancel_pending()
        self.hide_ghost_text()
        self.suggestion = None

        if self.model is None:
            return

        context, self.prefix = self.get_context()
        model_name = self.model_type.get()
        n = int(self.order.get())

        start = time.perf_counter()

        # Avoid inserting a completion into the middle of an existing word
        next_char = self.editor.get("insert", "insert + 1c")

        if next_char and (next_char.isalnum() or next_char == "_"):
            self.suggestion_label.config(text="No suggestion")
            return

        try:
            if model_name.startswith("Word N-Gram"):
                # Add a marker to avoid artificial end-of-input tokens
                marker = "__mini_copilot_cursor__"
                tokens = tokenize_code(context + marker)

                if marker in tokens:
                    marker_index = len(tokens) - 1 - tokens[::-1].index(marker)
                    tokens = tokens[:marker_index]

                    # Both word models use the same frequency counts but differ in how we select words
                    if model_name == "Word N-Gram (Interpolated)":
                        self.suggestion = self.model.predict_interpolated(
                            tokens,
                            n=n,
                            prefix=self.prefix,
                            k=5,
                        )
                    else:
                        self.suggestion = self.model.predict_word(
                            tokens,
                            n=n,
                            prefix=self.prefix,
                        )

            elif model_name == "Character N-Gram":
                self.suggestion = self.model.predict_word(
                    context,
                    n=n,
                    prefix=self.prefix,
                )

            elif model_name == "AST":
                self.suggestion = self.model.predict_word(
                    context,
                    prefix=self.prefix,
                )

        except Exception as error:
            self.suggestion_label.config(text="Prediction unavailable")
            self.status_label.config(text=str(error))
            return

        elapsed = (time.perf_counter() - start) * 1000

        # Only display predictions that extend the current prefix
        if (
            self.suggestion
            and self.suggestion.startswith(self.prefix)
            and self.suggestion != self.prefix
        ):
            self.show_ghost_text()

            self.suggestion_label.config(
                text=f"Suggestion: {self.suggestion}    [Control+Tab to accept]"
            )
        else:
            self.suggestion = None
            self.hide_ghost_text()
            self.suggestion_label.config(text="No suggestion")

    # Insert only the remaining characters of the suggested word
    def accept_prediction(self, event=None):
        self.cancel_pending()

        if not self.suggestion:
            return "break"

        self.hide_ghost_text()

        completion = self.suggestion[len(self.prefix) :]
        self.editor.insert("insert", completion)

        self.suggestion_label.config(text=f"Accepted: {self.suggestion}")

        self.suggestion = None
        self.highlight_syntax()

        return "break"

    # Dismiss the current suggestion
    def clear_suggestion(self, event=None):
        self.cancel_pending()
        self.hide_ghost_text()
        self.suggestion = None
        self.suggestion_label.config(text="No suggestion")

        return "break"

    # Highlight keywords, strings, numbers and comments
    def highlight_syntax(self):
        source = self.editor.get("1.0", "end-1c")

        for tag in ["keyword", "string", "number", "comment"]:
            self.editor.tag_remove(tag, "1.0", "end")

        try:
            for token in tokenize.generate_tokens(io.StringIO(source).readline):
                tag = None

                if token.type == tokenize.NAME and keyword.iskeyword(token.string):
                    tag = "keyword"

                elif token.type == tokenize.STRING:
                    tag = "string"

                elif token.type == tokenize.NUMBER:
                    tag = "number"

                elif token.type == tokenize.COMMENT:
                    tag = "comment"

                if tag:
                    start = f"{token.start[0]}.{token.start[1]}"
                    end = f"{token.end[0]}.{token.end[1]}"

                    self.editor.tag_add(tag, start, end)

        except (tokenize.TokenError, SyntaxError):
            pass

    # Open an existing Python source file
    def open_file(self):
        path = filedialog.askopenfilename(
            filetypes=[("Python files", "*.py"), ("All files", "*.*")]
        )

        if not path:
            return

        self.current_file = Path(path)

        source = self.current_file.read_text(encoding="utf-8")

        self.editor.delete("1.0", "end")
        self.editor.insert("1.0", source)

        self.root.title(f"Mini-Copilot - {self.current_file.name}")
        self.refresh_editor()

    # Save the current source code
    def save_file(self, event=None):
        if self.current_file is None:
            path = filedialog.asksaveasfilename(
                defaultextension=".py",
                filetypes=[("Python files", "*.py")],
            )

            if not path:
                return "break"

            self.current_file = Path(path)

        source = self.editor.get("1.0", "end-1c")
        self.current_file.write_text(source, encoding="utf-8")

        self.root.title(f"Mini-Copilot - {self.current_file.name}")
        self.status_label.config(text=f"Saved {self.current_file.name}")

        return "break"


def main():
    root = tk.Tk()
    MiniCopilot(root)
    root.mainloop()


if __name__ == "__main__":
    main()
