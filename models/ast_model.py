import ast
import io
import tokenize
from collections import Counter, defaultdict

import parso

MARKER = "__mini_copilot_cursor__"


class ASTModel:
    def __init__(self):
        self.counts = defaultdict(Counter)
        self.vocabulary = set()

    # Find and close unfinished delimeters
    def repair_code(self, source):
        tree = parso.parse(source, error_recovery=True)

        brackets = []
        pairs = {"(": ")", "[": "]", "{": "}"}

        leaf = tree.get_first_leaf()

        while leaf is not None:
            if leaf.type == "operator":
                value = leaf.value

                if value in pairs:
                    brackets.append(pairs[value])
                elif brackets and value == brackets[-1]:
                    brackets.pop()

            leaf = leaf.get_next_leaf()

        return source + "".join(reversed(brackets))

    # Retrieve the AST path (grammatical context) leading to the placeholder identifier
    def get_ast_path(self, node, path=()):
        path = path + (type(node).__name__,)

        if isinstance(node, ast.Name) and node.id == MARKER:
            return path

        for child in ast.iter_child_nodes(node):
            result = self.get_ast_path(child, path)

            if result:
                return result

        return None

    # Extract structural context from incomplete source code
    def get_context(self, source):
        marked_source = source + MARKER
        repaired_source = self.repair_code(marked_source)

        try:
            tree = ast.parse(repaired_source)
            path = self.get_ast_path(tree)

            if path:
                return path

        except SyntaxError:
            pass

        # Fall back to the error-tolerant syntax tree
        tree = parso.parse(marked_source, error_recovery=True)
        leaf = tree.get_last_leaf()

        while leaf is not None:
            if getattr(leaf, "value", None) == MARKER:
                break

            leaf = leaf.get_previous_leaf()

        if leaf is None:
            return ()

        path = []

        while leaf.parent is not None:
            leaf = leaf.parent
            path.append(leaf.type)

        return tuple(reversed(path))

    # Learn which words to associate with specific structural contexts
    def train_code(self, source, max_samples=10):
        lines = source.splitlines(keepends=True)

        offsets = [0]

        for line in lines:
            offsets.append(offsets[-1] + len(line))

        targets = [
            token
            for token in tokenize.generate_tokens(io.StringIO(source).readline)
            if token.type == tokenize.NAME
        ]

        if not targets:
            return

        # Sample word positions throughout the source file
        step = max(1, len(targets) // max_samples)

        for token in targets[::step][:max_samples]:
            row, column = token.start
            position = offsets[row - 1] + column

            context = self.get_context(source[:position])
            word = token.string

            self.vocabulary.add(word)

            # Record shorter structural paths for backoff
            for length in range(len(context) + 1):
                key = context[-length:] if length else ()
                self.counts[key][word] += 1

    # Check syntax with exception handling while using the original suffix when available
    def is_syntax_valid(self, source, word, suffix=""):
        candidate = source + word + suffix

        if not suffix:
            candidate = self.repair_code(candidate)

        try:
            ast.parse(candidate)
            return True

        except SyntaxError:
            return False

    # Select words that frequently match the prefix and syntax
    def predict_word(self, source, prefix="", suffix="", max_attempts=10):
        context = self.get_context(source)
        fallback = None
        checked = set()
        attempts = 0

        while True:
            candidates = self.counts.get(context, Counter())

            for word, count in candidates.most_common():
                if not word.startswith(prefix):
                    continue

                # We shouldn't check the same word again when backing off
                if word in checked:
                    continue

                checked.add(word)

                if fallback is None:
                    fallback = word

                if self.is_syntax_valid(source, word, suffix):
                    return word

                attempts += 1

                # Limit how many times we parse the source code per prediction
                if attempts >= max_attempts:
                    return fallback if not suffix else None

            if not context:
                break

            context = context[1:]

        # Allow suggestions in unfinished code when syntax cannot be verified
        return fallback if not suffix else None
