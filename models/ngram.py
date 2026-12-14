from collections import Counter, defaultdict


class NGramModel:
    def __init__(self, n=10, alpha=1.0):
        if n < 1:
            raise ValueError("n must be at least 1")

        if alpha <= 0:
            raise ValueError("alpha must be positive")

        self.n = n
        self.alpha = alpha
        self.vocabulary = {"<UNK>"}  # Unknown tokens will be replaced with this token
        self.counts = defaultdict(Counter)

    def train(self, tokens):
        tokens = list(tokens)
        self.vocabulary.update(tokens)

        for i, token in enumerate(tokens):
            max_context = min(self.n - 1, i)

            # Record all context lengths for backoff.
            for length in range(max_context + 1):
                context = tuple(tokens[i - length : i])
                self.counts[context][
                    token
                ] += 1  # Increment token count for the given context

    def get_context(self, context, n=None):
        if n is None:
            n = self.n

        if not 1 <= n <= self.n:
            raise ValueError("Invalid n-gram order")

        context = list(context)
        max_length = min(len(context), n - 1)

        # Back off until a known context is found.
        for length in range(max_length, 0, -1):
            candidate = tuple(context[-length:])

            if candidate in self.counts:
                return candidate

        return ()

    # Calculate the probability of a token given its context using Laplace smoothing.
    def probability(self, token, context, n=None):
        if token not in self.vocabulary:
            token = "<UNK>"

        context = self.get_context(context, n)
        token_counts = self.counts.get(context, Counter())

        count = token_counts[token]
        total = sum(token_counts.values())
        vocabulary_size = len(self.vocabulary)

        # Laplace smoothing.
        return (count + self.alpha) / (total + self.alpha * vocabulary_size)

    def predict(self, context, n=None):
        context = self.get_context(context, n)
        token_counts = self.counts.get(context, Counter())

        if not token_counts:
            return None

        return token_counts.most_common(1)[0][0]
