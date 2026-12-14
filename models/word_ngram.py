import io
import tokenize

from models.ngram import NGramModel

# Types to ommit:
# COMMENT because they are not relevant to actual syntax
# NL because they often depend on the formatting of the code and rather than actual syntax and code behaviour
# ENDMARKER because file boundaries are already handled by the training method
# ERRORTOKEN for things not recognizable to python's tokenizer
KEPT_TYPES = {
    tokenize.NAME,
    tokenize.OP,
    tokenize.NUMBER,
    tokenize.STRING,
    tokenize.NEWLINE,
    tokenize.INDENT,  # Indent and dedent are super important because they represent blocks
    tokenize.DEDENT,
}


def tokenize_code(source):
    tokens = []

    try:
        for token in tokenize.generate_tokens(io.StringIO(source).readline):
            if token.type not in KEPT_TYPES:
                continue

            # We must normalize the following 3 structural tokens which are not represented by string values
            if token.type == tokenize.NEWLINE:
                tokens.append("<NEWLINE>")
            elif token.type == tokenize.INDENT:
                tokens.append("<INDENT>")
            elif token.type == tokenize.DEDENT:
                tokens.append("<DEDENT>")
            else:
                tokens.append(token.string)

    # We should preserve successfully extracted tokens even when incomplete or invalid
    # These errors would cause code tokenization to end early.
    except (tokenize.TokenError, IndentationError, SyntaxError):
        pass

    return tokens


class WordNGramModel(NGramModel):
    def train_code(self, source):
        tokens = tokenize_code(source)
        self.train(tokens) # Start counting

    # Always start at none
    def predict_word(self, context, n=None, prefix=""):
        context = self.get_context(context, n)

        while True:
            token_counts = self.counts.get(context, {})

            # Filter only tokens that are valid identifiers and start with the given prefix
            candidates = [
                (token, count)
                for token, count in token_counts.items()
                if token.isidentifier() and token.startswith(prefix)
            ]

            # Return the token with the highest count
            if candidates:
                return max(candidates, key=lambda item: item[1])[0]

            # We should do nothing in prediction stage if we don't have any context to back off of
            if not context:
                return None

            # Back off by removing the oldest token.
            context = context[1:]

    
    # Combine probabilities from multiple context lengths rather than only using the longest context
    def predict_interpolated(self, context, n=None, prefix="", k=5):
        if k <= 0:
            raise ValueError("k must be positive")

        context = self.get_context(context, n)

        probabilities = {}

        # Start with the unigram probabilities and work towards longer contexts
        for length in range(len(context) + 1):
            key = context[-length:] if length else ()

            token_counts = self.counts.get(key, {})
            total = sum(token_counts.values())

            if not total:
                continue

            # We should trust contexts more when they have been observed more frequently
            weight = total / (total + k) if length else 1.0

            # Reduce the contribution of the probabilities from shorter contexts
            for token in probabilities:
                probabilities[token] *= 1 - weight

            # Add the weighted probabilities of words from the current context
            for token, count in token_counts.items():
                if token.isidentifier() and token.startswith(prefix):
                    probability = count / total

                    probabilities[token] = (
                        probabilities.get(token, 0)
                        + weight * probability
                    )

        if not probabilities:
            return None

        # Return the word with the highest interpolated probability
        return max(probabilities, key=probabilities.get)

