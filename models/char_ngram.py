from models.ngram import NGramModel


class CharNGramModel(NGramModel):
    def train_code(self, source):
        self.train(source)

    # We use prefix as what's part of the word so far, context is ALL the preceding characters, 50 as just a baseline
    def predict_word(self, context, n=None, prefix="", max_length=50):
        if prefix and not prefix.isidentifier():
            return None

        if max_length < 1:
            raise ValueError("max_length must be positive")

        word = prefix
        context = list(context) + list(prefix)

        while len(word) < max_length:
            char = self.predict(context, n)

            # Stop when the predicted character cannot form an identifier
            if char is None or not (word + char).isidentifier():
                break
            # Append the predicted character to the word and context
            word += char
            context.append(char)

        return word if word else None
