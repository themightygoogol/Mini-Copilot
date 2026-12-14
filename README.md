# Mini-Copilot

A Python code editor with word prediction using character n-grams, word n-grams and abstract syntax trees (ASTs).

## Features

- Character and word n-gram prediction with n = 1 to 10
- Laplace smoothing and backoff for unseen contexts
- Count-dependent probability interpolation
- AST-based prediction with error-tolerant parsing
- Inline code completion with real-time model switching
- Python syntax highlighting
- Opening and saving Python files


## Project Status

All core features outlined in the original project requirements have been implemented.

- [x] Collection and preprocessing of 10 Python repositories
- [x] 70/30 training and testing split
- [x] Character n-gram prediction (n = 1-10)
- [x] Word n-gram prediction (n = 1-10)
- [x] AST prediction with error-tolerant parsing
- [x] Accuracy and edit distance evaluation for all 21 baseline configurations
- [x] Interactive code editor with model switching
- [x] Practical comparison of prediction models
- [x] Automated testing and experimental evaluation

Additional features implemented beyond the original plan include count-dependent probability interpolation, an AST training sample size experiment, prediction latency and coverage measurements, and automated results visualization.


## Requirements

### Tested Development Environment

- macOS
- Python 3.12.16
- Git 2.48.1
- Tcl/Tk 8.6.15

### Python Dependencies

- parso: Error-tolerant Python parsing for AST prediction
- rapidfuzz: Levenshtein edit distance calculations
- matplotlib: Visualization of experimental results

The package versions used during development and testing are specified in requirements.txt.

Install dependencies:

    python -m pip install -r requirements.txt

Verify Tkinter is available:

    python -m tkinter

Tkinter is only required for running the interactive code editor. It is not required for data preprocessing, model training or experimental evaluation.

The versions listed above reflect the environment in which the project was developed and tested. Compatibility with other versions and operating systems has not been formally tested.


## Dataset

10 open-source Python repositories were collected from GitHub.

| Training | Testing |
|---|---|
| cachetools | boltons |
| click | itsdangerous |
| colorama | markupsafe |
| humanize | |
| more-itertools | |
| python-slugify | |
| toolz | |

The dataset was split by repository rather than by individual files to reduce data leakage between training and testing.

| | Training | Testing |
|---|---:|---:|
| Files | 213 | 89 |
| Characters | 2,268,026 | 972,930 |
| Distribution | 69.98% | 30.02% |

Repository sources and commit hashes can be found in `data/sources.json`. The dataset distribution is documented in `data/split.json`.


## File Structure

```text
Mini-Copilot/
├── analysis/
│   ├── plot_results.py
│   └── figures/
├── data/
│   ├── sources.json
│   └── split.json
├── models/
│   ├── __init__.py
│   ├── ngram.py
│   ├── char_ngram.py
│   ├── word_ngram.py
│   └── ast_model.py
├── results_baseline/
├── results_ast_100/
├── results_interpolated/
├── tests/
│   ├── test_ngram.py
│   ├── test_char_ngram.py
│   ├── test_word_ngram.py
│   ├── test_ast_model.py
│   ├── test_interpolation.py
│   └── test_evaluate.py
├── trained_models/
├── collect_data.py
├── preprocess.py
├── train.py
├── evaluate.py
├── editor.py
├── requirements.txt
├── test-results.txt
├── AI-usage.txt
└── README.md
```

The training/testing datasets and serialized models are generated locally by following the execution instructions below.


## Code Organization

**collect_data.py**
- Clones the 10 Python repositories
- Records repository sources and commit hashes

**preprocess.py**
- Extracts Python source files from the collected repositories
- Removes empty, duplicate and syntactically invalid files
- Uses SHA-256 hashes to identify duplicate files
- Finds a combination of repositories closest to a 70/30 split based on character count

**models/ngram.py**
- Shared implementation for character and word n-gram models
- Generates frequency counts for contexts of varying lengths
- Implements Laplace smoothing and backoff

**models/char_ngram.py**
- Trains on individual characters from Python source files
- Predicts words by generating one character at a time
- Stops generation at identifier boundaries or the maximum word length

**models/word_ngram.py**
- Tokenizes Python source code using Python's tokenizer
- Preserves tokens relevant to syntax, including indentation and dedentation
- Predicts words based on preceding token frequency counts
- Supports both backoff and count-dependent interpolation

**models/ast_model.py**
- Extracts structural contexts from Python source code
- Uses Parso for parsing incomplete code
- Associates words with their structural contexts
- Attempts to verify syntax before returning predictions
- Limits repeated syntax checks during prediction

**train.py**
- Trains all three prediction models
- Allows individual models to be trained separately
- Serializes trained models into pickle files
- Displays training time, vocabulary size and number of contexts

**evaluate.py**
- Samples word positions from the testing dataset using a fixed random seed
- Evaluates complete and partial word predictions
- Calculates accuracy, edit distance, coverage and prediction latency
- Checks syntax compliance for AST predictions
- Exports individual predictions, test cases and aggregate results to CSV files

**editor.py**
- Implements an interactive code editor using Tkinter
- Displays predicted words beside the cursor
- Allows switching between prediction models and n-gram orders
- Supports syntax highlighting and basic file operations

**analysis/plot_results.py**
- Reads aggregate experimental results
- Generates figures comparing model performance
- Generates figures for the AST training and interpolation experiments

## Running the Project

Run all commands from the root directory.

### Collect and preprocess data

    python collect_data.py
    python preprocess.py

### Train baseline models

    python train.py --n 10 --ast-samples 10

Generates the following files in `trained_models/`:

- char_ngram.pkl
- word_ngram.pkl
- ast_model.pkl

### Evaluate baseline models

    python evaluate.py --samples 20 --output results_baseline

Evaluates all 21 baseline configurations:

- 10 character n-gram orders
- 10 word n-gram orders
- 1 AST model

Each configuration is evaluated with and without the first character of the target word.

### AST training experiment

    python train.py --model ast --ast-samples 100
    python evaluate.py --model ast --samples 20 --output results_ast_100

Increases the maximum number of sampled training positions from 10 to 100 per file.

Note: This overwrites the previously trained AST model.

### Word interpolation experiment

    python evaluate.py --model word --interpolate --k 5 --samples 20 --output results_interpolated

Uses existing word n-gram frequency counts, so retraining is not necessary.

### Generate figures

    python analysis/plot_results.py

Figures are generated in `analysis/figures/`.

### Run the editor

    python editor.py

The editor defaults to the interpolated word 4-gram model. Models must be trained before running the editor.

| Key | Function |
|---|---|
| Ctrl + Tab | Accept prediction |
| Escape | Dismiss prediction |
| Tab | Insert four spaces |
| Ctrl + S / Command + S | Save file |

## Results

Selected results from the complete and partial word prediction experiments:

| Model | Complete accuracy | Partial accuracy |
|---|---:|---:|
| Character 10-gram | 13.97% | 37.92% |
| Word 4-gram (Backoff) | 17.13% | 37.44% |
| Word 5-gram (Backoff) | 17.30% | 36.60% |
| Word 4-gram (Interpolated) | 17.30% | 37.50% |
| Word 5-gram (Interpolated) | 17.70% | 36.96% |
| AST (10 samples/file) | 7.30% | 20.57% |
| AST (100 samples/file) | 9.89% | 23.44% |

### Complete Word Prediction

![Complete word accuracy](analysis/figures/complete_accuracy.png)

### Partial Word Completion

![Partial word accuracy](analysis/figures/partial_accuracy.png)

The word 4-gram with interpolation was selected as the default model based on its balance between accuracy, edit distance and prediction coverage.

Additional figures can be found in `analysis/figures/`.

### Results Directories

- `results_baseline/` - Results for all 21 baseline configurations
- `results_ast_100/` - Results after increasing AST training samples
- `results_interpolated/` - Results using word n-gram interpolation

Each directory contains:

- `model_results.csv` - Aggregate evaluation results
- `predictions.csv` - Individual predictions and evaluation metrics
- `test_cases.csv` - Sampled word positions and expected predictions

## Testing

**tests/test_ngram.py**
- Contains 14 tests for shared n-gram functionality

**tests/test_char_ngram.py**
- Contains 10 tests for character-based prediction

**tests/test_word_ngram.py**
- Contains 11 tests for tokenization and word prediction

**tests/test_ast_model.py**
- Contains 17 tests for structural context extraction, syntax recovery and prediction

**tests/test_interpolation.py**
- Contains 10 tests for interpolated prediction and interpolation weights

**tests/test_evaluate.py**
- Contains 11 tests for test case generation and evaluation metrics

Run all tests:

    python -m unittest discover -s tests -v

All 73 unit tests passed.

Test output can be found in `test-results.txt`.


## Bug Status and Known Limitations

All 73 unit tests passed. The following limitations and issues were identified during experimental evaluation and manual testing of the editor:

- Character bigrams frequently generated repetitive sequences such as `serererere...` until reaching the maximum word length of 50 characters. This also explains the unusually high mean edit distance observed for n = 2
- The character model with n = 5 was able to generate function names containing underscores, but in other instances the preceding context did not seem to contribute much to the relevance of its predictions
- The interpolated word model with n = 4 provided useful suggestions for variable names but struggled to predict the placement of loops and return statements when writing a function to calculate the average of a list
- The original word model with backoff was able to suggest for loops and return statements, but its suggestions became increasingly specific and less relevant at higher values of n during manual testing
- Increasing n from 4 to 10 with interpolation did not produce a noticeable improvement in the coding experience
- The AST model repeatedly suggested `toolz` when attempting to type `total`. This is also the name of one of the training repositories and demonstrates how repository-specific vocabulary can influence predictions
- In another instance, the AST model failed to complete `for` after typing `fo`, despite being given the first two characters
- The models do not explicitly track variables declared within the current file, meaning predictions are not necessarily relevant to the variables or functions currently being used
- AST syntax validation does not guarantee semantic correctness. Predictions may also be returned when syntax cannot be verified in incomplete code
- Only one suggestion is displayed at a time, so users cannot select an alternative prediction when the first suggestion is incorrect
- The AST retraining and interpolation experiments reuse the original testing dataset, meaning their improvements have not been independently validated

The graphical interface was tested manually. Earlier issues involving indentation, suggestion acceptance and dismissal were addressed during development.

## AI Usage

AI usage throughout the project is documented in `AI-usage.txt`.

## Author

Forest Li - B.Sc. Computer Science, UBC Okanagan
