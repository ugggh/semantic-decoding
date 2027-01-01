# Semantic Decoding

This repository contains code used in the paper "Semantic reconstruction of continuous language from non-invasive brain recordings" by Jerry Tang, Amanda LeBel, Shailee Jain, and Alexander G. Huth.

## Setup

Use Python 3.12. The pinned packages in `requirements.txt` are the versions this fork was checked against.

### Linux

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

For an NVIDIA GPU, including RTX 50-series cards, install a CUDA 12.8 or newer PyTorch build before the rest of the requirements. Current `torch==2.16.0` CUDA wheels use CUDA 13.2:

```bash
python -m pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cu132
python -m pip install -r requirements.txt
```

If the machine must stay on CUDA 12.8 wheels, use the newest build published for that index instead:

```bash
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

CPU-only Linux can install `torch==2.16.0` from PyPI, then `requirements.txt`.

### Native Windows

Use a native Windows Python 3.12 install, not WSL, if that is the environment you want to run in.

```bat
py -3.12 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cu132
python -m pip install -r requirements.txt
```

The Windows CUDA wheel is on the PyTorch index above. The default PyPI Windows wheel is not the CUDA 13.2 build. After install, `python -c "import torch; print(torch.__version__, torch.cuda.is_available())"` should report CUDA available when the NVIDIA driver is new enough for the card.

Apple Silicon uses the macOS PyPI wheel, which includes MPS. The pipeline requests CUDA by default and falls back to MPS, then CPU.

### Device

`decoding/config.py` selects one device for GPT, the encoding model, and the stimulus model:

- default request: CUDA
- if CUDA is unavailable: Apple MPS
- otherwise: CPU

Override with `--device cuda|mps|cpu|auto` or the `SEMANTIC_DEVICE` environment variable.

### NLTK data for METEOR

```bash
python -c "import nltk; nltk.download('wordnet'); nltk.download('omw-1.4'); nltk.download('punkt_tab')"
```

## Data

Subject IDs in this code are `S1`, `S2`, and `S3`. OpenNeuro stores the same subjects as `UTS01`, `UTS02`, and `UTS03`.

1. Download [language model data](https://utexas.box.com/shared/static/7ab8qm5e3i0vfsku0ee4dc6hzgeg7nyh.zip) and extract it into `data_lm/`.

2. Download the small training metadata archive ([training data](https://utexas.box.com/shared/static/3go1g4gcdar2cntjit2knz5jwr3mvxwe.zip)) and extract it into `data_train/`. That archive contains `sess_to_story.json`, `respdict.json`, and `ROIs/`. It does not contain the fMRI responses or TextGrids.

   Training responses and transcripts come from [OpenNeuro ds003020](https://openneuro.org/datasets/ds003020/). That dataset uses the plural directory `derivatives/`:

   - `derivatives/preprocessed_data/UTS01/*.hf5` -> `data_train/train_response/S1/`
   - `derivatives/preprocessed_data/UTS02/*.hf5` -> `data_train/train_response/S2/`
   - `derivatives/preprocessed_data/UTS03/*.hf5` -> `data_train/train_response/S3/`
   - `derivatives/TextGrids/*.TextGrid` -> `data_train/train_stimulus/`

   The paper models use S1-S3 only.

3. Download the small test metadata archive ([test data](https://utexas.box.com/shared/static/ae5u0t3sh4f46nvmrd3skniq0kk2t5uh.zip)) and extract it into `data_test/`. That archive contains `eval_segments.json` and `idf_segments.npy`, plus empty experiment folders.

   Test responses and transcripts come from [OpenNeuro ds004510](https://openneuro.org/datasets/ds004510/). That dataset uses the singular directory `derivative/`:

   - `derivative/preprocessed_data/UTS01/<experiment>/*.hf5` -> `data_test/test_response/S1/<experiment>/`
   - same mapping for UTS02/`S2` and UTS03/`S3`
   - `derivative/TextGrids/<experiment>/*.TextGrid` -> `data_test/test_stimulus/<experiment>/`

   Experiment folder names are `perceived_speech`, `imagined_speech`, `perceived_movie`, and `perceived_multispeaker`. Movie response files include `sintel.hf5`, but the public TextGrid folder and `eval_segments.json` include `laluna`, `presto`, and `partlycloudy` only.

Linux example for the test set, after the metadata zip is extracted:

```bash
aws s3 sync --no-sign-request s3://openneuro.org/ds004510/derivative/preprocessed_data/UTS01/ data_test/test_response/S1/
aws s3 sync --no-sign-request s3://openneuro.org/ds004510/derivative/TextGrids/ data_test/test_stimulus/
```

On Windows, the same copies can be done with the AWS CLI or by downloading the OpenNeuro files in a browser and placing them in the folders above. Paths in the code use `os.path`, so native Windows paths are fine.

4. Estimate the encoding model. The encoding model predicts brain responses from contextual features of the stimulus extracted using GPT. The `--gpt` parameter determines the GPT checkpoint used. Use `--gpt imagined` when estimating models for imagined speech data, as this will extract features using a GPT checkpoint that was not trained on the imagined speech stories. Use `--gpt perceived` when estimating models for other data. The encoding model will be saved in `models/[SUBJECT_ID]`.

   The published Box folder linked below is named `prefit_decoders` and contains four model files per subject. The original README used that same URL for both the encoding models and the word rate models. No separate encoding-only URL is published in this repository.

```bash
python decoding/train_EM.py --subject S1 --gpt perceived
```

5. Estimate the word rate model. The word rate model predicts word times from brain responses. Two word rate models will be saved in `models/[SUBJECT_ID]`. The `word_rate_model_speech` model uses brain responses in speech regions, and should be used when decoding imagined speech and perceived movie data. The `word_rate_model_auditory` model uses brain responses in auditory cortex, and should be used when decoding perceived speech data.

```bash
python decoding/train_WR.py --subject S1
```

Pre-fit models: [Box folder](https://utexas.box.com/s/ri13t06iwpkyk17h8tfk0dtyva7qtqlz).

6. Test the decoder on brain responses not used in model estimation. Predictions are saved in `results/[SUBJECT_ID]/[EXPERIMENT_NAME]`.

```bash
python decoding/run_decoder.py --subject S1 --experiment perceived_speech --task wheretheressmoke
python decoding/run_decoder.py --subject S1 --experiment perceived_movie --task laluna
```

7. Evaluate the decoder predictions against reference transcripts. Results are saved in `scores/[SUBJECT_ID]/[EXPERIMENT_NAME]`.

```bash
python decoding/evaluate_predictions.py --subject S1 --experiment perceived_speech --task wheretheressmoke
```

Window scores are computed in 20-second windows. The paper defines story similarity as the average of those window scores. The saved `story_scores` value is that average. The paper's significance tests used 200 null sequences; this script still defaults to `--null 10`.

Score files contain Python dictionaries, so reload them with `numpy.load(path, allow_pickle=True)`.

## Tests

These tests do not need the fMRI datasets:

```bash
python -m pytest tests
```
