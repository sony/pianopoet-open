<h1 align="center">PianoPoet</h1>

*PianoPoet* is a joint model for expressive solo piano transcription (audio to
MIDI) and rendering (MIDI to audio). Rendering can be conditioned on a short
reference recording. This repository contains code for training, inference, and
evaluation, as well as a standalone implementation of our piano neural audio
codec *PianoPoet DAC*.

📖 Read our [paper](https://arxiv.org/abs/2612.11981)<br>
🤗 Download the checkpoints from our [Hugging Face page](https://huggingface.co/loubb/pianopoet)<br>
🎹 Listen to examples on our [demo page](https://zzaudio.github.io/pianopoet-demopage/)<br>
🛠️ Train PianoPoet DAC on your own audio with [PP-DAC-Open](https://github.com/sony/pp-dac-open#training)

## Installation

Installation requires Python 3.11 or later and FFmpeg with shared libraries. See the [TorchCodec installation instructions](https://github.com/meta-pytorch/torchcodec#installing-torchcodec).

To install the package with `pip`, including the evaluation dependencies, run

```bash
git clone https://github.com/sony/pianopoet-open.git && cd pianopoet-open
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[eval]"
```

To install the package with `uv`, run

```bash
git clone https://github.com/sony/pianopoet-open.git && cd pianopoet-open
uv venv --python 3.11
source .venv/bin/activate
uv sync --extra eval
```

Run the examples below from the repository root. If you installed with `uv`,
prefix the Python commands with `uv run`.

## Quickstart

All checkpoints are available on our [Hugging Face
page](https://huggingface.co/loubb/pianopoet). The codec checkpoint is only required
for piano rendering.

- `pianopoet.safetensors` is the PianoPoet checkpoint ([download](https://huggingface.co/loubb/pianopoet/resolve/main/pianopoet.safetensors)) for both transcription and rendering trained on the MAESTRO dataset.
- `pianopoet-dac.safetensors` is the corresponding PianoPoet DAC checkpoint ([download](https://huggingface.co/loubb/pianopoet/resolve/main/pianopoet-dac.safetensors)) required for rendering.

### Inference (Piano Transcription)

Use `transcribe` to convert a piano recording to MIDI.

```bash
python -m pianopoet.inference transcribe \
    --model_config_path config/pianopoet-base.json \
    --model_checkpoint_path pianopoet.safetensors \
    --audio_path performance.wav \
    --output_path transcription.mid \
    --temp 0
```

### Inference (Piano Rendering)

Use `synthesize` to render a MIDI performance as a WAV file.

```bash
python -m pianopoet.inference synthesize \
    --model_config_path config/pianopoet-base.json \
    --model_checkpoint_path pianopoet.safetensors \
    --codec_checkpoint_path pianopoet-dac.safetensors \
    --midi_path performance.mid \
    --output_path rendered.wav \
    --temp 1.05
```

To condition rendering on a reference recording, add `--audio_condition
reference.wav`. PianoPoet uses a five-second window beginning at
`--audio_condition_offset_ms` (default `0`). Both commands accept `--input_dir`
and `--output_dir` for batch inference and preserve the input directory
structure.

## Evaluation

### Transcription

To evaluate transcription on a held-out split, generate MIDI from its
recordings with `--input_dir` and `--temp 0`, then score the resulting MIDI
files against the references. Use matching filenames and relative paths for the
audio and reference MIDI. The scorer writes average and per-file metrics to
JSON.

```bash
python -m pianopoet.inference transcribe \
    --model_config_path config/pianopoet-base.json \
    --model_checkpoint_path pianopoet.safetensors \
    --input_dir data/test \
    --output_dir transcriptions \
    --temp 0

python -m pianopoet.eval.eval_transcribe \
    --ref-dir data/test \
    --est-dir transcriptions \
    --output-stats-file transcription-scores.json
```

### Audio

For audio evaluation, we used
[audio-eval-tools](https://github.com/ik4sumii/audio-eval-tools) to compute most
of the signal- and embedding-based metrics reported in the paper. The toolkit
was originally developed for [FLOMSS](https://arxiv.org/abs/2610.17821).

## Training

You can train PianoPoet on your own paired piano recordings and MIDI. The
example below adapts the joint training recipe from our
[paper](https://arxiv.org/abs/2612.11981) to four CUDA GPUs on one machine. It
uses a frozen pretrained Conformer, 15-second crops, random shifts in crop start
and pitch, waveform degradation for transcription, and a 3:1 ratio of rendering
to transcription examples. See our paper for the full training details.

### Prepare your data

The example uses the same dataset for transcription and rendering. To use
multiple datasets, run `prepare_data.py` separately for each dataset split.
List the resulting `index.data` paths after the corresponding training or
validation flag for each task.

Put your training and validation pairs in separate directories, for example
`data/train` and `data/val`. Give each audio file and its aligned MIDI the same
filename stem (e.g., `performance.wav` and `performance.mid`). Use unique stems
within each split.

The commands below index 15-second clips with starts 10 seconds apart.
Reserve five seconds for crop jitter in both indexes.

```bash
python -m scripts.prepare_data data/train \
    --clip-len-ms 15000 --clip-stride-ms 10000 --max-offset-ms 5000
python -m scripts.prepare_data data/val \
    --clip-len-ms 15000 --clip-stride-ms 10000 --max-offset-ms 5000
```

### Build the codec cache

For piano rendering, precompute the audio tokens for both splits with the
`pianopoet-dac.safetensors` checkpoint. Cache shifts from −2 to +2 semitones for
training and the original pitch for validation. Training reads the cached
tokens. Pass `--codec_checkpoint_path` to the trainer only if you want it to
verify that the caches were built with that checkpoint.

```bash
python -m scripts.build_codec_cache data/train/index.data \
    --codec-checkpoint pianopoet-dac.safetensors --pitch-shift-range 2
python -m scripts.build_codec_cache data/val/index.data \
    --codec-checkpoint pianopoet-dac.safetensors --pitch-shift-range 0
```

### Train the model

Download the [training assets archive](https://huggingface.co/loubb/pianopoet/resolve/main/assets.tar.gz)
to the repository root and extract it there to create `assets/impulse/` and
`assets/noise/`.

```bash
tar -xzf assets.tar.gz
```

The example loads and freezes only the Conformer encoder from
`pianopoet.safetensors`. To train from scratch, omit `--checkpoint_path`,
`--checkpoint_include_prefix`, and `--freeze_encoder`.

Launch the trainer with Accelerate:

```bash
WANDB_MODE=offline python -m accelerate.commands.launch \
    --multi_gpu --num_processes 4 --num_machines 1 --mixed_precision bf16 \
    -m pianopoet.train \
    --model_config_path config/pianopoet-base.json \
    --checkpoint_path pianopoet.safetensors \
    --checkpoint_include_prefix transcription_encoder.encoder. \
    --freeze_encoder \
    --transcribe_train_index_path data/train/index.data \
    --transcribe_val_index_path data/val/index.data \
    --synth_train_index_path data/train/index.data \
    --synth_val_index_path data/val/index.data \
    --pitch_shift_range 2 \
    --max_offset_ms 5000 \
    --aug_prob 0.75 \
    --train_task_weights 1 3 \
    --batch_size 32 \
    --num_epochs 100 \
    --project_dir run
```

To finetune the full model from `pianopoet.safetensors`, omit
`--checkpoint_include_prefix` and `--freeze_encoder`.

For single-task training, supply the train and validation indexes for that task
and omit `--train_task_weights`. Transcription-only training with the base
configuration doesn't require the codec cache to be built. For
rendering-only training, omit the encoder initialization and freeze arguments
along with `--pitch_shift_range`, `--max_offset_ms`, and `--aug_prob`. The
rendering dataset gets its pitch range from the codec cache and its crop
settings from the index. For all trainer options, run `python -m
pianopoet.train -h`.

## Citation

```bibtex
@misc{bradshaw2026pianopoetunifyingpianotranscription,
      title={PianoPoet: Unifying Piano Transcription and Rendering via Autoregressive Modeling},
      author={Louis Bradshaw and Zhi Zhong and Shuyang Cui and Keisuke Toyama and Kin Wai Cheuk and Christian Simon and Seungheon Doh and Qiyu Wu and Wei-Hsiang Liao and Shusuke Takahashi and Yuki Mitsufuji},
      year={2026},
      eprint={2612.11981},
      archivePrefix={arXiv},
      primaryClass={cs.SD},
      url={https://arxiv.org/abs/2612.11981},
}
```
