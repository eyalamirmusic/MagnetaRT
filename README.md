# MagnetaRT

Live, prompt-driven music generation in an
[eacp](https://github.com/eyalamirmusic/eacp) app, with audio out through
[MakeASound](https://github.com/eyalamirmusic/makeasound). Today the model is
Google's [Magenta RealTime](https://github.com/magenta/magenta-realtime), run
through its native C++ library `magentart::core` (MLX on Metal, TFLite and
SentencePiece for the MusicCoCa style model).

Type a prompt (or several, or drop in audio), play notes, press Play: the model
generates 48 kHz stereo in 40 ms frames on its own thread, into a lock-free
ring buffer the audio callback copies out of.

MagnetaRT is an independent project. It is not affiliated with, endorsed by or
supported by Google. It builds on Google's open-source
[magenta-realtime](https://github.com/magenta/magenta-realtime): the code there
is Apache-2.0, and the model weights are CC-BY-4.0 with additional terms in
the model cards. The weights are not included in this repository; download them
separately (see [Weights](#weights)) and follow their terms.

### Where it stands

- `mrt2_small` runs on Apple Silicon. Tested on a Mac Studio with the headless
  `MagnetaRender` tool: about 12 ms mean per 40 ms frame (RTF about 0.3), with
  0-1 underruns per 20 s render even with the machine under heavy unrelated
  load (one run with 1024-sample blocks had a burst of 5). Not yet measured on
  an idle machine.
- Live playback through the `MagnetaPlayer` app starts and runs on a MacBook
  Pro (M5 Max): the window's frame readout sits at 22-27% of the 40 ms budget.
  Only short runs so far; nobody has listened to a long session yet.
- The Magenta backend is macOS on Apple Silicon only, because `magentart::core`
  is.
- A second backend, `EDSLEngine`, runs `mrt2_small` on eacp's GPU DSL instead
  of MLX, behind the same `MRT::Engine` interface. It is built by default, but
  the default engine is still Magenta. Select it with
  `MagnetaRender --engine edsl`, `MAGNETA_ENGINE=edsl`, or
  `MRT::createEngine(MRT::EngineKind::EDSL)`. It needs weights exported by
  `Tools/Reference` (see [EDSL weights](#edsl-weights)).
  - Ported: the Depthformer LM (8-bit weights, the shipped graph's numerics),
    the SpectroStream decoder (RVQ, convs, iSTFT and overlap-add, streaming)
    and encoder (for audio prefill), and MusicCoCa text prompts. The MusicCoCa port keeps the upstream TFLite
    models, so text prompts need the TFLite/SentencePiece targets that the
    Magenta build brings. `musiccoca:<12 ids>` prompts work without them.
  - Parity, Mac Studio. Same `musiccoca:` tokens, temperature 0, 20 s,
    `--engine magenta` against `--engine edsl`, compared sample for sample with
    no offset or gain correction: the greedy tokens are identical for all 500
    frames, and the audio is within 1 int16 LSB everywhere (half the samples
    are 1 LSB off, because the two quantise differently). With
    `MAGNETA_EDSL_QUANTIZE=1`, which snaps the output to the graph's int16,
    99.8% of samples are identical and the rest are within 1 LSB. The engine
    reproduces Magenta's output stage:
    - level: `clip(0.5 * codec)`;
    - start-up: three primed frames, the first being the codec's lookahead
      silence;
    - the frame drop: magentart's 4096-sample ring has no room for the third
      primed frame, so that frame is dropped;
    - volume / mute smoothing, the fade in after a reset, and the MIDI gate.
  - The rest of the engine surface, each checked against magentart's
    `MLXEngine` in `EDSLCodecTests` (greedy, so tokens must match exactly):
    - up to six weighted prompts, text or 16 kHz audio, blended and
      re-quantised as magentart does, with live re-weighting from cached
      embeddings and a state per slot (`EDSL/Engine/Prompts/blendMatchesMagentart`:
      identical style tokens for three weighted texts, three re-weightings and
      a text + audio mix);
    - MIDI notes and their conditioning: note / drum CFG, unmask width, solo,
      drumless, onset mode (`EDSL/Engine/Notes/matchMagentart`: 30 of 30
      frames identical in two modes, with presses, releases and a press and
      release inside one frame);
    - context: reset, reset to factory, seed rotation, snapshots (the LM's KV
      rings and noise generator, about 8 MB, plus 16 frames of codes that
      rebuild the decoder's streaming state exactly; it reaches back 14), and
      silent prefill, teacher-forced like `prefill_state_from_tokens`
      (`EDSL/Engine/Prefill/matchesMagentart`: 25 of 25 frames identical after
      a silent and a recorded-music prefill);
    - audio prefill, as magentart's `prefill_state`: the SpectroStream
      encoder (STFT, the 2-D residual conv stack, RVQ) ported to the GPU DSL
      from its own checkpoint, the first and last second trimmed, then the
      teacher-forced prefill above with the style kept. MacBook Pro (M5 Max):
      - encoder against the Python reference on a 12 s clip: embeddings rel
        2.3e-5, codes identical for 299 of 300 frames (3598 of 3600 codes,
        level 0 all); on 28 s, 698 of 700 frames identical to
        `spectrostream_encoder.mlxfn`. The rest are near ties at the fine
        levels, where the two round differently;
      - `EDSL/Engine/Prefill/audioMatchesMagentart`: 25 of 25 greedy frames
        identical after magentart's own `prefill_state` on the 12 s clip, and
        after a 28 s prefill from the same codes. A near-tie code inside the
        context does change the continuation, since the temporal stack's
        windows compound over its layers;
      - `audioEngineMatchesMagentart`, and `MagnetaRender --prefill-audio`
        with both engines (12 s and 20 s clips, temperature 0, 20 s): the
        audio afterwards within 1 LSB for all 500 frames;
      - encoding 28 s takes about 110 ms (one command buffer, 106 ms GPU);
        a 12 s prefill is about 0.5 s against magentart's 2.1 s.
  - Sampled output (temperature > 0) is not bit-comparable: the EDSL engine
    draws its Gumbel noise on the host, magentart through MLX's generator.
  - Compare only renders that report 0 underruns. magentart keeps left and
    right in two rings, written and read one after the other, so an underrun
    that lands between its two writes zero-pads the right channel only and
    drops that channel's next frame: from then on the right channel runs up
    to a frame (1792 samples, seen on the MacBook Pro) ahead of the left,
    and the comparison fails from there although the tokens still agree.
    The EDSL engine's ring is interleaved and cannot split.
  - Speed (`MagnetaRender`, 20 s, Mac Studio). One GPU decode is about 2.6 ms
    and one LM step about 2.2–2.5 ms back to back. Paced at 40 ms, a frame
    takes 11–15 ms mean (max 15–25 ms), because the GPU clocks down between
    frames: RTF about 0.27–0.37 with 0 underruns, against about 0.3 for
    Magenta.
  - Not yet tested:
    - Windows and Linux. The kernels go through eacp's D3D12 / Vulkan backends
      but have only been built and run on Metal.
    - Live playback through `MagnetaPlayer`.
    - `mrt2_base`.

## Layout

| | |
| --- | --- |
| `Lib/MagnetaRT/Core` | Shared types and the library version. Links `eacp-core` |
| `Lib/MagnetaRT/Engine` | The backend seam: `Engine` (load, start/stop, six prompts, sampling, generation and playback settings, MIDI notes, context and prefill, `Capabilities`, a lock-free `render`), the parameter ranges, `NullEngine`, the default weights locations and the context slots |
| `Lib/MagnetaRT/Magenta` | `MagentaEngine`, a thin layer over `magentart::core::RealtimeRunner`. Apple Silicon only. `magentart::core` is linked PRIVATE, so no MLX header gets past it |
| `Lib/MagnetaRT/EDSL` | `magneta-edsl`: the model kernels in eacp's GPU DSL. `LM/` the Depthformer, `Codec/` the SpectroStream decoder (output gain, clip and optional int16 quantisation fused into its final overlap-add), `Weights/` a zero-copy mmap SafeTensors loader. The encoder is `Codec/SpectroStreamEncoder` |
| `Lib/MagnetaRT/EDSL/Engine` | `EDSLEngine` (option `MAGNETA_RT_ENABLE_EDSL_ENGINE`, on): an inference thread that owns its GPU device, runs the LM and decoder per frame into a lock-free ring, and mirrors `RealtimeRunner`'s priming and level. Also `MusicCoCaEncoder` (TFLite) for text prompts, and `ReplayTokenSource`, which replays recorded tokens (`MAGNETA_EDSL_SOURCE=replay`) |
| `Lib/MagnetaRT/Backends` | `createDefaultEngine()`: the Magenta engine where it was built, the silent one elsewhere, or whatever `MAGNETA_ENGINE=magenta\|edsl\|null` names. `createEngine(EngineKind)` for a specific one |
| `Lib/MagnetaRT/Audio` | `Player`: the default output through MakeASound at 48 kHz stereo, pulling from an `Engine`, reporting the rate the device actually runs at, and metering L/R peak and RMS (`LevelMeter`) |
| `Apps/Demo/MagnetaPlayer` | Upstream's MRT2 app rebuilt in eacp widgets (no WebView): up to six text or audio prompts as a list or a 2D surface, Prompt Strength, the model menu, temperature / top-k / No Drums, note controls, memory banks and prefill, transport and volume, MIDI input with the computer keyboard and an on-screen piano, frame timing, buffer size and a level meter. Controls the engine's `Capabilities` lack are greyed out. `Model/` holds its window-free logic (`magneta-player-model`) |
| `Apps/Tools/MagnetaRender` | Headless check: loads a model (`--engine magenta\|edsl\|null`), pulls `render()` at real-time pace for N seconds with no audio device, writes a 48 kHz stereo WAV and prints load time, first-audio time, frame times, RTF, underruns, peak and RMS |
| `Tools/Reference` | Python (upstream MLX model): exports the EDSL weights and dumps reference activations for the parity tests |
| `Tests` | NanoTest: `CoreTests`, `EngineTests`, `EDSLTests` (LM kernels and the Depthformer against the reference), `EDSLCodecTests` (decoder, encoder, weights, MusicCoCa, `EDSLEngine`), `PlayerModelTests` (MagnetaPlayer's prompt deck, surface blend, QWERTY map and audio decoding). Tests needing the weights or a GPU skip without them |

Headers are spelled `<MagnetaRT/...>`, next to eacp's own `<eacp/...>`, and
everything lives in namespace `MRT`.

## Using the library

```cpp
#include <MagnetaRT/MagnetaRT.h>

auto engine = MRT::createDefaultEngine();
auto player = MRT::Player {*engine};

auto prompts = MRT::Prompts {};               // six slots, raw weights
prompts[0] = {MRT::PromptKind::Text, "ambient pads with sub bass", 0.7f};
prompts[1] = {MRT::PromptKind::Text, "breakbeat drums", 0.3f};
engine->setPrompts(prompts);                  // or setPrompt("...") for one
engine->setSampling({.temperature = 1.1f, .topK = 50, .guidance = 1.6f});

if (auto result = engine->load(MRT::getDefaultModelPaths()); !result.ok)
    std::puts(result.error.c_str());          // blocking: run it off the UI thread

engine->start();                              // engine first...
player.start();                               // ...then the stream
// ...
player.stop();                                // stream first...
engine->stop();                               // ...then the engine
```

`Engine::render(left, right, count)` is the only call the audio thread makes. On
the Magenta backend it is `RealtimeRunner::read_audio_stereo`: two SPSC ring
buffers, no locks, no allocation. The runner's inference thread fills them at
25 Hz with 1920-sample frames. Parameter setters can be called from any thread,
and `noteOn` / `noteOff` are lock-free. `load`, `start`, `stop` and `unload`
belong to the controller thread, as do the blocking context calls (prefill,
context snapshots, reset to factory) and `setAudioPrompt`. Start the engine
before the stream opens and stop it after the stream closes, because the
runner resets its buffers on start.

The interface covers upstream's MRT2 app: six text or audio prompts with raw
weights and live re-weighting, per-prompt encoding state, temperature, top-k,
CFG on style, notes and drums, MIDI notes, unmask width, drumless, onset mode,
seed rotation, volume, mute, MIDI gate, buffer size, reset and reset to factory,
context snapshots (`ContextFiles.h` keeps them in numbered slots), silent and
audio prefill, and frame metrics. The defaults and ranges are the MRT2 app's
(temperature 1.1, top-k 50, CFG 1.6 / 2.4 / 4.0 on 0–5).
`getCapabilities()` says what a backend actually does, so a UI can grey out
the rest: the Magenta backend does all of it (the prefills need
`spectrostream_encoder.mlxfn`, from `mrt models init`); so does the EDSL
backend (audio prefill needs `edsl/spectrostream_encoder.safetensors`, see
[EDSL weights](#edsl-weights)).
`Player::readLevels()` gives L/R peak and RMS for a meter.

## Building

Requires CMake 3.31+, Ninja, Xcode with the Metal toolchain
(`xcrun -f metal` must resolve; MLX compiles its kernels into `mlx.metallib`),
an Apple Silicon Mac, and macOS 14+.

```bash
cmake -G Ninja -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build

ctest --test-dir build --output-on-failure
open build/Apps/Demo/MagnetaPlayer/MagnetaPlayer.app
```

The first configure is slow and large. It clones TensorFlow (shallow, for
TFLite), MLX, abseil and SentencePiece. The first build compiles MLX, TFLite
with XNNPACK, abseil and SentencePiece from source.

| option | default | |
| --- | --- | --- |
| `MAGNETA_RT_ENABLE_MAGENTA` | on for Apple Silicon macOS | Fetch magenta-realtime and build the Magenta backend. Forced on anywhere else, it fails the configure with a message saying why |
| `MAGNETA_RT_ENABLE_APPS` | on when top-level | The `Apps/` tree. The player needs eacp's widget tier and the Magenta backend |
| `MAGNETA_RT_ENABLE_TESTS` | on when top-level | The `Tests/` tree |
| `MAGNETA_RT_UNITY_BUILD` | `OFF` | Unity builds of the libraries |
| `MAGNETA_RT_CI_BUILD` | `OFF` | The unity builds CI uses, here and in eacp, MakeASound and Miro |

On anything other than an Apple Silicon Mac the configure prints a status line
and builds the platform-independent parts: the engine interface, the null
engine, the player and the tests. It does not build the app.

### Dependencies

All of them come through CPM in `CMake/`:

- `Findeacp.cmake`: eacp at `develop`, WebView off.
- `FindMakeASound.cmake`: MakeASound at `develop`.
- `FindMagentaRT.cmake`: magenta-realtime at tag `v3.0.0` (commit `adac815`).
  The repo is fetched source-only and `core/` is added on its own. Its top-level
  CMakeLists cannot be used as a subproject: it forces the deployment target
  and build type into the cache, runs `npm` for its React UIs as an ALL target,
  and adds every example host. `core/` declares no dependencies of its own, so
  this file reproduces upstream's dependency block at the same pins: MLX 0.32.1,
  abseil `d38452e`, SentencePiece 0.2.0 with upstream's absl symlink patch, and
  TFLite 2.21.0 with XNNPACK. It also sets `CMAKE_POLICY_VERSION_MINIMUM=3.5`
  for that subtree, because upstream pins `cmake<3.28` and some of TFLite's
  dependencies still declare a minimum below what CMake 4 accepts.
- `FindNanoTest.cmake`: NanoTest at `main`, for the tests.

### Building against local checkouts

The fetch is the default. A local tree is a deliberate override, for when you
are changing that library alongside a change here:

```bash
cmake -G Ninja -B build -DCMAKE_BUILD_TYPE=Release \
      -DCPM_eacp_SOURCE=$HOME/Code/eacp \
      -DCPM_MakeASound_SOURCE=$HOME/Code/MakeASound \
      -DCPM_magenta-realtime_SOURCE=$HOME/Code/magenta-realtime
```

Use `$HOME`, not `~`. CMake does not expand a tilde, and the shell will not
expand one inside quotes, so the path silently resolves to nothing. A local tree
also brings anything uncommitted in it into this build.

## Weights

The weights are not downloaded by the build and not bundled in the app. By
default the player looks where Magenta RealTime's own tools put them:

```
$MAGENTA_HOME/magenta-rt-v3/          ($MAGENTA_HOME defaults to ~/Documents/Magenta)
├── resources/
│   └── musiccoca/                    MusicCoCa style model (TFLite, ~950 MB)
│       ├── text_encoder.tflite
│       ├── pretrained_vector_quantizer.tflite
│       ├── audio_preprocessor.tflite
│       ├── music_encoder.tflite
│       ├── mapper.tflite
│       └── spm.model
└── models/
    └── mrt2_small/                   the small model (~455 MB), real time on any Apple Silicon Mac
        ├── mrt2_small*.mlxfn
        └── mrt2_small*_state.safetensors
```

The simplest way to fetch them is Magenta RealTime's CLI, which writes exactly
this layout:

```bash
uv venv --python 3.12 && source .venv/bin/activate
uv pip install "magenta-rt[mlx]"

mrt models init                 # resources: MusicCoCa (and SpectroStream)
mrt models download mrt2_small  # the small streaming model, exported as .mlxfn
```

The exported models and the MusicCoCa assets are also published on Hugging
Face at [google/magenta-realtime-2](https://huggingface.co/google/magenta-realtime-2).
Files fetched from there by hand work as long as they end up in the layout
above, or wherever you point the app.

`mrt2_base` (2.4B) needs a Pro or Max chip to keep up in real time. Point
`--model` at its folder to try it.

### EDSL weights

The EDSL engine reads its own weight files from `$MAGENTA_HOME/magenta-rt-v3/edsl/`:
`mrt2_small_weights.safetensors` (the codec in f32, the LM in bf16) and
`mrt2_small_weights_q8.safetensors` (the LM's matrices in 8-bit, which the engine
uses), plus `spectrostream_encoder.safetensors` (the SpectroStream encoder and
the first 12 RVQ codebooks in f32, 37 MB) for audio prefill. Tensors are
256-byte aligned, so they map straight into GPU buffers. To make them:

1. Configure the main CMake build once, which fetches the upstream source.
2. Set up `Tools/Reference` as its README describes (a venv with mlx 0.32.1
   and sequence-layers).
3. Run `.venv/bin/python export_weights.py` there. It downloads the
   `google/magenta-realtime-2` checkpoint, and the encoder's own
   `resources/spectrostream/encoder.safetensors`, on first use (CC-BY-4.0).
   `--only-encoder` writes just the encoder file, `--no-encoder` skips it.
4. Optionally, `make_reference.py` and `make_encoder_reference.py` write the
   reference activations the parity tests compare against.

`MAGNETA_EDSL_LM` points the engine at another LM file and
`MAGNETA_EDSL_ENCODER` at another encoder file. A `.safetensors` `--model`
replaces the codec weights.

### Running

```bash
./build/Apps/Demo/MagnetaPlayer/MagnetaPlayer.app/Contents/MacOS/MagnetaPlayer \
    --model ~/Documents/Magenta/magenta-rt-v3/models/mrt2_small \
    --resources ~/Documents/Magenta/magenta-rt-v3/resources \
    --autoplay
```

Each argument is optional. If both paths exist, the model loads at startup.
Otherwise pick one from the MODEL menu at the top of the prompt panel: it lists
the models under `$MAGENTA_HOME/magenta-rt-v3/models` and can choose any other
model or resources folder. Downloading models from the window is not
implemented; fetch them as described under [Weights](#weights). `--model`
accepts the `.mlxfn` file itself or the folder that holds it. `--surface` opens
on the 2D prompt surface, and `--screenshot <png>` renders the window to a PNG
once it has settled (after the music starts, with `--autoplay`) and quits.

The window follows upstream's MRT2 app: the computer keyboard plays the piano
(A W S E D F T G Y H U J K O L P ;, Z and X for octaves) unless a text field
has the keyboard, and the MIDI INPUT menu picks a MIDI port instead. Audio
prompts and audio prefill read WAV, FLAC and MP3.

The model renders 48 kHz and nothing resamples it. If the output device opens
at another rate, the status line under the controls says so; set the device to
48 kHz in Audio MIDI Setup.

To check the model without an audio device, run the headless tool. It accepts
the same `--model` and `--resources` arguments, plus `--prompt`, `--seconds`
and `--output` for the WAV it writes:

```bash
./build/Apps/Tools/MagnetaRender/MagnetaRender \
    --model ~/Documents/Magenta/magenta-rt-v3/models/mrt2_small \
    --resources ~/Documents/Magenta/magenta-rt-v3/resources \
    --prompt "disco funk" --seconds 20 --output render.wav
```

`--prefill-audio clip.wav` fills the model's context from a 48 kHz WAV (up to
28 s) before it plays; `--prefill-silence` from silence.

## License

MagnetaRT is released under the [MIT License](LICENSE). Magenta RealTime and its
weights are licensed separately by Google, as described above.
