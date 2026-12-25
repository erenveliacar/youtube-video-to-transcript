# YouTube Video to Transcript

Paste YouTube links, choose the spoken language, and get clean text transcripts. **No subtitles needed.**

The app downloads each video's audio and transcribes it **on your own computer** with [Whisper](https://github.com/SYSTRAN/faster-whisper). No API keys, no accounts, no cloud, free.

![Screenshot of the app](docs/screenshot.png)

## Features

- **Paste a list of links.** Paste one link per row, or paste many at once and each gets its own row.
- **Language per video.** Choose from [100 languages](#supported-languages), or let Whisper detect it. Accuracy varies a lot by language, and only Turkish and English have been tested by the author.
- **Works on any video.** Transcribes the audio itself, so it doesn't need YouTube captions.
- **Downloads ahead.** While one video is being transcribed, the next one is already being downloaded, so less time is spent waiting for the network (not yet tested).
- **Two videos at the same time on a big GPU** (not yet tested). An experimental option that is off by default. See [Two videos at the same time](#two-videos-at-the-same-time).
- **Runs locally.** Your audio and transcripts stay on your machine.
- **Uses your GPU automatically.** Works with CUDA-capable (NVIDIA) GPUs and falls back to the CPU when there is none.
- **Apple GPU on a Mac** (not yet tested). An experimental option that is off by default. See [Apple GPU](#4-apple-gpu-macos-experimental).
- **Choose speed or accuracy.** Six Whisper models, from `tiny` to `large-v3`.
- **Optional timestamps.** Get `[00:12:34]` before each line, so you can jump to that moment in the video.
- **Translate to English.** Turn Turkish (or any other) speech into an English transcript.
- **Keeps only the text.** Transcripts are saved in `transcripts/`. The audio is downloaded in the original format YouTube serves (no conversion, so no extra quality loss) and deleted automatically once its transcript is saved. If transcription fails, the audio stays in `audio/` so you can retry.
- **Your own files too.** Transcribe audio or video files you already have (mp3, m4a, wav, mp4, ...): [drop them onto the page](#your-own-audio-and-video-files) (not yet tested), or use the [command line](#command-line). Your files are never changed or deleted.
- **Command-line mode.** Use it from the terminal or in your own scripts.

## Quick start

1. **Clone the repository** (if you don't have Git, use **Code → Download ZIP** and unzip it instead; the folder is then called `youtube-video-to-transcript-main`):

   ```bash
   git clone https://github.com/erenveliacar/youtube-video-to-transcript.git
   cd youtube-video-to-transcript
   ```

2. **Install Python 3.13** if you don't have it. See the section for your system below.

3. **Start the app.** Run the command for your system in a terminal opened inside the project folder (the `cd` above puts you there).

   Windows (PowerShell):

   ```powershell
   .\start.bat
   ```

   Ubuntu and macOS:

   ```bash
   ./start.sh
   ```

   Prefer no terminal? On Windows, double-click `start.bat`. On macOS, double-click `start.command`.

The first start installs everything and takes a few minutes. After that the app opens in your browser.

## Contents

- [Windows 10 / 11](#windows-10--11)
- [Ubuntu 24.04](#ubuntu-2404)
- [macOS](#macos)
- [Using the app](#using-the-app)
- [Command line](#command-line)
- [Choosing a model](#choosing-a-model)
- [Supported languages](#supported-languages)
- [Troubleshooting](#troubleshooting)
- [Future work](#future-work)

**What every system needs:** Python 3.10 to 3.14 (3.13 recommended; 3.15 is not supported yet), an internet connection, and 0.5–3 GB of free disk space for the Whisper model, which downloads automatically the first time you use it. A GPU is optional, but makes transcription many times faster. It must be a CUDA-capable NVIDIA GPU (AMD and Intel GPUs are not supported, and for Apple GPUs there is only an [experimental option](#4-apple-gpu-macos-experimental)), and what matters most is its video memory (VRAM): about 6 GB or more for the default `large-v3` model. With less VRAM, choose a smaller model (see [Choosing a model](#choosing-a-model)). Without a compatible GPU (for example on a Mac), the app runs on the CPU. It works, but more slowly. Everything else, including the JavaScript runtime that YouTube downloads need, is installed into the app's own folder. You don't need to install CUDA or ffmpeg.

---

## Windows 10 / 11

### 1. Prerequisites (Windows)

1. **Python 3.13.** Download it from [python.org/downloads](https://www.python.org/downloads/) and, in the installer, tick **Add python.exe to PATH**. Or install it from a terminal:

   ```powershell
   winget install Python.Python.3.13
   ```

2. **NVIDIA GPU only:** install the latest driver from [nvidia.com/drivers](https://www.nvidia.com/drivers). Then open a new terminal and run `nvidia-smi`. If it prints your GPU, you're ready.

3. **Microsoft Visual C++ Runtime.** Most PCs already have it. If `start.bat` says it is missing, install it from [aka.ms/vs/17/release/vc_redist.x64.exe](https://aka.ms/vs/17/release/vc_redist.x64.exe) or with `winget install Microsoft.VCRedist.2015+.x64`.

4. **The Windows page file must be on** (it is by default). If it was turned off, transcription fails with "bad allocation". See [Troubleshooting](#troubleshooting).

### 2. Install (Windows)

Get the project (see [Quick start](#quick-start)), then double-click `start.bat` in File Explorer. Or, in PowerShell inside the project folder:

```powershell
.\start.bat
```

The first run creates a virtual environment in `.venv` and installs everything. This takes a few minutes. With an NVIDIA GPU, it also downloads the NVIDIA libraries the app needs (cuBLAS and cuDNN, about 1.3 GB) into the app's own folder. When it is done, the app opens in your browser.

### 3. Run (Windows)

Double-click `start.bat` (or run `.\start.bat` in the project folder). The app opens in your browser at <http://127.0.0.1:8765>.

- Keep the black window that opens with it open while you use the app. Close it, or press `Ctrl+C` in it, to stop the app.
- When the app uses the GPU, the page shows *Running on NVIDIA … (GPU)*.
- If the app is already running, starting it again just opens the existing page instead of a second copy, so two transcriptions never share the GPU.
- To force the CPU even when a GPU is available, run this in PowerShell: `$env:TRANSCRIPT_DEVICE="cpu"; .\start.bat`

Tested on Windows 11 with an RTX 4060 Laptop GPU and Python 3.13: `large-v3` transcribes a 10-minute Turkish video in about 30 seconds.

---

## Ubuntu 24.04

### 1. Prerequisites (Ubuntu)

1. **Python and venv.** Ubuntu 24.04 comes with Python 3.12, which works. Add the virtual-environment module:

   ```bash
   sudo apt update
   sudo apt install -y python3 python3-venv
   ```

2. **NVIDIA GPU only:** check that the driver works:

   ```bash
   nvidia-smi
   ```

   If it prints your GPU, you're ready. Otherwise, install the driver and restart the computer:

   ```bash
   sudo ubuntu-drivers install
   sudo reboot
   ```

### 2. Install (Ubuntu)

Get the project (see [Quick start](#quick-start)), open a terminal in the project folder, and run:

```bash
./start.sh
```

The first run creates a virtual environment in `.venv` and installs everything. This takes a few minutes. With an NVIDIA GPU, it also installs the one NVIDIA library the app needs (cuBLAS) into the app's own folder. When it is done, the app opens in your browser.

Optional: add the app to your app menu, so you can start it without a terminal:

```bash
./start.sh --install-shortcut
```

### 3. Run (Ubuntu)

```bash
./start.sh
```

in the project folder, or search for *YouTube Video to Transcript* in the app menu if you added the shortcut. The app opens in your browser at <http://127.0.0.1:8765>.

- Keep the terminal open while you use the app. Press `Ctrl+C` in it to stop the app.
- When the app uses the GPU, the page shows *Running on NVIDIA … (GPU)*.
- If the app is already running, starting it again just opens the existing page instead of a second copy.
- To force the CPU even when a GPU is available: `TRANSCRIPT_DEVICE=cpu ./start.sh`

Tested on Ubuntu 24.04 with an RTX 4060 Laptop GPU: `large-v3` transcribes a 10-minute Turkish video in about 30 seconds, and a 25-minute video in about one minute.

---

## macOS

> **Note:** on a Mac the app runs on the **CPU only**. Macs do have a GPU, but the Whisper engine this app uses ([faster-whisper](https://github.com/SYSTRAN/faster-whisper)) can use NVIDIA GPUs and does not support Apple's GPU. It works, but it is much slower: on an Apple M1, the `small` model needs about 3.5 minutes for a 10-minute video, while an RTX 4060 Laptop GPU does the same video with the more accurate `large-v3` model in about 30 seconds. For many or long videos, a PC with an NVIDIA GPU is a better choice. There is also an [experimental option for the Apple GPU](#4-apple-gpu-macos-experimental).

### 1. Prerequisites (macOS)

1. **Homebrew**, the package manager for macOS. If you don't have it, follow the one-line install at [brew.sh](https://brew.sh).

2. **Python 3.13:**

   ```bash
   brew install python@3.13
   ```

### 2. Install (macOS)

Get the project (see [Quick start](#quick-start)), open Terminal in the project folder, and run:

```bash
./start.sh
```

The first run creates a virtual environment in `.venv` and installs everything. This takes a few minutes. When it is done, the app opens in your browser.

### 3. Run (macOS)

```bash
./start.sh
```

in the project folder, or double-click `start.command` in Finder. The app opens in your browser at <http://127.0.0.1:8765>.

- Keep the Terminal window open while you use the app. Press `Ctrl+C` in it to stop the app.
- The page shows *Running on CPU*. That is expected on a Mac.
- The default model on a Mac is `small`, the practical choice for the CPU. Bigger models are more accurate but take several times longer.
- Plug a MacBook into power for long videos. Transcription keeps the processor fully busy, and the Mac gets warm.

### 4. Apple GPU (macOS, experimental)

**This is an experimental option and off by default** (not yet tested). It has never run on a real Mac yet, so it may not work, and nobody has measured whether it is faster. It uses a second Whisper engine, [whisper.cpp](https://github.com/ggml-org/whisper.cpp), which can use the GPU of a Mac with Apple Silicon (M1 or newer).

1. **Install whisper.cpp:**

   ```bash
   brew install whisper-cpp
   ```

2. **Measure it on your Mac.** This transcribes one of your audio or video files with both engines, and prints how long each one took and how similar the two transcripts are. A file of 5 to 10 minutes is a good choice:

   ```bash
   .venv/bin/python benchmark_mac.py FILE --model small
   ```

3. **If it is clearly faster, start the app with it:**

   ```bash
   TRANSCRIPT_ENGINE=whisper.cpp ./start.sh
   ```

   The page then shows *Running on Apple GPU (experimental)*. The same setting works for the [command line](#command-line).

- whisper.cpp needs the models in its own format, so each model is downloaded again the first time you use it (0.1 to 3 GB).
- The GPU uses the normal memory of the Mac: about 1 GB for `small`, 2 GB for `medium` and 4 GB for `large-v3`. The default model is still `small`.
- If whisper.cpp fails, the page tells you why, and the app continues on the CPU until you restart it.

---

## Using the app

1. Paste a YouTube link into the empty row, or add [your own files](#your-own-audio-and-video-files). A new empty row appears below it.
2. Pick the spoken language next to each link, or **Auto-detect**. The list has [100 languages](#supported-languages): click it and type the first letters of a name to jump to it.
3. Choose a model, and turn on timestamps or translation if you want them.
4. Click **Transcribe**.

Videos are transcribed one at a time, and each row shows its progress. While one video is being transcribed, the next one is already being downloaded (not yet tested). When its row says **Downloaded, waiting**, it is ready and waits for its turn. You can still remove it, and its audio is deleted too.

When a row says **Done**, you can:

- click **View** to read the transcript, or copy it,
- click **⬇** to download it as a `.txt` file,
- click **Open transcripts folder** to see all the files.

You can keep adding links while others are being processed. Only individual video links work; playlist and channel links are refused.

Each transcript is a UTF-8 text file in `transcripts/`, named after the video or file:

```
Title: How to Start Training
Source: https://www.youtube.com/watch?v=VIDEO_ID
Language: tr
Model: large-v3
Date: 2026-12-21
----------------------------------------

[00:00:00] Hello everyone, welcome to another video.
[00:00:04] Today we're talking about ...
```

### Your own audio and video files

You can also transcribe files that are already on your computer (not yet tested). There are two ways to add them, and you can mix them with links:

- **Drop them onto the page**, or click **+ Add files**. A browser doesn't tell the app where a dropped file is, so the app works on a copy. The copy needs free disk space, and it is deleted when its transcript is saved or when you remove the row.
- **Paste the full path of a file** into a row, just like a link. The app then reads the file where it is, without a copy. This is the better way for very large files. To copy a path on Windows, right-click the file and choose **Copy as path** (on Windows 10, hold `Shift` while you right-click). On a Mac, select the file in Finder and press `Option+Command+C`. On Ubuntu, `realpath my-recording.m4a` in a terminal prints it. Quotes around the path are fine.

The app accepts the usual audio and video types, such as mp3, m4a, wav, flac, ogg, opus, mp4, mov, mkv and webm. If a file is of another type, is damaged or has no sound, its row says so.

Your own files are never changed or deleted. If `transcripts/` already has a transcript with the same name, the new one gets a number, for example `my-recording (2).txt`.

### Two videos at the same time

**This is an experimental option and off by default** (not yet tested). Normally the app transcribes one video at a time, because one video already keeps the GPU busy. With an NVIDIA GPU that has a lot of free video memory, it can transcribe two at the same time. Nobody has measured yet whether this saves any time. It can even be slower, so measure it on your own computer first:

```bash
# Ubuntu. On Windows, use .venv\Scripts\python instead of .venv/bin/python
.venv/bin/python benchmark_parallel.py FILE1 FILE2 FILE3 FILE4 --model small
```

Take four or more audio or video files of similar length, each at least a few minutes long. (`transcript.py download`, see [Command line](#command-line), keeps the audio of YouTube videos in `audio/`.) The script transcribes them one at a time and two at a time, and prints how long each way took.

If two at a time is clearly faster, start the app with `--parallel`:

- Windows (PowerShell): `.\start.bat --parallel`
- Ubuntu: `./start.sh --parallel`

Setting the environment variable `TRANSCRIPT_PARALLEL=on` does the same. The top of the page then says *up to 2 videos at the same time (experimental)*.

A second video starts only if it uses the same model as the first one and the GPU reports enough free video memory. The numbers are deliberately high estimates, not measurements:

| Model | Free video memory needed |
| --- | --- |
| `tiny`, `base` | 1 GB |
| `small` | 2 GB |
| `medium` | 5 GB |
| `large-v3-turbo` | 6 GB |
| `large-v3` | 10 GB |

Otherwise videos are transcribed one at a time, as usual. On the CPU it is always one at a time. If there is an error, for example because the video memory is full, the app transcribes the affected video again and stays with one at a time until you restart it.

## Command line

Run `start.bat` or `./start.sh` once first, so the virtual environment exists. Then, in a terminal opened in the project folder, use the Python inside it: `.venv/bin/python` on Ubuntu and macOS, `.venv\Scripts\python` on Windows.

Examples for Ubuntu and macOS:

```bash
# Download and transcribe (the downloaded audio is deleted afterwards)
.venv/bin/python transcript.py run "https://www.youtube.com/watch?v=VIDEO_ID" --lang tr

# Several videos, English, with timestamps
.venv/bin/python transcript.py run URL1 URL2 URL3 --lang en --timestamps

# Only download the audio (kept in audio/)
.venv/bin/python transcript.py download URL1 URL2

# Only transcribe audio or video files you already have (mp3, m4a, wav, webm, mp4, ...)
# Your own files are never deleted.
.venv/bin/python transcript.py transcribe my-recording.m4a --lang tr --model medium
```

<details>
<summary>Windows (PowerShell)</summary>

```powershell
# Download and transcribe (the downloaded audio is deleted afterwards)
.venv\Scripts\python transcript.py run "https://www.youtube.com/watch?v=VIDEO_ID" --lang tr

# Several videos, English, with timestamps
.venv\Scripts\python transcript.py run URL1 URL2 URL3 --lang en --timestamps

# Only download the audio (kept in audio/)
.venv\Scripts\python transcript.py download URL1 URL2

# Only transcribe audio or video files you already have (mp3, m4a, wav, webm, mp4, ...)
# Your own files are never deleted.
.venv\Scripts\python transcript.py transcribe my-recording.m4a --lang tr --model medium
```

</details>

| Option | Meaning |
| --- | --- |
| `--lang CODE` | Spoken language: a code such as `tr`, `en`, `de` or `ja`, or `auto` (default: `auto`). All codes are in [Supported languages](#supported-languages) |
| `--model NAME` | `tiny`, `base`, `small`, `medium`, `large-v3-turbo`, `large-v3` (default: `large-v3` on a GPU, `small` on CPU) |
| `--timestamps` | Add `[hh:mm:ss]` before each line |
| `--translate` | Translate the speech into English |

## Choosing a model

Bigger models are more accurate but slower. Each model is downloaded once and then reused.

| Model | Download | Speed | Accuracy |
| --- | --- | --- | --- |
| `tiny` | 75 MB | fastest | rough |
| `base` | 145 MB | very fast | basic |
| `small` | 480 MB | fast | good (default on CPU) |
| `medium` | 1.5 GB | slower | very good |
| `large-v3-turbo` | 1.6 GB | fast | close to `large-v3`, but can't translate |
| `large-v3` | 3 GB | slowest | best (default on GPU) |

On a GPU with enough video memory, even `large-v3` is fast, because several pieces of audio are processed at once. On a CPU, `small` is the practical choice: a 10-minute video takes a few minutes and keeps the processor fully busy. For Turkish, the larger models noticeably reduce mistakes in names and technical terms. Cantonese works only with `large-v3` and `large-v3-turbo`; the smaller models don't know it.

## Supported languages

The app supports the 100 languages that Whisper can transcribe. Pick one next to each link, or choose **Auto-detect**. In the command line, use the code with `--lang`, for example `--lang de`. Accuracy varies a lot by language, and only Turkish and English have been tested by the author. Cantonese (`yue`) works only with the `large-v3` and `large-v3-turbo` models.

<details>
<summary>Show all 100 languages</summary>

| Code | Language | Code | Language | Code | Language |
| --- | --- | --- | --- | --- | --- |
| `af` | Afrikaans | `haw` | Hawaiian | `pt` | Portuguese |
| `sq` | Albanian | `he` | Hebrew | `pa` | Punjabi |
| `am` | Amharic | `hi` | Hindi | `ro` | Romanian |
| `ar` | Arabic | `hu` | Hungarian | `ru` | Russian |
| `hy` | Armenian | `is` | Icelandic | `sa` | Sanskrit |
| `as` | Assamese | `id` | Indonesian | `sr` | Serbian |
| `az` | Azerbaijani | `it` | Italian | `sn` | Shona |
| `ba` | Bashkir | `ja` | Japanese | `sd` | Sindhi |
| `eu` | Basque | `jw` | Javanese | `si` | Sinhala |
| `be` | Belarusian | `kn` | Kannada | `sk` | Slovak |
| `bn` | Bengali | `kk` | Kazakh | `sl` | Slovenian |
| `bs` | Bosnian | `km` | Khmer | `so` | Somali |
| `br` | Breton | `ko` | Korean | `es` | Spanish |
| `bg` | Bulgarian | `lo` | Lao | `su` | Sundanese |
| `my` | Burmese | `la` | Latin | `sw` | Swahili |
| `yue` | Cantonese | `lv` | Latvian | `sv` | Swedish |
| `ca` | Catalan | `ln` | Lingala | `tl` | Tagalog |
| `zh` | Chinese | `lt` | Lithuanian | `tg` | Tajik |
| `hr` | Croatian | `lb` | Luxembourgish | `ta` | Tamil |
| `cs` | Czech | `mk` | Macedonian | `tt` | Tatar |
| `da` | Danish | `mg` | Malagasy | `te` | Telugu |
| `nl` | Dutch | `ms` | Malay | `th` | Thai |
| `en` | English | `ml` | Malayalam | `bo` | Tibetan |
| `et` | Estonian | `mt` | Maltese | `tr` | Turkish |
| `fo` | Faroese | `mi` | Maori | `tk` | Turkmen |
| `fi` | Finnish | `mr` | Marathi | `uk` | Ukrainian |
| `fr` | French | `mn` | Mongolian | `ur` | Urdu |
| `gl` | Galician | `ne` | Nepali | `uz` | Uzbek |
| `ka` | Georgian | `no` | Norwegian | `vi` | Vietnamese |
| `de` | German | `nn` | Norwegian Nynorsk | `cy` | Welsh |
| `el` | Greek | `oc` | Occitan | `yi` | Yiddish |
| `gu` | Gujarati | `ps` | Pashto | `yo` | Yoruba |
| `ht` | Haitian Creole | `fa` | Persian |  |  |
| `ha` | Hausa | `pl` | Polish |  |  |

</details>

## Troubleshooting

**Both systems**

- **A download fails with "Sign in to confirm" or "unavailable".** YouTube often changes how it serves videos. Update the downloader and try again:
  - Windows: `.venv\Scripts\python -m pip install -U yt-dlp`
  - Ubuntu, macOS: `.venv/bin/python -m pip install -U yt-dlp`
- **A download fails with "HTTP Error 403: Forbidden".** YouTube requires a JavaScript runtime. The app installs one (Deno) automatically. If it is missing, reinstall it:
  - Windows: `.venv\Scripts\python -m pip install -U deno "yt-dlp[default]"`
  - Ubuntu, macOS: `.venv/bin/python -m pip install -U deno "yt-dlp[default]"`
- **"This link is a playlist or channel."** Only individual video links are supported. Open the video and copy its own link.
- **"There is not enough free disk space for a copy of this file."** The app works on a copy of a dropped file. Free some space, or paste the file's full path into the row instead: then the app reads it in place (see [Your own audio and video files](#your-own-audio-and-video-files)).
- **The page says *Running on CPU* even though you have an NVIDIA GPU.** Run `nvidia-smi`. If it fails, install the driver (see the prerequisites for your system), restart the computer, and start the app again.
- **A laptop is slow on the GPU.** Plug it into power. On battery, laptop GPUs run at a fraction of their speed.
- **The first video takes a long time to start.** The Whisper model is downloading. This happens only once per model.
- **Something is broken after an update.** Delete the `.venv` folder and start the app again. It reinstalls everything.

**Windows**

- **"Python 3.10 to 3.14 is required".** Install Python 3.13 (see [prerequisites](#1-prerequisites-windows)), then open a new terminal or double-click `start.bat` again.
- **Transcription fails with "bad allocation" or another out-of-memory error, even though memory looks free.** The Windows page file is probably turned off. Open *View advanced system settings* → *Performance* → *Settings* → *Advanced* → *Virtual memory* → *Change*, tick *Automatically manage paging file size for all drives*, and restart the computer.
- **The project is inside a OneDrive folder.** OneDrive will try to upload the large `.venv` folder (over 2 GB with GPU support). Keep the project in a folder outside OneDrive, for example `C:\Users\<you>\youtube-video-to-transcript`.

**Ubuntu**

- **"Could not create the virtual environment".** Install the venv module: `sudo apt install python3-venv`, then run `./start.sh` again.
- **`./start.sh: Permission denied`.** Make it executable: `chmod +x start.sh`.

**macOS**

- **"start.command cannot be opened because it is from an unidentified developer".** Right-click `start.command`, choose **Open**, then **Open** again. Or start the app from Terminal with `./start.sh`.
- **`./start.sh: Permission denied`.** Make it executable: `chmod +x start.sh start.command`.

## Future work

**The Apple GPU as the normal choice on a Mac.** The app has an [experimental option](#4-apple-gpu-macos-experimental) for it, but it still has to be tried on a real Mac. If `benchmark_mac.py` shows that it is clearly faster and the transcripts are just as good, it could become the default on Apple Silicon. [mlx-whisper](https://github.com/ml-explore/mlx-examples/tree/main/whisper) (Apple's MLX) is another engine that could be compared. Windows and Ubuntu keep using faster-whisper.

**More than one video at a time, if it is worth it.** The app has an [experimental option](#two-videos-at-the-same-time) for two videos, but it has not been measured on a big GPU yet. If `benchmark_parallel.py` shows that it clearly saves time, the option could become easier to turn on and allow more than two. If it doesn't, it can be removed again.

## Legal

Only download and transcribe content you have the right to use, and respect YouTube's Terms of Service and the creators' copyright. This tool is meant for personal research, accessibility, and note-taking.

## License

[MIT](LICENSE)
