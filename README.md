# file2video

Drop any file in, get a video out. Drop that video back in, get the original file (same name, same bytes) back.

## Run it

**Windows:** double-click `start.bat`. It checks for Python and ffmpeg (installing them with winget if missing), sets up a private virtual environment, installs the packages, starts the server and opens your browser. If it had to install Python or ffmpeg, it will ask you to close the window and run it once more so Windows picks up the new PATH.

**Manual / macOS / Linux:**

You need Python 3.9+ and **ffmpeg** (with `ffprobe`) on your PATH.

```bash
pip install -r requirements.txt
python backend/app.py
```

Open http://127.0.0.1:5000. The page loads React from the unpkg CDN, so the browser needs internet access.

Optional environment variables: `PORT` (5000), `HOST` (127.0.0.1), `F2V_MAX_MB` (upload limit, 2048), `F2V_JOB_TTL` (seconds results are kept, 1800).

## How the encoding works

Everything in the video is raw bytes packed **3 per pixel** as R, G, B, left to right, top to bottom, frame after frame:

| Part       | Size     | Content                              |
|------------|----------|--------------------------------------|
| magic      | 4 bytes  | `F2V1`                               |
| name_len   | 2 bytes  | big-endian                           |
| name       | variable | original file name (UTF-8, max 255 bytes) |
| size       | 8 bytes  | original file size, big-endian       |
| crc32      | 4 bytes  | CRC32 of the original file           |
| data       | `size`   | the file's bytes                     |
| padding    | rest     | zeros, to fill the last frame        |

So `Hello ` = `48 65 6C 6C 6F 20` becomes pixel (72,101,108) then pixel (108,111,32).
Frame size comes from the video itself, so the decoder needs no settings.

Frames are piped to ffmpeg and stored with **FFV1 (lossless) in a `.mkv`**. The decoder reads the pixels back, strips the header and padding, and checks the CRC32 before handing you the file.

## Limits worth knowing

- **Lossless only.** Play the `.mkv` with VLC or mpv; browsers can't. If a video is re-compressed (uploaded to YouTube, sent through a chat app that transcodes, converted to MP4 with H.264) the pixels change and decoding fails the checksum check. A robust mode that survives lossy compression is possible (bigger blocks, fewer bits per pixel, error correction) but is not built.
- **The video is not smaller than the file.** Random or already-compressed data (zip, jpg, mp4) doesn't compress, so expect the video to be slightly larger than the input.
- **Small files are very short videos.** A text file fits in one frame, which at 60 fps lasts 1/60 of a second. That's expected: each frame holds 691,200 bytes at 640×360.
- Results live in a temp folder and are deleted after 30 minutes or when you click "Convert another". There's no database and nothing else is stored.
- The Flask server here is the development server. For anything public, put it behind gunicorn or similar and add authentication.

## Layout

```
backend/codec.py     file <-> frames <-> ffmpeg (the actual converter)
backend/app.py       Flask API: upload, progress polling, download, preview
frontend/index.html  React UI (no build step)
```
