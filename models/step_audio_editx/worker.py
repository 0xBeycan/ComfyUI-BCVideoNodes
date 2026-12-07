"""The Step-Audio-EditX worker: a script run in its own process, under the Python of the venv built
for Step-Audio-EditX (stepfun-ai/Step-Audio-EditX, code Apache-2.0), never imported into ComfyUI's
process to run. Its dependencies (vLLM, transformers 4.57, numpy >= 2.2.6, ...) cannot live in
ComfyUI's environment, so ComfyUI talks to it through pipes (models/step_audio_editx/session.py):

    python worker.py --repo /path/to/Step-Audio-EditX

- The checkout (`--repo`) is put first on this process's own sys.path and this file's folder is taken
  off it, so the checkout's top-level modules (tts, tokenizer, model_loader, utils, config) are the
  ones imported; ComfyUI's sys.path is never touched. The session starts it without PYTHONPATH.
- Requests and replies are JSON lines: one request per line on stdin, one reply per line on the
  process's original stdout. Everything else written to stdout (the Step code's and its libraries'
  prints, C-level writes too) goes to stderr, which the session echoes to ComfyUI's console, so no
  print can break a reply. On start the worker writes {"event": "ready", "protocol": PROTOCOL}.
- A request is {"id": n, "op": ...}; the reply {"id": n, "ok": true, ...} or {"id": n, "ok": false,
  "error": "..."} (the traceback goes to stderr). The ops:
  - load {model_dir, tokenizer_dir, options}: builds StepAudioTokenizer and StepAudioTTS from the
    local folders, as tts_infer.py builds them;
  - edit {input, output, prompt_text, edit_type, edit_info, target_text}: StepAudioTTS.edit on the WAV
    file `input`, its result written to the WAV file `output`; replies {sample_rate, samples};
  - quit: replies, then the worker exits; end of input does the same.
- Audio is passed as WAV files (mono, 32-bit float) in a temporary folder of ComfyUI's; write_wav and
  read_wav are the one reader and writer both processes use.

Standard library only at module level: ComfyUI's process imports this file for write_wav and
read_wav, and the venv's Python runs it.
"""
import argparse
import json
import os
import struct
import sys
import traceback

PROTOCOL = 1
# the vLLM attention backend Step-Audio-EditX sets before importing vLLM (tts_infer.py, app.py:
# "required for alibi_sqrt support")
ATTENTION_BACKEND = "TRITON_ATTN"
# vLLM's request finish reason when the generation stopped at max_model_len
CUT = "length"

_FLOAT = 3  # WAVE_FORMAT_IEEE_FLOAT
_FMT = "<HHIIHHH"  # format tag, channels, rate, bytes per second, block align, bits, extension size


def write_wav(path, data, sample_rate):
    """Writes `data` (the samples of one channel as little-endian float32 bytes) to the WAV file
    `path` at `sample_rate`: IEEE float, mono, with its fact chunk, as non-PCM WAV files are laid out."""
    if len(data) % 4:
        raise ValueError(f"{path}: float32 samples take 4 bytes each, got {len(data)} bytes.")
    fmt = struct.pack(_FMT, _FLOAT, 1, sample_rate, sample_rate * 4, 4, 32, 0)
    fact = struct.pack("<I", len(data) // 4)
    chunks = [(b"fmt ", fmt), (b"fact", fact), (b"data", data)]
    with open(path, "wb") as f:
        f.write(b"RIFF" + struct.pack("<I", 4 + sum(8 + len(body) for _, body in chunks)) + b"WAVE")
        for tag, body in chunks:
            f.write(tag + struct.pack("<I", len(body)))
            f.write(body)


def read_wav(path):
    """(the samples of the mono 32-bit float WAV file `path` as little-endian float32 bytes, its
    sample rate). Raises on any other layout: both processes write their WAV files with write_wav."""
    with open(path, "rb") as f:
        blob = f.read()
    if blob[:4] != b"RIFF" or blob[8:12] != b"WAVE":
        raise ValueError(f"{path} is not a WAV file.")
    fmt = data = None
    at = 12
    while at + 8 <= len(blob):
        tag, size = blob[at:at + 4], struct.unpack_from("<I", blob, at + 4)[0]
        body = blob[at + 8:at + 8 + size]
        if tag == b"fmt ":
            fmt = struct.unpack_from("<HHIIHH", body)
        elif tag == b"data":
            data = body
        at += 8 + size + (size & 1)
    if fmt is None or data is None:
        raise ValueError(f"{path} has no fmt or data chunk.")
    kind, channels, rate, _, _, bits = fmt
    if (kind, channels, bits) != (_FLOAT, 1, 32):
        raise ValueError(f"{path}: expected mono 32-bit float samples, got format {kind}, {channels} channel(s), "
                         f"{bits} bits.")
    return data, rate


def _protocol_stream():
    """The stream the replies go to: the process's original stdout. From here on, whatever else is
    written to stdout, by Python or by C code, goes to stderr."""
    sys.stdout.flush()
    stream = os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8", newline="\n")
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    return stream


def _send(stream, message):
    stream.write(json.dumps(message) + "\n")
    stream.flush()


def _refuse_cut_output(llm, max_model_len):
    """Wraps this vLLM instance's generate (the instance only) so a generation that stopped at
    max_model_len raises instead of handing the vocoder cut speech."""
    generate = llm.generate

    def checked(*args, **kwargs):
        outputs = generate(*args, **kwargs)
        if any(completion.finish_reason == CUT for output in outputs for completion in output.outputs):
            raise RuntimeError(f"the edit reached max_model_len ({max_model_len} tokens, prompt and output) and "
                               f"would come out cut: raise max_model_len or edit a shorter line.")
        return outputs

    llm.generate = checked


def _load(request):
    """StepAudioTTS on the local folders of `request`, as tts_infer.py's load_model builds it."""
    from model_loader import ModelSource  # ty: ignore[import-not-found]  the Step-Audio-EditX checkout's module, on sys.path only in the worker process (main puts --repo first)
    from tokenizer import StepAudioTokenizer  # ty: ignore[import-not-found]  the Step-Audio-EditX checkout's module, on sys.path only in the worker process (main puts --repo first)
    from tts import StepAudioTTS  # ty: ignore[import-not-found]  the Step-Audio-EditX checkout's module, on sys.path only in the worker process (main puts --repo first)

    options = request["options"]
    tokenizer = StepAudioTokenizer(request["tokenizer_dir"], model_source=ModelSource.LOCAL)
    model = StepAudioTTS(request["model_dir"], tokenizer, model_source=ModelSource.LOCAL, **options)
    _refuse_cut_output(model.llm, options["max_model_len"])
    return model


def _edit(model, request):
    """StepAudioTTS.edit on the WAV file request["input"]; its output written to request["output"]."""
    audio, sample_rate = model.edit(prompt_wav_path=request["input"], prompt_text=request["prompt_text"],
                                    edit_type=request["edit_type"], edit_info=request["edit_info"],
                                    target_text=request["target_text"])
    samples = audio.detach().float().cpu().numpy()
    if samples.size != samples.shape[-1]:
        raise ValueError(f"Step-Audio-EditX returned audio of shape {tuple(samples.shape)}, expected one channel.")
    write_wav(request["output"], samples.reshape(-1).astype("<f4").tobytes(), int(sample_rate))
    return {"sample_rate": int(sample_rate), "samples": int(samples.size)}


def serve(requests, replies):
    """Answers the JSON-line requests read from `requests` (a binary stream) on `replies` until a quit
    request or the end of the input."""
    model = None
    for raw in iter(requests.readline, b""):
        request = {}
        try:
            request = json.loads(raw.decode("utf-8"))
            op = request.get("op")
            reply = {}
            if op == "load":
                model = _load(request)
            elif op == "edit":
                if model is None:
                    raise RuntimeError("edit before load: the session loads the model first.")
                reply = _edit(model, request)
            elif op != "quit":
                raise ValueError(f"unknown op {op!r}")
            _send(replies, {"id": request.get("id"), "ok": True, **reply})
            if op == "quit":
                return
        except Exception as error:  # every failure is a reply; the worker keeps serving
            traceback.print_exc()
            _send(replies, {"id": request.get("id"), "ok": False, "error": f"{type(error).__name__}: {error}"})


def main(argv=None):
    parser = argparse.ArgumentParser(description="Step-Audio-EditX worker for ComfyUI-BCVideoNodes.")
    parser.add_argument("--repo", required=True, help="the Step-Audio-EditX checkout")
    args = parser.parse_args(argv)
    replies = _protocol_stream()
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path[:] = [args.repo] + [p for p in sys.path if os.path.abspath(p or os.curdir) != here]
    os.environ["VLLM_ATTENTION_BACKEND"] = ATTENTION_BACKEND
    _send(replies, {"event": "ready", "protocol": PROTOCOL, "python": sys.version.split()[0]})
    serve(sys.stdin.buffer, replies)


if __name__ == "__main__":
    main()
