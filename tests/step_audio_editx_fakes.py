"""The `editx` Names the Step-Audio-EditX test bodies read pack names through (tests/names.py), and a
fake Step-Audio-EditX checkout.

`checkout(tmp_path)` writes a fake of the checkout the worker imports from: model_loader.py
(ModelSource), tokenizer.py (StepAudioTokenizer) and tts.py (StepAudioTTS, with the signatures of
stepfun-ai/Step-Audio-EditX a652e87), next to two weight folders. The real worker
(models/step_audio_editx/worker.py) runs it in a real subprocess under the test's own Python, so
the tests drive the real protocol, pipes, threads and timeouts. The fake records every call as a JSON
line in <checkout>/calls.jsonl, and acts on a few words in the prompt text:

- an edit returns the input's samples halved, then three samples of 0.25, at 24 kHz, as a [1, n]
  "tensor" (the chain .detach().float().cpu().numpy() the worker calls);
- "crash": the worker process exits with code 3 mid-edit, after a line on stderr;
- "orphan": the edit starts a child process that sleeps (as vLLM starts its engine process), records
  its pid, and the worker exits with code 3;
- "hang": the edit sleeps for a minute;
- "fail": the edit raises ValueError;
- "noise": the edit prints to stdout, from Python and from a raw write to file descriptor 1;
- "cut": vLLM's generate reports finish_reason "length".

`fake_worker(tmp_path, lines)` writes a worker script that answers every line with the next of
`lines`, for the protocol's error paths.

Standard library only at module level.
"""
import json
import os
import textwrap

from names import Names, Ref, Seam, refs, seams

editx = Names("editx", {
    "worker_module": Ref("models.step_audio_editx.worker"),
    **refs("models.step_audio_editx.worker", "PROTOCOL", "ATTENTION_BACKEND", "write_wav", "read_wav"),
    **refs("models.step_audio_editx.session", "Session", "WorkerError", "TAIL_LINES", "worker_env"),
    **seams("models.step_audio_editx.session", "QUIT_TIMEOUT_S"),
    **refs("models.step_audio_editx.engine", "NAME", "REPO", "TOKENIZER_REPO", "INFOS", "EDITS", "NEEDS_TEXT",
           "Settings", "split_edit", "venv_python", "worker_settings",
           "weights_bytes", "worker", "_worker", "MODEL_FILES", "TOKENIZER_FILES"),
    **seams("models.step_audio_editx.engine", "edit", "unload"),
    "make_room": Seam(Ref("models.common.engine", "make_room")),
    # the pack's downloader, which an empty weight folder's files come through
    **seams("models.common.download", "download"),
    **refs("pipelines.speech_edit", "ALL", "StepAudioEditConfig", "selected", "target_texts", "rebuild",
           "edit_speech"),
    **refs("nodes.speech_edit", "BCVStepAudioEdit"),
    **refs("libs.audio", "audio_dict", "resample"),
    **refs("libs.av_types", "SPEECH_TYPE"),
    "AUDIO_CATEGORY": Ref("nodes.common", "AUDIO"),
    "drop_cached_models": Ref("nodes.full_clear", "drop_cached_models"),
})

MODEL_LOADER = '''
class ModelSource:
    MODELSCOPE = "modelscope"
    HUGGINGFACE = "huggingface"
    LOCAL = "local"
    AUTO = "auto"
'''

TOKENIZER = '''
from model_loader import ModelSource
from tts import record


class StepAudioTokenizer:
    def __init__(self, encoder_path, model_source=ModelSource.AUTO,
                 funasr_model_id="dengcunqin/speech_paraformer-large_asr_nat-zh-cantonese-en-16k-vocab8501-online"):
        record("tokenizer", encoder_path=encoder_path, model_source=model_source)
'''

TTS = '''
import json
import os
import sys
import time

import numpy as np

from __main__ import read_wav  # the worker's own reader: the worker runs as __main__
from model_loader import ModelSource

CALLS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "calls.jsonl")


def record(name, **fields):
    with open(CALLS, "a", encoding="utf-8") as f:
        f.write(json.dumps({"name": name, "pid": os.getpid(), **fields}) + "\\n")


class Completion:
    def __init__(self, finish_reason):
        self.finish_reason = finish_reason


class RequestOutput:
    def __init__(self, finish_reason):
        self.outputs = [Completion(finish_reason)]


class LLM:
    finish_reason = "stop"

    def generate(self, prompts, sampling_params=None, use_tqdm=True):
        return [RequestOutput(self.finish_reason)]


class Tensor:
    def __init__(self, array):
        self.array = array

    def detach(self):
        return self

    def float(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.array


class StepAudioTTS:
    def __init__(self, model_path, audio_tokenizer, model_source=ModelSource.AUTO, tts_model_id=None,
                 quantization=None, tensor_parallel_size=1, gpu_memory_utilization=0.5, max_model_len=8192,
                 enforce_eager=False, dtype="bfloat16", kv_cache_dtype=None, max_num_seqs=None,
                 max_num_batched_tokens=None, cosyvoice_dtype="float32", cosyvoice_cuda_graph=True):
        record("tts", model_path=model_path, model_source=model_source, tts_model_id=tts_model_id,
               quantization=quantization, gpu_memory_utilization=gpu_memory_utilization,
               max_model_len=max_model_len, enforce_eager=enforce_eager, dtype=dtype,
               kv_cache_dtype=kv_cache_dtype, max_num_seqs=max_num_seqs, cosyvoice_dtype=cosyvoice_dtype,
               cosyvoice_cuda_graph=cosyvoice_cuda_graph, tokenizer=type(audio_tokenizer).__name__,
               attention_backend=os.environ.get("VLLM_ATTENTION_BACKEND"), path=sys.path,
               pythonpath=os.environ.get("PYTHONPATH"), alloc_conf=os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
               cwd=os.getcwd())
        self.llm = LLM()

    def edit(self, prompt_wav_path, prompt_text, edit_type, edit_info=None, target_text=None):
        data, rate = read_wav(prompt_wav_path)
        samples = np.frombuffer(data, dtype="<f4")
        record("edit", prompt_text=prompt_text, edit_type=edit_type, edit_info=edit_info, target_text=target_text,
               rate=rate, samples=samples.tolist())
        if "orphan" in prompt_text:
            import subprocess
            child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
            record("child", child=child.pid)
            os._exit(3)
        if "crash" in prompt_text:
            sys.stderr.write("fake: crashing\\n")
            sys.stderr.flush()
            os._exit(3)
        if "hang" in prompt_text:
            time.sleep(60)
        if "fail" in prompt_text:
            raise ValueError("fake edit failed")
        if "noise" in prompt_text:
            print("a print to stdout")
            sys.stdout.flush()
            os.write(1, b"a raw write to stdout\\n")
        if "cut" in prompt_text:
            self.llm.finish_reason = "length"
        self.llm.generate([{"prompt_token_ids": [1, 2, 3]}], None, use_tqdm=False)
        out = np.concatenate([samples * 0.5, np.full(3, 0.25, dtype=np.float32)]).astype(np.float32)
        return Tensor(out[None]), 24000
'''

# the weight folders' files and their sizes: the full clear counts the weight files only
MODEL_FILES = {"config.json": 10, "model-00001-of-00002.safetensors": 1000, "CosyVoice-300M-25Hz/flow.pt": 300}
TOKENIZER_FILES = {"speech_tokenizer_v1.onnx": 50, "README.md": 7}


def write_files(folder, files):
    for name, size in files.items():
        path = os.path.join(folder, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.write(b"x" * size)


def checkout(tmp_path):
    """(the fake checkout's folder, the model folder, the tokenizer folder) under `tmp_path`."""
    repo, model, tokenizer = (tmp_path / "Step-Audio-EditX", tmp_path / "weights" / "model",
                              tmp_path / "weights" / "tokenizer")
    repo.mkdir()
    for name, source in (("model_loader.py", MODEL_LOADER), ("tokenizer.py", TOKENIZER), ("tts.py", TTS)):
        (repo / name).write_text(textwrap.dedent(source), encoding="utf-8")
    write_files(str(model), MODEL_FILES)
    write_files(str(tokenizer), TOKENIZER_FILES)
    return str(repo), str(model), str(tokenizer)


def calls(repo):
    """The fake's recorded calls, in order."""
    path = os.path.join(repo, "calls.jsonl")
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def fake_worker(tmp_path, lines):
    """A worker script that writes `lines` (strings) to stdout, one per line it reads, then waits for
    the end of its input."""
    path = tmp_path / "fake_worker.py"
    path.write_text(textwrap.dedent(f'''
        import sys
        LINES = {list(lines)!r}
        for line in LINES:
            sys.stdout.write(line + "\\n")
            sys.stdout.flush()
            if not sys.stdin.readline():
                break
        sys.stdin.read()
    '''), encoding="utf-8")
    return str(path)
