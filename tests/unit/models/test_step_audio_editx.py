"""models/step_audio_editx/: the worker run in a real subprocess under this test's Python, on a fake
Step-Audio-EditX checkout (tests/step_audio_editx_fakes.py), so the protocol, the pipes, the reader
threads, the timeouts and the restarts are the real ones. States: the worker's isolation (the
checkout first on its own path, its own folder and PYTHONPATH off it, vLLM's attention backend set,
replies safe from prints); the model built from the local folders with tts_infer.py's options; the
edit's API call and its iterations (each round on the previous output; a paralinguistic edit's
later rounds told its new text, as the official app does); one worker kept across edits, another
started for other settings and after a crash; the error paths (an error reply, a crash, a hang, a
cut generation, a missing Python, a line that is not a reply); unload and the full clear."""
import os
import struct
import sys

import numpy as np
import pytest
import torch

import step_audio_editx_fakes as fakes
from step_audio_editx_fakes import editx


@pytest.fixture
def step(monkeypatch, tmp_path):
    """The fake checkout and weights, ComfyUI's temp folder under tmp_path, the VRAM make_room
    recorded; the worker stopped after the test."""
    import comfy.model_management as mm
    import folder_paths

    repo, model, tokenizer = fakes.checkout(tmp_path)
    monkeypatch.setattr(folder_paths, "temp_directory", str(tmp_path / "temp"))
    monkeypatch.setattr(mm, "get_total_memory", lambda dev=None, torch_total_too=False: 32 * 2**30)
    rooms = []
    monkeypatch.setattr(editx, "make_room", lambda nbytes: rooms.append(nbytes))
    yield type("Step", (), {"repo": repo, "model": model, "tokenizer": tokenizer, "rooms": rooms,
                            "temp": str(tmp_path / "temp")})
    editx.unload()


def settings(step, **changes):
    values = dict(python=sys.executable, repo_dir=step.repo, model_dir=step.model, tokenizer_dir=step.tokenizer,
                  gpu_memory_utilization=0.5, max_model_len=3072, enforce_eager=False, cosyvoice_dtype="bfloat16",
                  cosyvoice_cuda_graph=True)
    values.update(changes)
    return editx.worker_settings(**values)


def run(step, samples, text="hello", edit_type="emotion", edit_info="happy", target=None, iterations=1, rate=48000,
        timeout_s=30, **changes):
    return editx.edit(torch.tensor(samples, dtype=torch.float32), rate, text, edit_type, edit_info, target,
                      iterations, settings(step, **changes), timeout_s)


def halved(samples):
    """The fake's edit: the samples halved, then three samples of 0.25."""
    return np.concatenate([np.asarray(samples, dtype=np.float32) * 0.5, np.full(3, 0.25, dtype=np.float32)])


def test_wav_files_hold_the_float32_samples_as_written(tmp_path):
    samples = np.array([0.0, -1.5, 0.123456789, 1.0, 3e-8], dtype="<f4")
    path = str(tmp_path / "a.wav")
    editx.write_wav(path, samples.tobytes(), 44100)
    data, rate = editx.read_wav(path)
    assert rate == 44100 and data == samples.tobytes()
    with open(path, "rb") as file:
        blob = file.read()
    # RIFF/WAVE, fmt (IEEE float, mono, 32 bits, cbSize 0), fact (the sample count), data
    assert blob[:4] == b"RIFF" and struct.unpack_from("<I", blob, 4)[0] == len(blob) - 8 and blob[8:12] == b"WAVE"
    assert blob[12:16] == b"fmt " and struct.unpack_from("<IHHIIHHH", blob, 16) == (18, 3, 1, 44100, 176400, 4, 32, 0)
    assert blob[38:42] == b"fact" and struct.unpack_from("<II", blob, 42) == (4, 5)
    assert blob[50:54] == b"data" and struct.unpack_from("<I", blob, 54)[0] == 20 and blob[58:] == samples.tobytes()


def test_ffmpeg_reads_the_wav_files_sample_for_sample(tmp_path):
    """Step-Audio-EditX reads its input with torchaudio.load, which decodes through FFmpeg
    (torchcodec); PyAV is FFmpeg too."""
    import av

    samples = np.linspace(-0.9, 0.9, 1000, dtype="<f4")
    path = str(tmp_path / "a.wav")
    editx.write_wav(path, samples.tobytes(), 24000)
    with av.open(path) as container:
        stream = container.streams.audio[0]
        ctx = stream.codec_context
        assert (ctx.name, ctx.sample_rate, ctx.channels) == ("pcm_f32le", 24000, 1)
        decoded = np.concatenate([frame.to_ndarray().reshape(-1) for frame in container.decode(stream)])
    assert np.array_equal(decoded, samples)


def test_read_wav_refuses_another_layout(tmp_path):
    import wave

    path = str(tmp_path / "pcm.wav")
    with wave.open(path, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(16000)
        f.writeframes(b"\x00\x00" * 4)
    with pytest.raises(ValueError, match="expected mono 32-bit float samples, got format 1"):
        editx.read_wav(path)


def test_the_worker_loads_the_model_in_isolation_with_the_settings(step):
    out, rate = run(step, [0.1, 0.2, 0.3])
    tokenizer, tts = fakes.calls(step.repo)[:2]
    assert tokenizer == {"name": "tokenizer", "pid": tts["pid"], "encoder_path": step.tokenizer, "model_source": "local"}
    assert {key: tts[key] for key in ("model_path", "model_source", "tts_model_id", "quantization",
                                      "gpu_memory_utilization", "max_model_len", "enforce_eager", "dtype",
                                      "kv_cache_dtype", "max_num_seqs", "cosyvoice_dtype", "cosyvoice_cuda_graph",
                                      "tokenizer")} == {
        "model_path": step.model, "model_source": "local", "tts_model_id": None, "quantization": None,
        "gpu_memory_utilization": 0.5, "max_model_len": 3072, "enforce_eager": False, "dtype": "bfloat16",
        "kv_cache_dtype": None, "max_num_seqs": 1, "cosyvoice_dtype": "bfloat16", "cosyvoice_cuda_graph": True,
        "tokenizer": "StepAudioTokenizer"}
    # the checkout first on the worker's own path, the worker's folder and ComfyUI's PYTHONPATH off it
    assert tts["path"][0] == step.repo and tts["cwd"] == step.repo and tts["pythonpath"] is None
    pack_folder = os.path.dirname(editx.worker_module.__file__)
    assert pack_folder not in tts["path"]
    assert not set(filter(None, os.environ.get("PYTHONPATH", "").split(os.pathsep))) & set(tts["path"])
    assert tts["attention_backend"] == editx.ATTENTION_BACKEND == "TRITON_ATTN"
    # ComfyUI freed gpu_memory_utilization of the GPU before the worker started
    assert step.rooms == [16 * 2**30]
    # the edit's output back at its own rate
    assert rate == 24000 and np.array_equal(out.numpy(), halved([0.1, 0.2, 0.3]))
    assert out.dtype == torch.float32 and out.dim() == 1


@pytest.mark.parametrize("comfy, worker", [
    ("backend:cudaMallocAsync", None),  # ComfyUI's cuda_malloc.py, with no setting of the user's
    ("expandable_segments:False,backend:cudaMallocAsync", "expandable_segments:False"),  # appended to the user's
    ("expandable_segments:False", "expandable_segments:False"),
])
def test_the_worker_runs_on_the_native_allocator(step, monkeypatch, comfy, worker):
    # ComfyUI runs on cudaMallocAsync, under which vLLM's CUDA graph capture fails (pod, vLLM 0.14, torch 2.9.1:
    # "uncaptured free of a captured allocation", then CUDA error: invalid argument); the user's other settings stay
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", comfy)
    run(step, [0.1])
    assert fakes.calls(step.repo)[1]["alloc_conf"] == worker


def test_the_worker_env_drops_the_async_backend_from_either_setting():
    env = editx.worker_env({"PYTORCH_ALLOC_CONF": "backend: cudaMallocAsync", "PYTHONPATH": "/x", "HOME": "/h",
                            "PYTORCH_CUDA_ALLOC_CONF": "backend:cudaMallocAsync,max_split_size_mb:512"})
    assert env == {"HOME": "/h", "PYTORCH_CUDA_ALLOC_CONF": "max_split_size_mb:512"}


def test_the_edit_is_the_official_api_call(step):
    run(step, [0.5, -0.5], text="the words", edit_type="style", edit_info="whisper", rate=16000)
    edit = fakes.calls(step.repo)[2]
    assert edit["prompt_text"] == "the words" and (edit["edit_type"], edit["edit_info"]) == ("style", "whisper")
    assert edit["target_text"] is None and edit["rate"] == 16000 and edit["samples"] == [0.5, -0.5]
    # an edit type that takes no info gets none
    run(step, [0.5], edit_type="denoise", edit_info=None)
    assert fakes.calls(step.repo)[3]["edit_info"] is None


def test_iterations_edit_the_previous_output(step):
    out, rate = run(step, [0.8, 0.4], iterations=3)
    edits = [c for c in fakes.calls(step.repo) if c["name"] == "edit"]
    first = np.array([0.8, 0.4], dtype=np.float32)
    second, third = halved(first), halved(halved(first))
    assert [e["samples"] for e in edits] == [first.tolist(), second.tolist(), third.tolist()]
    assert [e["rate"] for e in edits] == [48000, 24000, 24000]
    assert [e["prompt_text"] for e in edits] == ["hello"] * 3
    assert np.array_equal(out.numpy(), halved(third)) and rate == 24000


def test_a_paralinguistic_edit_is_told_its_new_text_from_the_second_round(step):
    run(step, [0.1], text="nice day", edit_type="paralinguistic", edit_info=None,
        target="nice[Laughter] day", iterations=2)
    edits = [c for c in fakes.calls(step.repo) if c["name"] == "edit"]
    assert [(e["prompt_text"], e["target_text"], e["edit_info"]) for e in edits] == [
        ("nice day", "nice[Laughter] day", None), ("nice[Laughter] day", "nice[Laughter] day", None)]


def test_one_worker_serves_every_edit_of_its_settings(step):
    run(step, [0.1])
    first = editx._worker["session"]
    run(step, [0.2])
    assert editx._worker["session"] is first and first.alive()
    loads = [c for c in fakes.calls(step.repo) if c["name"] == "tts"]
    assert len(loads) == 1 and len(step.rooms) == 1


def test_other_settings_start_another_worker(step):
    run(step, [0.1])
    first = editx._worker["session"]
    run(step, [0.1], enforce_eager=True)
    assert not first.alive() and editx._worker["session"].alive()
    loads = [c for c in fakes.calls(step.repo) if c["name"] == "tts"]
    assert [load["enforce_eager"] for load in loads] == [False, True] and loads[0]["pid"] != loads[1]["pid"]


def test_an_error_reply_raises_and_the_worker_keeps_serving(step):
    run(step, [0.1])
    session = editx._worker["session"]
    with pytest.raises(editx.WorkerError, match="edit failed: ValueError: fake edit failed"):
        run(step, [0.1], text="fail")
    assert session.alive()
    run(step, [0.1])
    assert editx._worker["session"] is session


def test_a_crash_raises_with_the_last_lines_and_the_next_edit_restarts(step):
    run(step, [0.1])
    session = editx._worker["session"]
    with pytest.raises(editx.WorkerError, match=r"exited with code 3 during edit\.\nIts last lines:\n(.|\n)*"
                                                 r"fake: crashing"):
        run(step, [0.1], text="crash")
    assert not session.alive()
    out, _ = run(step, [0.1])
    assert editx._worker["session"] is not session and np.array_equal(out.numpy(), halved([0.1]))
    assert len([c for c in fakes.calls(step.repo) if c["name"] == "tts"]) == 2


def test_the_processes_the_worker_started_die_with_it(step):
    """vLLM runs its engine in a child process; a worker that crashes must not leave it holding VRAM."""
    import time

    with pytest.raises(editx.WorkerError, match="exited with code 3"):
        run(step, [0.1], text="orphan")
    child = [c for c in fakes.calls(step.repo) if c["name"] == "child"][0]["child"]
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        try:
            os.kill(child, 0)
        except ProcessLookupError:
            break
        # a dead child no init has reaped yet (a container whose first process does not reap orphans, as CI's)
        # is a zombie: it holds no memory, and os.kill still finds it
        stat = f"/proc/{child}/stat"
        if os.path.exists(stat):
            with open(stat) as file:
                if file.read().rsplit(")", 1)[1].split()[0] == "Z":
                    break
        time.sleep(0.05)
    else:
        os.kill(child, 9)
        raise AssertionError(f"the worker's child {child} outlived it")


def test_a_hang_past_the_timeout_stops_the_worker(step):
    run(step, [0.1])
    session = editx._worker["session"]
    with pytest.raises(editx.WorkerError, match="no answer to edit within 1 s; the worker was stopped"):
        run(step, [0.1], text="hang", timeout_s=1)
    assert not session.alive()


def test_prints_to_stdout_never_reach_the_replies(step):
    import time

    out, _ = run(step, [0.1], text="noise")
    assert np.array_equal(out.numpy(), halved([0.1]))
    # the session's log thread reads the worker's stdout beside the replies, so the lines may come in after the
    # answer: wait for them (the state checked), up to a deadline
    printed = {"a print to stdout", "a raw write to stdout"}
    session, deadline = editx._worker["session"], time.monotonic() + 10
    while not printed <= set(session.tail) and time.monotonic() < deadline:
        time.sleep(0.01)
    assert printed <= set(session.tail)


def test_a_cut_generation_raises(step):
    with pytest.raises(editx.WorkerError, match="reached max_model_len .3072 tokens"):
        run(step, [0.1], text="cut")


def test_a_missing_venv_raises_before_anything_starts(step):
    with pytest.raises(ValueError, match=r"python: .*\.venv.* does not exist; it must hold the Python of the venv"):
        settings(step, python="")
    with pytest.raises(ValueError, match="repo_dir is empty"):
        settings(step, repo_dir="")
    with pytest.raises(ValueError, match=r"model_dir: .*config.json does not exist"):
        settings(step, model_dir=step.tokenizer)


def test_an_empty_python_is_the_checkouts_uv_venv(step, tmp_path):
    expected = os.path.join(step.repo, ".venv", "Scripts", "python.exe") if os.name == "nt" else \
        os.path.join(step.repo, ".venv", "bin", "python")
    assert editx.venv_python(step.repo) == expected
    os.makedirs(os.path.dirname(expected))
    open(expected, "w").close()
    assert settings(step, python="").python == expected


def test_empty_weight_folders_are_comfyuis_tts_folder_downloaded_from_the_mirror(step, monkeypatch, tmp_path):
    import folder_paths

    monkeypatch.setattr(folder_paths, "models_dir", str(tmp_path / "models"))
    monkeypatch.setattr(folder_paths, "folder_names_and_paths", {})
    fetched = []

    def download(url, path):
        fetched.append((url, path))
        open(path, "w").close()

    monkeypatch.setattr(editx, "download", download)
    base = tmp_path / "models" / "tts" / "step_audio_editx"
    model, tokenizer = base / "stepfun-ai--Step-Audio-EditX", base / "stepfun-ai--Step-Audio-Tokenizer"
    fakes.write_files(str(model), {"config.json": 1})  # a file already there is not fetched again
    chosen = settings(step, model_dir="", tokenizer_dir="")
    assert (chosen.model_dir, chosen.tokenizer_dir) == (str(model), str(tokenizer))
    # beycanai/tts-models' copies, in the tts folder's layout
    url = "https://huggingface.co/beycanai/tts-models/resolve/main/tts/step_audio_editx/"
    assert fetched == ([(f"{url}stepfun-ai--Step-Audio-EditX/{name}", str(model / name))
                        for name in editx.MODEL_FILES if name != "config.json"]
                       + [(f"{url}stepfun-ai--Step-Audio-Tokenizer/{name}", str(tokenizer / name))
                          for name in editx.TOKENIZER_FILES])
    assert settings(step, model_dir="", tokenizer_dir="") == chosen and len(fetched) == len(editx.MODEL_FILES) - 1 + \
        len(editx.TOKENIZER_FILES)  # complete now: nothing fetched again


def test_nothing_is_downloaded_before_the_checkout_and_the_venv_are_found(step, monkeypatch):
    monkeypatch.setattr(editx, "download", lambda url, path: pytest.fail(f"downloaded {url}"))
    with pytest.raises(ValueError, match="repo_dir: .*tts.py does not exist"):
        settings(step, repo_dir=step.model, model_dir="", tokenizer_dir="")


def test_a_python_that_cannot_run_raises(step, tmp_path):
    session = editx.Session("Step-Audio-EditX", str(tmp_path / "no-python"), step.repo)
    with pytest.raises(editx.WorkerError, match="cannot start"):
        session.start(5)


def test_a_line_that_is_not_a_reply_stops_the_worker(step, tmp_path):
    ready = '{"event": "ready", "protocol": %d}' % editx.PROTOCOL
    session = editx.Session("fake", sys.executable, step.repo, worker=fakes.fake_worker(tmp_path, [ready, "garbage"]))
    session.start(10)
    with pytest.raises(editx.WorkerError, match="answered edit with 'garbage', which is not its reply"):
        session.request("edit", 10)
    assert not session.alive()
    session = editx.Session("fake", sys.executable, step.repo,
                            worker=fakes.fake_worker(tmp_path, [ready, '{"id": 7, "ok": true}']))
    session.start(10)
    with pytest.raises(editx.WorkerError, match="which is not its reply"):
        session.request("edit", 10)


def test_another_protocol_is_refused(step, tmp_path):
    session = editx.Session("fake", sys.executable, step.repo,
                            worker=fakes.fake_worker(tmp_path, ['{"event": "ready", "protocol": 99}']))
    with pytest.raises(editx.WorkerError, match="expected protocol 1"):
        session.start(10)
    assert not session.alive()


def test_a_checkout_without_step_code_fails_the_load(step, tmp_path):
    os.remove(os.path.join(step.repo, "tts.py"))
    with open(os.path.join(step.repo, "tts.py"), "w") as file:
        file.write("raise ImportError('No module named vllm')\n")
    with pytest.raises(editx.WorkerError, match="load failed: ImportError: No module named vllm"):
        run(step, [0.1])
    assert "session" not in editx._worker


def test_a_worker_that_will_not_quit_is_killed(step, tmp_path, monkeypatch):
    ready = '{"event": "ready", "protocol": %d}' % editx.PROTOCOL
    session = editx.Session("fake", sys.executable, step.repo, worker=fakes.fake_worker(tmp_path, [ready]))
    session.start(10)
    monkeypatch.setattr(editx, "QUIT_TIMEOUT_S", 0.5)
    session.stop()
    assert not session.alive()


def test_unload_stops_the_worker_and_reports_its_weight_files(step):
    run(step, [0.1])
    session = editx._worker["session"]
    assert editx.unload() == {"Step-Audio-EditX (model)": 1000 + 300 + 50}
    assert not session.alive() and session.process.returncode == 0  # it quit
    assert editx.unload() == {}


def test_the_full_clear_stops_the_worker(step):
    run(step, [0.1])
    session = editx._worker["session"]
    dropped = editx.drop_cached_models()
    assert dropped["Step-Audio-EditX (model)"] == 1350 and not session.alive()
    assert "Step-Audio-EditX (model)" not in editx.drop_cached_models()


def test_the_clips_go_to_comfyuis_temp_folder_and_are_removed(step):
    run(step, [0.1], iterations=2)
    assert os.listdir(step.temp) == []


def test_an_edit_entry_is_its_type_and_info():
    assert editx.split_edit("emotion: happy") == ("emotion", "happy")
    assert editx.split_edit("style: act_coy") == ("style", "act_coy")
    assert editx.split_edit("speed: more slower") == ("speed", "more slower")
    assert [editx.split_edit(e) for e in ("paralinguistic", "denoise", "vad")] == [
        ("paralinguistic", None), ("denoise", None), ("vad", None)]
    for wrong in ("style: happy", "denoise: happy", "clone", "emotion:happy", "emotion"):
        with pytest.raises(ValueError, match=f"unknown edit {wrong!r}; expected an entry of the edit list"):
            editx.split_edit(wrong)


def test_the_tables_are_the_official_choices():
    """config/edit_config.py of stepfun-ai/Step-Audio-EditX a652e87, written out."""
    assert editx.INFOS["emotion"] == (
        'happy', 'angry', 'sad', 'humour', 'confusion', 'disgusted', 'empathy', 'embarrass', 'fear', 'surprised',
        'excited', 'depressed', 'coldness', 'admiration', 'remove')
    assert editx.INFOS["style"] == (
        'serious', 'arrogant', 'child', 'older', 'girl', 'pure', 'sister', 'sweet', 'ethereal', 'whisper', 'gentle',
        'recite', 'generous', 'act_coy', 'warm', 'shy', 'comfort', 'authority', 'chat', 'radio', 'soulful', 'story',
        'vivid', 'program', 'news', 'advertising', 'roar', 'murmur', 'shout', 'deeply', 'loudly', 'remove',
        'exaggerated')
    assert editx.INFOS["speed"] == ("faster", "slower", "more faster", "more slower")
    # the combo: every info of emotion, style and speed under its type, then the three types without one
    assert editx.EDITS[:2] == ("emotion: happy", "emotion: angry") and editx.EDITS[-3:] == ("paralinguistic", "denoise",
                                                                                          "vad")
    assert len(editx.EDITS) == len(set(editx.EDITS)) == 15 + 33 + 4 + 3
    assert [editx.split_edit(e) for e in editx.EDITS] == [
        *((t, i) for t in ("emotion", "style", "speed") for i in editx.INFOS[t]),
        ("paralinguistic", None), ("denoise", None), ("vad", None)]
