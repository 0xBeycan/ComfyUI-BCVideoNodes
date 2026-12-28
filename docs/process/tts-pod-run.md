# The TTS pod run

The one GPU session that measures the TTS core (docs/features/tts-core.md, acceptance criteria) and makes and uploads
beycanai/tts-models' new files: every engine end to end in BF16 and INT8 ConvRot, compared through ai-gauge with
alpha's upstream runtimes and with ZONOS3-Mini's and IndexTTS-2.5's own, the speed of each, and the models job. Two
commands run it once the pod exists; nothing is patched by hand on the pod. Step-Audio-EditX is not part of it (a big
card, its code unchanged).

## The scripts

| Script | Where it runs | What it does |
|---|---|---|
| `scripts/tts_pod_plan.py` | the dev image | writes the ai-gauge runs: recipes (one per arm, on each pack's own node surface), job.yaml, setup hooks, targets, inputs |
| `scripts/tts_pod_prepare.sh` | the dev image, the ai-gauge skill at `/ai-gauge` | the plan, each run's queue (ai-gauge `api_graph jobs` against the /object_info of the pack it runs), ComfyUI's own validation of every job (ai-gauge `validate_prompt`), the prefetch manifest |
| `scripts/tts_pod_session.sh run` | this machine | ai-gauge's `push.sh` of every run, `tts_pod_run.sh` started detached on the pod, ai-gauge's `pull.sh --watch`, a progress line a minute, the last pull, the pod's logs, ai-gauge's `run_gate` of each pair, the summary |
| `scripts/tts_pod_session.sh upload` | this machine | waits for the models job, then starts its upload (an adding commit) on the pod, the token read there from the variable `--token-var` names and handed to that command alone |
| `scripts/tts_pod_run.sh` | the pod | the stages below, resumable (a stage that passed is kept), one stage's failure stopping none of the others |
| `scripts/tts_pod_checks.py` | the pod | the preflight; the CUDA-graph capture under ComfyUI's cudaMallocAsync |
| `scripts/tts_pod_switch.py` | the pod's ComfyUI | applies the graphs verdict to `decode.ASYNC_ALLOCATOR_GRAPHS` without a change to the pack |
| `scripts/tts_models_job.sh` | the pod | the models job (`convert_tts_models.py`, `upload_tts_models.py`) in its own CPU venv |
| `scripts/tts_pod_inputs.py` | the pod | the RVC Convert arms' voice, from RVC's pretrained_v2 f0G40k (`.pth` for alpha, `.safetensors` for this pack) |
| `scripts/tts_upstream.py` | the pod, the upstream venvs | ZONOS3-Mini (Zyphra/ZONOS3-Mini@9d9dfaa, its plain-PyTorch reference) and IndexTTS-2.5 (index-tts@d9e41aa) speaking the upstream run's lines |
| `scripts/tts_pod_summary.py` | the pod; ai-gauge's image | the stages' outcome; every arm's figures and the pairs, in one table |
| `scripts/tts_pod_tiny.py` | the dev image | the local trial's tiny files |

## The pod

- Image: `beycanai/comfyui:api-1.5.7-comfyui0.48.2-py3.14-torch2.15.0-cu134` (the CUDA twin of the dev image
  `mac-1.5.7-comfyui0.48.2-py3.14-torch2.15.0-cpu`), driver CUDA 13.x.
- Card: 24 GB (RTX 3090, RTX 4090, A5000, L4). Peak VRAM per stage, estimated from the files' sizes and what the code
  keeps resident (ESTIMATE, the run measures them): Qwen3-TTS 1.7B BF16 about 5.5 GB (3.86 GB of weights, the speech
  tokenizer in bf16, the caches), INT8 about 4 GB; VoxCPM2 about 6 GB (4.58 GB, its AudioVAE in fp32); ZONOS3-Mini about
  9 GB in speaker_mode reference (2.39 GB and the 4.8 GB ZAC-1 encoder), 4 GB in embedding; IndexTTS-2.5 about 6-7 GB
  (the GPT, 17 w2v-BERT layers, S2M, BigVGAN, QwenEmotion in fp16, three beams); Speech QA's Qwen3-ASR-1.7B about 4.7 GB
  (Whisper large-v3 3.1 GB) beside the engine of the same job; ZONOS3-Mini Speech Edit's word timer, FuseAlign v2, about
  2 GB (1.34 GB of weights) before the edit runs; alpha's runtimes as large as the core's; ZONOS3-Mini's
  reference runtime about 9 GB. The largest stage, a ZONOS3-Mini reference clone with the ASR beside it, is about 14 GB:
  a 16 GB card leaves no margin, 24 GB does.
- CPU and RAM: 16 or more cores (the int8 ConvRot files are made on the CPU), 64 GB (the models job peaks near 15 GB on
  the GPT and the 1.7B int8 files, beside two ComfyUI processes); the preflight refuses less than 48 GB.
- Disk: 220 GB (the preflight wants 180 GB free under `/workspace`): the models job's downloads 47 GB and its files 38
  GB, the store's other files (Qwen3-TTS's speech tokenizers, alpha's htdemucs files, the ASR models) about 12 GB,
  three venvs about 19 GB, the upstream runtimes' own downloads about 12 GB.
- Bandwidth: about 91 GB down (the models job 47, the ASR and alpha's own files 12, the venvs' wheels 13, the upstream
  downloads 12, the run's code and inputs), 38 GB up (the upload); at $3/TB, under $0.40.
- Cost: pick by price per result, not per hour: the run is bound by the CPU (int8 files), the network and model loads
  more than by the card, so a 3090 with 16+ cores and a fast link costs least.

## The two commands

Before the pod: commit, then prepare the runs (references: one clip per language of a voice you may use,
`ref_<lang>.wav` and its words in `ref_<lang>.txt`, for en, zh and tr):

```
docker compose -f <ComfyUI-Docker>/dev/compose.yaml run --rm --no-deps -T -v <ai-gauge skill>:/ai-gauge:ro comfyui \
    bash <this checkout>/scripts/tts_pod_prepare.sh --results <this checkout>/ai-gauge-results \
    --tts-commit <sha> --alpha-commit <sha> --references <clips folder>
```

With the pod rented and its SSH answering (its lifecycle and the idle teardown are the renter's):

```
bash scripts/tts_pod_session.sh run --host root@<host> --port <port> --key <ssh key> --ai-gauge <ai-gauge skill> \
    --results <this checkout>/ai-gauge-results --repo <this checkout> --tts-commit <sha> --alpha-commit <sha>
bash scripts/tts_pod_session.sh upload --host root@<host> --port <port> --key <ssh key> --token-var <NAME>
```

`--token-var` names the pod's environment variable that holds the Hugging Face write token (a provider's account
variable lands in the pod's first process, where the command reads it); the token never crosses SSH and reaches the
upload command alone.

The upload commits the new files and their README rows to beycanai/tts-models and deletes nothing; the old pickles,
the old htdemucs_ft files and BreezyVoice go in a later commit (`scripts/upload_tts_models.py --delete-old`) the day no
release downloads them.

## The stages

| Stage | Runs beside | Estimate | What |
|---|---|---|---|
| push (this machine) | - | 3 min | kit, two code archives, five runs, clips, queues |
| preflight | - | 1 min | refuses a wrong pod (GPU, VRAM, driver, torch, disk, RAM, CPUs); nothing else runs then |
| graphs | - | 1 min | a tiny GraphedStep captured under cudaMallocAsync in a child process; a failure turns the graphs off for every ComfyUI of the run |
| models | every stage below | 45-60 min | the models job: 46 GB down, the conversions and copies checked, eight int8 ConvRot files on the CPU; its files linked into the store |
| packages, setup-core, alpha-venv, setup-alpha, prefetch, upstream setups | models | 10-15 min | ai-gauge's comfy_setup for both ComfyUIs (core in the image's venv, alpha in its own), the ECAPA files, the upstream venvs |
| run-alpha | models | 20 min | 18 jobs on alpha's surface (the first downloads the ASR models) |
| upstream-zonos3, upstream-indextts2 | models | 15 min | the upstream runtimes speak their arms' lines |
| rvc-voice, run-core-bf16, run-core-int8 | - | 50 min | 47 and 14 jobs once the models job's files are there |
| run-upstream | - | 5 min | the upstream speech heard back and measured |
| run-core-eager | - | 5 min | four arms with the graphs off (the core ComfyUI set up again with its eager hook) |
| summary, pull | - | 3 min | |

About 2 h 05 min of pod time with the overlaps (the Turkish arms add about 10 min); the models job is the long pole,
and a slower link or fewer cores lengthens it first.

## The runs and what they measure

| Run | Pack | Arms |
|---|---|---|
| tts-alpha | alpha | Qwen3-TTS Clone 1.7B / 0.6B, Custom Voice 1.7B / 0.6B, Voice Design; VoxCPM2 Clone, Voice Design (also in Turkish); RVC Convert; Separate Audio (htdemucs_ft) |
| tts-core-bf16 | this pack | the same arms, ZONOS3-Mini (Voice and Clone in both speaker modes, Voice Design, LACI, short texts, Speech Edit with its words timed by FuseAlign v2 from the models job's file; all in Turkish too, short texts aside), IndexTTS-2.5 (audio, vector, text emotions), Qwen3-TTS 0.6B-Turkish and hcfk/qwen3-tts-turkish's LoRA |
| tts-core-int8 | this pack | the INT8 ConvRot arms, English and Turkish |
| tts-core-eager | this pack | one arm of each engine with the graphs off |
| tts-upstream | this pack (measuring) | ZONOS3-Mini's clones and IndexTTS-2.5's emotion modes, spoken by their upstream runtimes |

Every speech arm saves its speech, the pack's Speech QA (CER and WER per line, ai-gauge's per-line JSON) and
AIGaugeSpeakerSim against the clip's reference. The pairs: alpha against core BF16 (no measurable loss in CER, WER and
speaker similarity; Separate Audio's vocals bit-identical; RVC moved only by the mel filters' ulp), BF16 against INT8,
the graphed step against the eager one (the same speech, sample for sample), the upstream runtimes against the core.
Speed per arm from the runner's files: the Speech Router's generation seconds, each line's seconds and audio seconds
(the pack's step log), the real-time factor, model frames per second, the first line's seconds (the first audio: every
engine here decodes a line whole) and the peak VRAM ai-gauge sampled; the upstream runtimes' per-line timings in their
own process. Each figure holds for that arm, clip, card and image only.

## The local trial

The whole automation on the CPU with tiny files, in throwaway containers of the dev image: `tts_pod_prepare.sh --tiny`,
then `tts_pod_run.sh --tiny` on a root inside the container (the push and the pull are copies), then
`tts_pod_summary.py results`. Every queue is built and validated by ComfyUI; the models job makes and checks every file
from tiny sources (`--offline`) and prints the upload's plan; the tiny Qwen3-TTS and VoxCPM2 run through ai-gauge's
runner on the pack's ComfyUI. What needs CUDA, real weights, the ASR models or the upstream runtimes says so as a skipped
stage.
