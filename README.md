# Speaker diarization with role mapping, and a speaker-rename API

Offline speaker diarization over two **fictional, procedurally generated** recordings,
a pure role-mapping function (host / guest / audience / unknown), and a
`PATCH /api/ip/transcripts/{id}/speakers/{speaker_id}` endpoint whose rename is
visible in every linked segment immediately.

The two evaluation samples are synthesised by `src/ipsr/synth.py`: pitch registers at
110 Hz, 165 Hz and 210 Hz, each with its own three-formant envelope, separated by
0.3-1.2 s of low-level noise. No recorded speech, no real person and no personal data is
involved. The generator is deterministic, so `scripts/make_samples.py` reproduces the same
wavs and the matching reference RTTMs.

## Results at a glance

| Sample | Speakers found | DER at collar 0.25 s | DER at collar 0 | Evidence |
| --- | --- | --- | --- | --- |
| `two_speaker` (37.85 s, 12 turns) | 2 | **0.000** (miss 0.000 / false alarm 0.000 / confusion 0.000) | 0.084 | `docs/checks/ac1-der.log`, `docs/checks/ac1-der-cli.log` |
| `three_speaker` (43.50 s, 15 turns) | 3 | 0.000 | 0.080 | `docs/checks/ac1-der.log` |

Dropping one speaker from the hypothesis raises the two-speaker DER to 0.499, so the number
above is not an artefact of a metric that cannot move
(`tests/test_samples.py::test_der_rises_when_one_speaker_is_dropped`).

## Requirements

Python 3.11+ and the packages in `requirements.txt`. Everything runs locally: no model
download, no network call, no credentials, no database server (SQLite in memory is the
default; PostgreSQL 16 is the deployment target and the models are written for it).

```bash
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt      # Windows; .venv/bin/pip elsewhere
```

Measured versions (`docs/checks/env.log`, printed by `python scripts/env_check.py`):
Python 3.11.9, numpy 2.4.6, scipy 1.15.1,
scikit-learn 1.6.1, soundfile 0.13.1, librosa 0.11.0, FastAPI 0.136.1, SQLAlchemy 2.0.49,
pytest 9.2.0.

## Reproduce everything

```bash
# 1) regenerate the two fictional samples and their reference RTTMs
python scripts/make_samples.py
# two_speaker  turns=12 duration=37.85s ref=two_speaker.ref.rttm
# three_speaker turns=15 duration=43.50s ref=three_speaker.ref.rttm

# 2) diarize both samples, write out/*.hyp.rttm, score them and assert the ACs
python eval/run_eval.py
# two_speaker    DER=0.000 miss=0.000 false_alarm=0.000 confusion=0.000 total_speech=22.21s
#                no-collar DER=0.084 (boundary jitter only)
#                speakers=2 share=spk1=0.500 spk2=0.500
# three_speaker  DER=0.000 miss=0.000 false_alarm=0.000 confusion=0.000 total_speech=27.70s
#                speakers=3 share=spk1=0.343 spk2=0.320 spk3=0.337
# broken_hyp     DER=0.499 miss=0.499 false_alarm=0.000 confusion=0.000 total_speech=22.21s
# verdict        PASS

# 3) score one pair directly (the command quoted in the delivery note)
python eval/der.py --hyp out/two_speaker.hyp.rttm \
    --ref eval/audio/two_speaker.ref.rttm --collar 0.25 --max-der 0.15
# DER=0.000 miss=0.000 false_alarm=0.000 confusion=0.000 total_speech=22.21s

# 4) the merge boundary, the cap and the three-speaker shares as printed numbers
python scripts/rules_demo.py
# 5) the draft + rename flow end to end, writing its own transcript
python scripts/demo_api.py --log docs/checks/ac3-api.log

# 6) the whole test suite
python -m pytest -q
# 95 passed, 1 warning

# 7) rebuild every log under docs/checks in one go (optional)
python scripts/make_check_logs.py
python scripts/env_check.py   # versions behind all of the above
```

Each command above has its verbatim output stored under `docs/checks/`, and
`docs/checks/clean-clone.log` records the same commands run inside a copy of the
repository rebuilt from its GitHub tarball (no `.git`, no local state), so the
numbers do not depend on anything left over in the development directory.
Running `python scripts/make_samples.py` regenerates both wav files and both
reference RTTMs byte for byte, which is why the DER values reproduce from the
synthesiser alone.

## How the pipeline works

`src/ipsr/audio.py` - 25 ms frames with a 10 ms hop and an adaptive energy VAD: the noise
floor is the 10th percentile of frame energy, speech is anything above 8x that floor, gaps
under 0.2 s are bridged, runs under 0.4 s are dropped and 0.08 s of padding is added.

`src/ipsr/features.py` - 20 MFCC coefficients (mel filterbank and DCT-II computed here, not
imported), 20 regression deltas, log pitch from an autocorrelation peak refined by a
parabolic fit, a voicing flag and a harmonic cue.

`src/ipsr/diarize.py` - every VAD-bounded speech region becomes one embedding (MFCC mean and
std, pitch mean and std, voicing rate) and the embeddings are clustered with k-means.
Working per region rather than per frame keeps syllable pauses from being mistaken for
speaker changes, and every region ends up homogeneous by construction.

`src/ipsr/cluster.py` - k is chosen by silhouette score over 2..8 with at least two regions
per cluster; same-speaker runs separated by **less than 1.5 s** are merged (a gap of exactly
1.5 s is not merged); beyond 8 identified speakers the least speaking ones are folded into
`unknown`.

`src/ipsr/roles.py` - `map_roles(speakers, guest_names, source, limit)`: the highest question
ratio is the host (ties to the earlier appearance), the rest are guests in appearance order
matched positionally to `guest_names`, an on-site source maps anybody past the named panel to
`audience`, and when every ratio is under 0.05 every role stays `unknown` for an employee to
resolve. Question detection lives in `src/ipsr/question.py` (terminal `?` or `？` plus an
explicit interrogative list), so it is unit-testable apart from the mapper.

`src/ipsr/metrics.py` - DER = (miss + false_alarm + confusion) / reference speech, with a
collar removing every interval within 0.25 s of a reference speaker boundary, and an optimal
speaker mapping enumerated over all injective assignments (confusion only; miss and false
alarm come from the union of speech).

## The API

```bash
uvicorn --app-dir src ipsr.api:app --port 8000   # optional; the tests use TestClient
```

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/api/ip/transcripts/{id}` | draft, speakers, segments; each segment carries `speaker.display_name` and `speaker.role` |
| `PATCH` | `/api/ip/transcripts/{id}/speakers/{speaker_id}` | `{"role": ..., "display_name": ...}`, returns `segments_affected` |
| `GET` | `/api/ip/review-queue` | the drafts waiting for human proofreading |
| `GET` | `/healthz` | liveness |

Rename semantics: `ip_segments` stores only `speaker_id`. The read path joins `ip_speakers`,
so a rename is visible everywhere at once and a direct database edit shows up in the API
without a cache flush
(`tests/test_api.py::test_read_path_joins_instead_of_storing_a_snapshot`).

Role rules: `role` must be one of `host` / `guest` / `audience` / `unknown` (otherwise 422);
`audience` is rejected with 422 `ROLE_NOT_ALLOWED_FOR_SOURCE` on a two-person dialogue and
accepted on an on-site transcript; a `speaker_id` belonging to another transcript is 404; an
empty body is 422. A diarized transcript lands as `status=draft` and creates exactly one
`ip_review_queue` row. There is no endpoint that sends a draft anywhere - the draft stops at
the review queue, as the requirement demands, and no module in `src/ipsr` imports an outbound
client (`tests/test_service.py::test_no_module_exposes_an_outbound_client`).

## Schema

`ip_transcripts`, `ip_speakers`, `ip_segments`, `ip_review_queue`. Business columns `id`
(UUID), `org_id`, `site_id` where relevant, `created_at`, `created_by`, `updated_at`,
`deleted_at` (soft delete). No monetary column exists anywhere. `alembic upgrade head`
applies the initial migration on SQLite and compiles unchanged for PostgreSQL 16 (`sa.Uuid`,
`sa.JSON`, timezone-aware timestamps).

## Layout

```
src/ipsr/      audio, features, diarize, cluster, roles, question, metrics, rttm, db, service, api, synth
eval/          der.py (the metric CLI), run_eval.py (both samples), audio/ (wav + reference RTTM)
scripts/       make_samples.py, demo_api.py, rules_demo.py, env_check.py, make_check_logs.py
tests/         95 cases across the metric, VAD, features, merging, roles, API and both samples
docs/checks/   verbatim command output quoted in this README
migrations/    alembic environment and the initial revision
```

## Not covered

Transcription itself (`ip_segments.text` is filled by the caller or an interface stub), the
proofreading UI, the review-queue worker, and speaker re-identification across recordings.
The pipeline is a classical signal-processing baseline, not a pretrained diarization model:
needing no weights is what makes `python eval/run_eval.py` reproducible on any machine, and it
is deliberately evaluated on the synthetic samples only.