# BOLIFIX evaluation and delivery checklist

The central experiment asks whether the app can miss fewer consequential ASR errors without needlessly interrupting speakers. It does not measure whether a correction changes a vendor's speech model.

## Capability map

| Original goal | What runs in this repository | Evidence still needed |
|---|---|---|
| Recognize short speech and compare providers | Existing Prisma REST, Timbre and optional Faster-Whisper. Studio adds streaming SDK integration, pre-transcribed PCM input and an offline English rehearsal | Real Gnani credentials, approved audio, provider streaming and credit checks, local Whisper weights |
| Connect to a call | WebSocket PCM transport, bounded turns, partial event handling, a client example and a separate Twilio inbound webhook with simulated signed callback tests | Authorized carrier or call gateway, actual calls, resampling and disconnect tests on that provider |
| Detect, clarify and confirm | Conditional rules and trainable policy. Typed or spoken replies. Confirmation must exactly match the candidate. Two unresolved replies stop the flow | Production application validators, measured error costs, real speaker confirmation and task completion |
| Indian languages and code mixing | Hindi/Hinglish samples, Unicode tokenization, cross-script number rules and tests for selected examples in Hindi, Bengali, Marathi, Tamil, Telugu, Kannada, Gujarati, Malayalam, Punjabi and English | Larger vocabularies, dialects, uncommon names, compounds, evaluation by native speakers. Questions use Hindi or English. No broad language accuracy claim |
| Protect evidence | Separate opt-in, app-scoped access, encrypted payloads, expiry, revocation, two independent blind transcripts and operator approval | Human identity assurance, formal consent records, operational security review, managed key storage and legal assessment |
| Build a dataset | Exact PCM deduplication, pseudonymous speaker separation, error categories, language/variety, versioned membership digest and per-record dependencies | Authorized real errors and representative clean controls, robust near-duplicate and speaker checks |
| Train an independent detector | Binary logistic regression on text, confidence and audio features, validation-selected threshold and test report | Well-powered data, calibrated risk and prospective evaluation under changing noise and accent distributions |
| Learn across applications | Named participation, opt-in on both sides, local per-app gradient aggregation, per-app activation and deletion cascade | Separate organizations' agreements, independent privacy analysis, secure aggregation and an untouched external application cohort |
| Improve independent ASR | Local PyTorch/Hugging Face Whisper training, before/after WER and CER, synthetic checkpoint round-trip test | Licensed pretrained model, sufficiently diverse separately consented audio, held-out gains and downstream field accuracy |
| Explore Prisma customization | Count approved partner-research candidates without exposing recordings | Written provider collaboration, transfer-specific authorization, licensing and evaluation protocol. No public retraining endpoint is assumed |
| Version, monitor, roll back | Explicit promotion, per-app versions, decision p95 and intervention-rate shift, rollback to rules or an older eligible model | Durable production telemetry, delayed ground truth, model drift investigation, incident response and measured canary rollout |
| Explain how the technology works | Local vector retrieval, MCP tools and optional citation selection, draft and critique passes | Live local LLM quality, factuality, latency, evaluation of fallback rates and hallucination tests |

## How the detector works

1. Collect clean controls with the same consent process as suspected errors. Sampling only cases that triggered clarification biases the model and makes false alarm rates hard to estimate.
2. Independent reviewers label each original recording using a locked reference and agreed category. The target is whether the ASR made a consequential error. A speaker-confirmed field may mean something different from the verbatim reference. It never appears in the training features.
3. Produce 30 inference-time features. Text contributes number, negation, intent and disagreement cues. PCM contributes duration, energy and clipping indicators, zero-crossing rate, and the mean and dispersion of six mel-frequency cepstral coefficients. Confidence and its availability are separate. Language variety and speaker pseudonym are for evaluation and splitting. They are excluded from the model input.
4. Stable SHA-256 buckets assign each pseudonym to approximately 60% training, 20% validation and 20% testing. The fractions are approximate. This assumes sites coordinate pseudonyms. Distinct IDs for the same person can leak speakers across groups. Identical PCM is rejected. Re-encoding, overlapping audio and repeated scripts can still cause leakage.
5. Compute the sigmoid of a weighted sum. Each of 300 updates combines local gradient sums divided by the total row count, with L2 regularization on weights. The single-process simulation has access to all authorized examples. It provides no differential privacy or cryptographic secure aggregation.
6. Select the threshold on validation data by minimizing `5 × missed errors + unnecessary interventions`. The cost ratio is an illustrative assumption. A banking product and a grocery product may reasonably choose different values. The hard safety rules still apply.
7. Report test precision, recall, accuracy, miss count, unnecessary intervention rate, and scorer latency. Here an intervention includes a hold or clarification. The false positive rate is a proxy for unnecessary questions. A safe hold can still be justified for a correctly recognized sensitive instruction.

## Local promotion policy

Both labels must exist in every partition. A local candidate is blocked for synthetic origin, fewer than ten test speakers, fewer than twenty held-out errors or twenty controls, or insufficient support in a represented slice. Each represented language, category, variety and app needs at least three test examples. Neither misses nor false alarms may increase overall or per slice. Total weighted cost must improve strictly against Studio rules. Scorer p95 must stay at or below 10 ms. These are pilot guardrails chosen for this project. They are not statistically sufficient acceptance criteria for customer traffic. There is no guarantee that all intended languages or categories are represented.

A successful report never activates itself. A human operator must choose a version. The release gate compares against rules, so review the previous active version separately before replacing it. Version metadata contains an ID, feature ordering, model, counts, test slices and membership digest. Approval changes require deletion and a new record. Repeated tuning against the same test set will bias results. Use fresh sealed speaker cohorts for actual releases.

The in-memory monitor compares two consecutive 100-decision windows for the same version and warns on an absolute intervention-rate shift of at least 15 percentage points. An alert suggests investigation. It cannot establish accuracy drift. Timing excludes ASR, synthesis, transport and user response. Counts reset on restart. Use a single worker for the demo.

## Reproducible local results

Run the commands from an activated Python 3.12 environment. Results are local, with no paid requests.

| Check | Observed result | Interpretation |
|---|---|---|
| `python -m pytest -q` with ML and phone extras | 305 tests passed | Includes original tests, consent, cross-app isolation, audio rehearsal and tiny random Whisper training. Core-only installs skip the optional transformer checks and phone test module |
| `python -m scripts.studio_smoke` | Spoken order, question, spoken reply, confirmed 15 | Two eSpeak NG synthetic English WAVs decoded with a constrained grammar. No open-vocabulary ASR claim |
| `python -m scripts.benchmark_studio` | 1,000 of 1,000 changed pairs flagged and 0 flags on 1,000 identical controls | Four fixed templates with varying digits. Measures explicit number/polarity mismatch flags only. Identical high-impact commands may still need confirmation |
| Same benchmark, CPython 3.12 | 8,446,840 vs 41,812 peak Python bytes, 99.5% lower | `tracemalloc` on two entirely different repeated-character strings of length 512. This is neither total process memory nor an average over realistic text |
| Studio synthetic lab | 184 test rows, 4 missed errors for both policies, false alarms 54 for rules and 8 for the candidate | Repeated templates, deliberately correlated confidence and simulated speaker IDs. These data illustrate calibration trade-offs and cannot support a claim about real callers |
| Local model integration | A tiny randomly initialized Whisper model completed one decoder update and saved weights and evaluation files | Checks mechanics only. No pretrained weights, real speaker data or proof of better ASR |

## First real experiment

Before capture, pin the ASR version and define a sampling plan by speaker, app, language variety, background noise and device. Specify whether a spelling variant counts as a material mistake. Define the error-cost ratio and maximum end-to-end latency before looking at test results. Hold out entire speakers and a separate app. Include no-error examples and cases each rule misses. Measure number, name, negation and instruction correctness individually. Collect a separate assessment of whether an interruption was useful. Compute uncertainty intervals by resampling speakers, inspect worst-case cohorts and compare task success, p50/p95 latency, abandonment and manual escalation against the existing app. Start with shadow decisions only. Roll back if any critical safety metric regresses.
