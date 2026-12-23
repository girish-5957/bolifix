# BOLIFIX Studio operator guide

## A three-minute hackathon demo

1. Start the service using the [README](../README.md) and open Recovery. Analyze the default Hinglish correction. Explain why two plausible quantities are dangerous. Type `pandrah`, verify the proposed 15 and download a session receipt. The app never places an order.
2. Try **Routine**. The app skips the question. Reset to **Quantity**, then answer “five or fifteen” twice. Show the hold state. This is the safety case.
3. Choose **Offline audio** and the synthetic sample option. Play the two example clips, grant processing permission and run both turns. The app really decodes the WAV samples with PocketSphinx and a limited English grammar. Its displayed waveform is decorative. For your own microphone, use a secure browser context, turn off synthetic samples and speak one of the supported phrases. Use **End recording**. Input is capped at 30 seconds. The browser uses the first channel of uploaded files and resamples to 16 kHz.
4. Open **Model lab**, run the synthetic experiment and compare missed errors and interruptions. Explain why a synthetic result cannot pass the release gate. Open **Learn** and select `training` to find the implementation.
5. If demonstrating review, prepare a separate, consented testing workspace. Never show credentials, real private examples or secrets on screen. The rehearsal endpoint cannot retain audio.

## Private workspace

Run once in the activated environment. Choose an empty path outside the checkout and outside shared or published snapshots. This example uses a private home directory on a Linux development machine. For a throwaway demo use artificial inputs only.

```bash
umask 077
export BOLIFIX_PRIVATE_DIR="$HOME/.bolifix-private"
python -m studio.config "$BOLIFIX_PRIVATE_DIR" delivery support
python -m uvicorn studio.api:app --host 127.0.0.1 --port 8101
```

The initializer refuses existing paths. On subsequent runs export the same variable and start the server. Stop any previous Studio process first. The protected directory contains local credentials, configuration, the encryption key and SQLite database. The bootstrap operator has access to all identities. Deliver individual role tokens through a trusted secret channel. Never paste them into chat or Git. Enter only your assigned token under **Demo mode**. Browser tokens remain in the tab's memory. Use separate browser profiles for separate people. Switching tokens clears the current review and conversation. Refreshing loses unsaved session data.

| Token file for delivery | Scope |
|---|---|
| `delivery-integration.token` | Process authorized audio, retain separately approved evidence, erase by ID, inspect app counters |
| `delivery-first.token`, `delivery-second.token` | Independent reviewer accounts. Each can listen and label once |
| `delivery-operator.token` | Check approval, remove evidence, train, inspect the app's results and activate or revert an eligible model |

For an external recognizer choose **External ASR** and supply its actual transcript and matching recording. Enter a second hypothesis only if available. Grant processing permission, analyze, then optionally retain the original recording. The initial clip, hypothesis, second hypothesis, current clarification outcomes, pseudonym, scopes and language are retained only when requested. The record captures the state at save time. Reply audio is never saved by Studio. Record the returned evidence ID for revocation. Both risky and uneventful examples are needed to measure unnecessary interruptions. Do not label a scripted or mock transcription as genuine evidence.

**Review protocol**

1. Each reviewer opens Review, loads the queue, retrieves the audio and independently writes what was spoken. Locking the reference reveals the primary ASR hypothesis. The same reviewer cannot change the locked text. Select the error category, or choose uncertain. Consent to retention does not grant training rights.
2. Only matching normalized references and categories from two accounts advance. Use `clean` for no consequential error. A disagreement or uncertainty blocks training. If the original cannot be reliably labeled, leave it excluded or have the operator erase it.
3. The operator checks privacy, license rights and speaker grouping before approval. A common pseudonym must follow the same speaker across participating apps. Distinct speakers must have distinct codes. No biometric identification is performed. Consent and actual listening remain human attestations.
4. Run **Train on approved clips**. Under **List versions**, choose a version explicitly. **Roll back to rules** removes the active assignment. Select an older eligible version to restore it. Deleting or expiring evidence also removes registered detector versions that depended on it, including shared versions. Separately exported ASR weights and backups require manual removal.
5. Expiry is checked when opening vault transactions. Schedule `python -m studio.research expire` regularly if the server may be idle. Studio's browser uses seven days. The API accepts 1–90 days. Audit metadata persists without transcript or audio.

## Integrating a voice application

The HTTP interface is described in `/openapi.json`. Use a trusted server-side gateway for credentials. Private HTTP endpoints accept a bearer token in the Authorization header. The following synthetic check does not need a token.

```bash
curl -fsS http://127.0.0.1:8101/v2/assess -H 'Content-Type: application/json' \
  -d '{"text":"paanch packet","other":"pandrah packet","confidence":0.61,"language":"hi"}'
```

**WebSocket protocol** under `/v2/session`

| Step | Client sends | Expected result |
|---|---|---|
| Text | `{"provider":"text","text":"five","other":"fifteen"}` | A decision with a question for this example |
| Audio alternative | Initial JSON with provider, language, process set to true, and an app token for private providers | Wait for `ready` before sending bytes |
| Frames | Signed little-endian mono PCM16 at 16 kHz, 1–16,384 samples per binary message. End with plain text `end` | Partial Prisma messages may precede a final decision. Ignore partials for business purposes |
| Playback | `{"op":"speak"}` with private access and processing permission | Provider-generated question WAV, base64 encoded, once per question |
| Reply | `{"op":"reply","value":"fifteen"}` or `{"op":"audio_reply"}` followed by another frame sequence after `ready` | Verify 15, ask a second question, or hold |
| Confirmation | `{"op":"confirm","value":"15","verified":true}` only after actual speaker confirmation | Confirmed field scoped to the route. A transaction still needs all other business checks |
| Optional retention | `{"op":"retain","permissions":{"speaker":"spk-008","retain":true,"training":false,"days":7}}` | Evidence ID for a private, eligible audio source |
| Close | `{"op":"stop"}` | Discard in-memory session |

Use one connection per instruction. Do not trust an ASR guess, an arbitrary client assertion of consent, or a response from a different session. On an error, timeout, lost connection, unresolved field or conflicting instructions, hold and route to a person. The protocol expires idle turns after 120 seconds and caps each connection at 12 control messages. The `action_allowed` field is a signal scoped to the confirmed field. It grants no banking, fulfillment or system privileges. The caller must independently authenticate the speaker and implement idempotency and business validation.

**Speech options**

- `text` and `rehearsal` are key-free. A real voice gateway can use `integration` with its own ASR text and synchronized audio. The test client in [studio_smoke.py](../scripts/studio_smoke.py) demonstrates frame pacing independent of telephony. For live calls resample and stream real-time frames with appropriate participants' consent.
- `prisma` uses the Gnani SDK's streaming client. Configure `GNANI_API_KEY` securely for the server, allow authenticated WebSocket and HTTPS access to `api.vachana.ai`, check the provider's terms, streaming entitlement and credit limits. Test these with permitted audio before presenting them as live. Browser speech synthesis uses the browser's installed speech service for fixed questions. The separate Timbre button uses paid provider speech.
- `whisper` buffers one utterance before inference. Install the optional packages, set `BOLIFIX_WHISPER_DIR` to an approved local CTranslate2 Faster-Whisper directory, and restart. No model is downloaded automatically. The separate Hugging Face training job uses a different checkpoint format.

## Research jobs

Run in the activated environment with the private directory set. All commands stay local. Only pass the rights flag after verifying the relevant permissions.

```bash
python -m studio.research collaborate delivery support --rights-confirmed
python -m studio.research partner-count delivery
python -m studio.research expire
```

Collaborative training requires the speaker's named app list, the operator's separate approval for collaboration and a trusted local operator with authorization from each organization. Only the specified apps can activate a shared version. Gradients are combined on one machine. Do not describe this as secure federated learning. The provider count includes approved records explicitly opted into partner research. No transfer or Prisma training takes place.

For the legacy database, use a private JSON array like `[{"evidence_id":"...","speaker_code":"spk-01"}]` covering all authorized originals. Run `python -m studio.research legacy --assignments /private/assignments.json --rights-confirmed`. This rechecks the existing permission manifest and PCM quality, uses the first review's error category and stable speaker buckets, and produces an offline report only. The original research database is unencrypted and should remain isolated.

**Optional deep learning on Linux CPU**

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0
python -m pip install -r requirements-ml.txt
python -m studio.finetune delivery /private/local-whisper /private/new-run --rights-confirmed
```

Use a trusted multilingual Whisper checkpoint with safetensors, processor, tokenizer and generation configuration. Obtain independent ASR consent and verify the license. The job freezes the encoder, updates the decoder for one pass with AdamW and gradient clipping, evaluates baseline and candidate WER/CER on matching validation and test groups, and writes a private checkpoint. Use a new output directory outside Git. Do not repeatedly select experiments against the test set. No job deploys these weights. Avoid concurrent consent changes during the experiment. Reconcile deletions against all exported artifacts.

**Optional learning assistant and MCP**

Start a trusted local Ollama service with a function-calling model. Set `BOLIFIX_OLLAMA_MODEL` and optionally `BOLIFIX_CRITIC_MODEL` before server startup. Learn uses a fixed list of topics, SQLite vector search and a LangGraph workflow. A selector calls a citation tool, a teaching pass proposes a sentence and a critic can reject it. The critic may use the same model. Generated text can still be wrong. On unavailable models the UI retains the source cards. Disable external tracing when handling private data. Run `python -m studio.mcp_server` from the project root as a local MCP stdio process. It exposes only `lookup_playbook` and `simulate_risk`. Supply synthetic examples only.
