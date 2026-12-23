# BOLIFIX

[![BOLIFIX checks](https://github.com/girish-5957/bolifix/actions/workflows/test.yml/badge.svg?branch=main)](https://github.com/girish-5957/bolifix/actions/workflows/test.yml)

**Voice error detection, recovery and consent-based learning for Indian-language applications**

> “Paanch nahi, pandrah packet chahiye.”
> “Not five. I need fifteen packets.”

What should a delivery app do if its speech recognizer hears **five**? BOLIFIX checks for conflicting quantities, corrections, negations, names and consequential instructions. It asks a focused question, waits for the speaker to verify the answer, and lets the calling app use only that confirmed field. Two unresolved replies put the interaction on hold.

[Quick start](#quick-start) · [Try the demo](#try-the-demo) · [Live integrations](docs/CONNECT.md) · [API and private review](docs/STUDIO.md) · [Evaluation](docs/EVALUATION.md) · [Security](SECURITY.md)

![BOLIFIX Studio asking for the final quantity in Hindi after two speech recognizers disagree](docs/studio.png)

## Quick start

The local demo runs without an API key or separate model download. The tested environment is Python 3.12 on Linux. On Windows, use Ubuntu in WSL for the same commands.

```bash
git clone https://github.com/girish-5957/bolifix.git
cd bolifix
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m scripts.check_setup
python -m uvicorn studio.api:app --host 127.0.0.1 --port 8101
```

Open the local server at `http://127.0.0.1:8101`. Keep Studio on loopback. The setup checker labels the private vault, providers and training tools as optional.

## Try the demo

| Try | Expected behavior |
|---|---|
| Select **Quantity**, click **Analyze instruction** and reply `pandrah` | Studio proposes **15**. Confirmation releases the quantity. Rejection leaves it unresolved. |
| Give two ambiguous replies such as `five or fifteen` | Studio stops asking and requests manual review. |
| Select **Routine** and analyze | No supported ambiguity triggers a prompt. The app's usual safeguards still apply. |
| Select **Offline audio**, choose the synthetic clips, grant processing permission and use the sample reply | PocketSphinx decodes both English clips locally using a narrow five-versus-fifteen grammar. |
| Open **Model lab** and run the synthetic experiment | Compare a learned detector with rules on held-out simulated speaker IDs. Examine errors, thresholds and model weights. |
| Open **Learn** | Retrieve a project explanation with links to source files. An optional local LLM can add a study note. |

To see how a **connected application** consumes the result, open a second terminal in the project directory. Run the example, type `pandrah`, then type `yes` or `no`.

```bash
source .venv/bin/activate
python -m scripts.order_demo
```

The sample updates an in-memory order draft only after the confirmed quantity matches the displayed proposal and passes the app's own range check. It never places a real order.

## How the two loops work

```mermaid
flowchart TD
    A[Speech or transcript] --> B[Risk assessment]
    B -->|No trigger| C[Normal application checks]
    B -->|Ambiguity| D[Focused question]
    B -->|Sensitive input| H[Hold for manual review]
    D --> E{Speaker verifies a field?}
    E -->|Yes| F[Return confirmed field]
    E -->|Unclear and one attempt left| D
    E -->|Rejected or unresolved| H
    A -. Separate retention permission .-> G[Encrypted private evidence]
    G --> I[Two blind listening reviews]
    I -->|Agreed reference and category| J[Training permission and rights check]
    J --> K[Speaker-disjoint training and evaluation]
    K -->|Pass gates and operator approval| L[Versioned detector]
    L --> B
```

**Recovery** uses rules and an optional learned risk score. The model combines transcript cues, ASR confidence, audio energy, clipping and mel-frequency cepstral coefficients. A score can trigger a question. It cannot authorize a transaction.

**Learning** starts with separate permission. Confirming “15” establishes intent for this conversation. It does not establish every word in the original recording. Two reviewers lock their own transcripts before seeing the ASR hypothesis. Approved examples can train a separate BOLIFIX detector. Releasing a model requires explicit operator action. Revoking a contributing record invalidates dependent detector versions.

## What works today

| Component | Implementation and limits |
|---|---|
| Speech and recovery | FastAPI, WebSockets, PCM audio, text hypotheses and spoken replies. Selected number examples span ten languages. Broader accent and dialect coverage needs validation. |
| Live speech | Gnani Prisma streaming and Timbre playback adapters, plus local Faster-Whisper inference with separately installed weights. Live provider access is required for Gnani. |
| Telephone pilot | Separate Twilio Voice service with signed callbacks, consent, bounded follow-ups and keypad confirmation. Tested with simulated calls. |
| Private review | App-scoped roles, encrypted SQLite payloads, retention expiry, duplicate PCM checks and deletion. Designed for a trusted local research host. |
| Model lifecycle | Logistic regression, threshold selection, held-out evaluation, intervention monitoring, versioned activation and rollback. Local cross-app gradient aggregation requires named participation. |
| Deep learning | Optional PyTorch and Hugging Face Whisper decoder fine-tuning with baseline and candidate WER/CER. Tested with a tiny random checkpoint. |
| Learning assistant | TF-IDF vectors, sqlite-vec, LangChain tools, LangGraph, two read-only MCP tools and an optional Ollama workflow. |

## Tests and measurements

Run the following from a second activated terminal with Studio running.

```bash
python -m pytest -q
python -m scripts.studio_smoke
python -m scripts.benchmark_studio
```

The full local run passed **305 tests** with [ML and phone extras](docs/CONNECT.md). Core installs skip the optional tests.

| Reproducible experiment | Observed result | Scope |
|---|---|---|
| Mismatch flags | 1,000 of 1,000 changes flagged, zero flags on 1,000 identical controls | Templated text pairs with numbers or negation |
| Clarification policy | 54 false alarms for rules and 8 for the candidate, with 4 misses each | 184 synthetic test rows from 800 scripted examples |
| Two-row Levenshtein distance | 99.5% lower peak Python allocation than a full table | Two 512-character strings measured with `tracemalloc` |

These experiments exercise code paths and illustrate trade-offs. They do not establish accuracy on real callers, improved Prisma performance or production readiness. See [evaluation methods and remaining validation](docs/EVALUATION.md).

## Documentation

- [Connect Gnani, Whisper, Ollama and a phone number](docs/CONNECT.md)
- [Run the private review workspace and integrate the API](docs/STUDIO.md)
- [Study the algorithms, object-oriented design and ML pipeline](docs/LEARNING.md)
- [Review privacy and deployment boundaries](SECURITY.md)
- [Run the original Streamlit Showcase and v1 research tools](docs/LEGACY.md)

Independent research project. BOLIFIX does not retrain Gnani Prisma or automatically share recordings between applications.
