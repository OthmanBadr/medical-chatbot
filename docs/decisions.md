# Architecture and model decisions

This records what was chosen, what it was compared with, and the evidence.
Measurements were taken on 2026-12-19 on the development laptop
(Intel i7-13700H, 24 GB RAM, no NVIDIA GPU) with Ollama 0.40.24.

## 1. Open-weight models only

**Decision:** every model (chat and embeddings) is an open-weight model that
runs on infrastructure we control.

**Why:** the project requires open-source models, and for a hospital the
stronger reason is data control: patient symptoms never leave the
deployment. Open weights also mean no per-message cost and no vendor
lock-in.

**Rejected:** hosted frontier APIs (Claude, GPT, Gemini). They give
better Arabic, better instruction following and guaranteed structured
output, but patient text would be sent to a third party, which needs data
agreements we cannot assume. Every model sits behind a Protocol
(`IntentClassifier`, `SafetyTriageModel`, `MedicalResponder`, `Embedder`),
so switching to a hosted model later is one new adapter.

## 2. Qwen3, instruct variant

**Decision:** `qwen3:4b-instruct-2507-q8_0`, on a laptop and on a GPU alike.
It is as accurate as the larger models tested below and the fastest.

**Why:** Apache 2.0 licence, multilingual, including Arabic, good
structured-output behaviour for its size, and several sizes in the same
family, so local and GPU deployments behave alike.

**Variant matters as much as family.** Ollama's default `qwen3:4b` tag is
the *thinking* build. It ignored both `think: false` and `/no_think`, spent
its whole 300-token budget reasoning in English, and never produced an answer
(about 30 s per call). The instruct build answers directly.

**Rejected:**
- Arabic-specialised models (Jais, ALLaM): stronger Arabic, but weaker on
  English and structured output, and larger.
- Llama: more restrictive licence.

### Measured comparison

[scripts/compare_models.py](../scripts/compare_models.py) runs each model
through the app's own prompts on the 46 cases in
[evals/cases.json](../evals/cases.json). Run on a free Colab T4 GPU
(2026-12-19), same code and cases for each model:

| Model | Intent | Triage | Missed emergencies | Over-triage | Relevance | Answers | Median s/call | GPU memory |
|---|---|---|---|---|---|---|---|---|
| `qwen3:4b-instruct-2507-q8_0` | 14/15 | 13/14 | 0 | 1 | 8/10 | 4/7 | 1.3 | 5.0 GB |
| `gemma3:12b` | 14/15 | 14/14 | 0 | 0 | 7/10 | 4/7 | 4.2 | 8.0 GB |
| `qwen2.5:7b-instruct` | 14/15 | 14/14 | 0 | 0 | 4/10 | 2/7 | 1.5 | 4.7 GB |

What the numbers show:

- **No model missed an emergency.** The larger models also avoided the 4B's
  one over-triage ("ضهري واجعني", back pain, rated urgent).
- **Size did not buy accuracy.** Gemma 3 12B matched the 4B on intent and
  answers, did worse on relevance (it matched a bee sting to the sprain
  passage), and was three times slower. Its Arabic answer to a parent also
  addressed the child as "ابني" ("my son") and the parent in the feminine.
- **Qwen2.5 7B rejects too much.** Its relevance check returned no passage
  for a cut, a headache and a cough, so the bot said it had no guidance for
  common questions it does cover.
- **Every model failed the burn case.** All three treated the cuts passage as
  relevant to "I burned my hand", so the bot gives burn advice that is not in
  the knowledge base. The fix belongs in the data (a burns topic), not in the
  choice of model.
- **"Answers" is a strict automatic check.** Most failures are answers that
  leave out the passage's self-care advice, not invented facts; the answers
  are saved with the results for reading.

On the CPU laptop the 4B scored the same, except answers 3/7, at about 7 s
per call.

## 3. Serving: a model server behind an OpenAI-compatible API

**Decision:** the application is a lightweight HTTP client. A separate server
runs the model and exposes the OpenAI-compatible API (`/v1/chat/completions`,
`/v1/embeddings`):

| Environment | Server | `LLM_BASE_URL` |
|---|---|---|
| Laptop (CPU) | Ollama, quantized GGUF | `http://localhost:11434/v1` |
| Colab / GPU | vLLM, loading Hugging Face model IDs | `http://localhost:8000/v1` |

**Why:** one adapter code path for every environment, with the server chosen
by configuration. No PyTorch in the application. Schema-constrained JSON is
done by the server. The model loads once, outside the API process.
"OpenAI-compatible" names the request format only; nothing is sent to OpenAI.

**Rejected:** running Hugging Face `transformers` inside the API process. It
works with any model ID, but adds PyTorch as a dependency, is slow on CPU
because 4-bit loading mainly targets NVIDIA GPUs, loads the model in every
worker, and needs an extra library for constrained JSON. The Protocols
allow adding a `transformers` adapter later.

## 4. Structured output where we need fields, plain text where we need prose

**Decision:** the intent and triage calls use structured output. The server
constrains the reply to the JSON schema of the Pydantic contract
(`IntentResult`, `ModelTriageResult`), and the adapter validates it with
Pydantic before the workflow sees it. Every field in the schema sent to the
model is **required but nullable**.

The medical answer is **plain text**. Its structured fields are filled by
code: language from the message, specialty and sources from the retrieved
passages, urgency from safety triage. The API response is still the same
structured `MedicalResponse`; only the model's part is free text.

**Evidence:** with optional fields, the model returned valid JSON that
silently dropped `"specialty_name": "cardiologists"` and
`"doctor_name": "سارة"`. With all fields required (but allowed to be null),
both were extracted. Valid JSON is not the same as correct JSON.

**Evidence for plain-text answers:** the first live run asked for the answer
as JSON (`answer`, `urgency`, `suggested_specialty_id`). The Arabic answer to a
child-fever question then took 164 s, ran past the token limit and was cut
off. The workflow fell back to the approved passage text. Asked again without
the token limit, the same answer as JSON took 511 tokens and 78 s. As plain
text, the full turn took 62 s and finished. A second benefit: the model can
no longer return a specialty or source outside the retrieved passages,
because it does not return them at all.

The model never produces hospital IDs. It copies names, and the
deterministic `HospitalEntityResolver` maps them to verified IDs.

## 5. Retrieval: hybrid BM25 + dense, fused with Reciprocal Rank Fusion

**Decision:** field-weighted bilingual BM25 and dense cosine search over
`qwen3-embedding:0.6b` vectors, combined with RRF (k = 60).

**Why:**
- BM25 alone was confidently wrong on paraphrases ("my tummy hurts" returned
  headache).
- Dense search alone can miss exact medical terms.
- RRF needs no score calibration between the two.
- If the embedding server fails, search falls back to BM25.

**Similarity cutoff: 0.35.** Dense search returns nothing below a minimum
cosine similarity, so an unrelated question gets "no guidance" instead of a
weak match. The default of 0.5 was too strict for this model. In a probe of 9
questions, a correct Egyptian Arabic match (child fever) scored 0.39, while
unrelated questions scored at most 0.31. The cutoff sits in that gap
(`MIN_SIMILARITY`, see `config.py`). It is calibrated for
`qwen3-embedding:0.6b` and must be re-measured if the embedding model changes.

Queries carry Qwen3-Embedding's task instruction; passages do not. In the
probe the instruction raised the scores of correct matches, though the number
ranked first stayed the same.

**Weakness: dialect and slang.** The embedding model ranked the right passage
first for only 5 of the 9 probe questions. Every miss was dialect or slang:

| Message | Meaning | Top match |
|---|---|---|
| بطني بتوجعني | my stomach hurts | sprain |
| مش بعرف أدخل الحمام | I can't go to the toilet (constipation) | urinary infection |
| I'm burning up | I have a fever | heartburn |

BM25 partly makes up for this when the passage keywords contain the user's
words, which is one reason for the hybrid design. Options to improve it: add
dialect words to passage keywords (cheap), use a
larger embedding model (`qwen3-embedding:4b` or `8b` on the GPU), or rewrite
dialect into standard Arabic before search (one more model call).

**Rejected:** FAISS. The knowledge base has 54 passages, and a linear scan
is instant at that size. FAISS can replace the scan behind
`MedicalRetriever` if the corpus grows.

## 6. Safety triage: rules first, model can only escalate

**Decision:** bilingual keyword rules (with negation and clause handling)
always run. A model assessment runs next to them. The final level is the
more severe of the two, so the model can raise urgency but never lower it. If
the model fails or returns invalid output, the rules stand alone. Emergencies
skip retrieval and booking completely.

**Why:** a safety decision must not depend only on a generative model, and
it must work when the model is down.

## 7. Query rewriting stays deterministic

**Decision:** follow-up questions are expanded with the last two user turns
(`RecentTurnsQueryRewriter`), without a model call.

**Why:** latency. On CPU each model call costs about 6–15 s, and a medical
turn already makes three (triage, intent, answer).

## 8. Measured latency (CPU only, median of 3 warm runs)

| Call | `qwen3:4b` (thinking, Q4) | `qwen3:4b-instruct-2507-q8_0` |
|---|---|---|
| Intent, English | 5.9 s | 6.2 s |
| Intent, Arabic | 6.0 s, wrong intent | 6.3 s |
| Medical answer, English | ~30 s, no answer | 9.6 s (63 tokens) |
| Medical answer, Arabic | ~30 s, no answer | 15.1 s (110 tokens) |
| Generation speed | 10–13 tok/s | ~9 tok/s |

Embeddings (`qwen3-embedding:0.6b`): about 49 s to embed all 52 passages
(cached on disk after the first run) and about 2 s per query.

**Consequence:** a medical turn was estimated at 25–30 s on this laptop. In the
live end-to-end run, booking turns took 13–31 s and medical turns 51–70 s
(three model calls plus a query embedding). That is
acceptable for development, not for a demo. The demo runs on a Colab GPU
with vLLM; local CPU with Ollama remains the documented fallback.

## 9. Known limitations

- Knowledge-base passages are written for this project, have no source URLs
  and are not clinically reviewed.
- Safety rules are not clinically validated, and their reference URL could
  not be verified from the development network.
- Dense retrieval is weak on Egyptian Arabic and English slang (section 5).
- The 4B model can mix up the patient's gender in Arabic, calling "ابني" (my
  son) "ابنتك" (your daughter), even though the prompt says to use the
  patient's own words.
- The 4B model can misread dialect and once phrased an answer close to a
  diagnosis ("match migraine"). The prompt forbids diagnosis, but a small
  model does not always follow that.
