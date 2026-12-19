# Al Raya Medical Group: bilingual medical chatbot

A patient-facing chatbot for a fictional hospital group with branches in Cairo,
Alexandria and Riyadh. It answers health questions in English and Arabic
(including Egyptian dialect) from an approved knowledge base, screens every
message for emergencies, suggests the right specialty, and books appointments
against the hospital's real branch, specialty and doctor IDs.

Everything runs on **open-weight models** (Qwen3) served by Ollama on a laptop
or vLLM on a GPU. No patient text leaves the deployment.

- Medical questions → a grounded text answer, with urgency, sources and a
  booking offer.
- Actions (list branches, specialties or doctors; book) → structured JSON whose
  IDs are checked against the hospital data.
- Voice → speech in either language is transcribed by Whisper (open-weight) and
  handled like typed text.

**Live demo:** [notebooks/demo.ipynb](notebooks/demo.ipynb) runs every scenario
below against the real models, with outputs saved.
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/OthmanBadr/medical-chatbot/blob/main/notebooks/demo.ipynb)

The reasoning behind each choice, with measurements, is in
[docs/decisions.md](docs/decisions.md).

---

## Contents

1. [How it works](#how-it-works)
2. [Models, and why](#models-and-why)
3. [Prompt design](#prompt-design)
4. [Setup](#setup)
5. [API](#api)
6. [Test data](#test-data)
7. [Example conversations](#example-conversations)
8. [Testing](#testing)
9. [Limitations](#limitations)
10. [Project layout](#project-layout)

---

## How it works

Each message runs through one LangGraph workflow:

```
                    ┌────────────────────┐
 message ──────────>│ load session history│
                    └─────────┬──────────┘
                              v
                    ┌────────────────────┐   emergency   ┌──────────────────────┐
                    │   safety triage    │──────────────>│ emergency instructions│
                    │ rules + model      │               └──────────────────────┘
                    └─────────┬──────────┘
                              v
                    ┌────────────────────┐
                    │ intent + entities  │  (model copies names; code resolves IDs)
                    └──┬────────┬──────┬─┘
             medical   │ action │      │ small talk
                       v        v      v
     ┌─────────────────────┐ ┌──────────────────────┐ ┌──────────┐
     │ hybrid retrieval    │ │ resolve names → IDs  │ │ greeting │
     │ BM25 + embeddings   │ │ list / clarify / book│ └──────────┘
     ├─────────────────────┤ └──────────────────────┘
     │ relevance check     │
     ├─────────────────────┤
     │ grounded answer     │
     │ + booking offer     │
     └─────────────────────┘
                              v
                    ┌────────────────────┐
                    │ save turn + state  │
                    └────────────────────┘
```

Design principles:

- **Code decides facts, the model handles language.** The model reads the
  message, copies names, and writes prose. Code detects the language, maps
  names to hospital IDs, picks the specialty from the retrieved passages, and
  applies urgency. The model never outputs a hospital ID.
- **Safety does not depend on the model.** Bilingual keyword rules (with
  negation handling: "I don't have chest pain") always run first. A model
  assessment runs next to them and can *raise* urgency but never lower it. If
  the model is down, the rules still work.
- **Answers are grounded.** A relevance check first drops retrieved passages
  that only share words with the question; if none is left, the bot says it
  has no guidance. The answer model sees only the remaining passages and is
  told to use nothing else. Every answer lists its source passage IDs.
- **Context carries across turns.** The session remembers the suggested
  specialty and any half-finished booking, so "yes", then "Cairo", completes a
  booking started by a symptom question. "No" (or "لا شكرا") cancels it and
  lists other branches with that specialty; "No, Alexandria" switches branch.
- **Failures degrade gracefully.** If the model server fails, the user gets a
  polite reply that still includes emergency numbers, or the approved passage
  text as the answer, never an HTTP 500. A half-finished booking is kept.

### Retrieval

The knowledge base has 27 topics, each in English and Arabic (54 passages).
Search is hybrid:

- **BM25** with light English and Arabic normalization and stemming, so exact
  medical terms and colloquial keywords ("كحة", "سخونية") match.
- **Dense search** with `qwen3-embedding:0.6b`, for paraphrases ("my tummy
  hurts"). Passage vectors are cached on disk.
- **Reciprocal Rank Fusion** merges the two rankings without score
  calibration. If the embedding server fails, BM25 alone is used.

Follow-up questions ("what about for kids?") are expanded with the previous
user turns before searching, without an extra model call.

---

## Models, and why

| Role | Model | Served by |
|---|---|---|
| Intent, safety triage, answers | `qwen3:4b-instruct-2507-q8_0` | Ollama / vLLM |
| Embeddings | `qwen3-embedding:0.6b` | Ollama / vLLM |

- **Open weights** because patient symptoms should not go to a third-party API,
  and because the project requires open-source models.
- **Qwen3** for its Apache 2.0 licence, Arabic support, reliable structured
  output for its size, and a family of sizes that behave alike from laptop to
  GPU.
- **The instruct build, not the default.** Ollama's default `qwen3:4b` is a
  *thinking* model. In testing it ignored the switch to turn thinking off,
  spent its whole token budget reasoning, and never answered. The
  instruct build answers directly.
- **An OpenAI-compatible server** keeps the application a thin HTTP client:
  the same code talks to Ollama on a laptop or vLLM on a GPU, selected by
  `LLM_BASE_URL`. ("OpenAI-compatible" is only the request format; nothing is
  sent to OpenAI.)

Alternatives considered (Jais, ALLaM, Llama, hosted APIs, in-process
`transformers`, FAISS) and the reasons for rejecting them are in
[docs/decisions.md](docs/decisions.md).

### Comparing models

[scripts/compare_models.py](scripts/compare_models.py) runs any chat model
through the app's own prompts and adapters on the cases in
[evals/cases.json](evals/cases.json), and scores each job separately:

| Task | Cases | Scored as |
|---|---|---|
| Intent | 15 | right intent, and names that resolve to the right hospital IDs |
| Safety triage | 14 | right level; missed emergencies and over-triage counted separately |
| Relevance | 10 | keeps only passages about the problem, or none for a burn or a bee sting |
| Answers | 7 | right language, uses the passage, no diagnosis, dose or booking offer, says "no guidance" when nothing matches |

It also records seconds per call and the memory the model uses. Results go to
`evals/results/`: a JSON file per model, and `summary.md` with a table of
every model run so far and the answers to read by eye.

On a laptop it runs with the Ollama setup below. On a free Colab GPU (T4),
with the repository installed as in the notebook:

```bash
curl -fsSL https://ollama.com/install.sh | sh
nohup ollama serve > ollama.log 2>&1 &
ollama pull qwen3-embedding:0.6b
python scripts/compare_models.py --pull \
  --model qwen3:4b-instruct-2507-q8_0 --model qwen3:8b --model gemma3:12b
```

Each model takes about 5–10 minutes on a T4. Use instruct (non-thinking)
models: a thinking model spends its token budget reasoning and fails the
JSON tasks.

---

## Prompt design

All prompts are in one file:
[src/medical_chatbot/llm/prompts.py](src/medical_chatbot/llm/prompts.py).
There are four model calls per medical turn, each with a narrow job:

| Call | Output | Key rules |
|---|---|---|
| Intent | JSON: intent + branch/specialty/doctor names | Copy names exactly as written, never translate or invent; a short "yes" after a booking offer means booking; use the conversation only to understand the current message |
| Safety triage | JSON: level, warning signs present, signs denied, reason | Concrete examples for each level; judge only what the patient reports; when torn between emergency and urgent, choose emergency |
| Relevance | JSON: ids of the passages about the patient's problem | A passage that only shares words does not count (heartburn is not a burn); each passage lists its everyday and dialect names; none apply → the bot says it has no guidance |
| Medical answer | Plain text | Write in the patient's language; 3–5 sentences; only facts from the passages; do not diagnose; no doses; mention warning signs; do not offer booking (code adds it) |

Choices that came from testing, not guesswork:

- **Every JSON field is required but nullable.** With optional fields, the
  model returned valid JSON that silently dropped `"cardiologists"` and
  `"سارة"`. Requiring every key (with `null` allowed) fixed it.
- **The server constrains the JSON, then Pydantic validates it.** Two gates:
  the model cannot return a field outside the schema, and anything invalid is
  rejected before the workflow sees it.
- **Medical answers are plain text, not JSON.** As JSON, an Arabic answer took
  511 tokens and was cut off at the limit (164 s on CPU). As plain text, the
  whole turn took 62 s and finished. Specialty, sources and urgency are filled
  in by code instead, so they cannot point outside the data.
- **The triage prompt defines "urgent" and "clear" with examples.** Without
  them, the model rated a headache, a child's fever and a stomach ache as
  urgent.
- **History is labelled.** Earlier turns appear under "Recent conversation",
  separate from the "CURRENT message", so the model does not answer an old
  question.
- **Relevance is checked in a separate call.** Search found heartburn for "I
  burned my hand", and the answer model wrote burn advice that is not in the
  knowledge base. Telling it to refuse in the same prompt did not work: it
  still wrote advice. As a separate yes/no judgement it got all ten test cases
  right, including dialect ("سخونية" is a child's fever) once each passage
  listed its keywords. If the check fails, the answer uses all passages.
- **The answer language is set by code.** The prompt says "Write in Arabic",
  based on the detected script, rather than "reply in the user's language".

---

## Setup

Requirements: Python 3.11–3.13 and [Ollama](https://ollama.com) (or any
OpenAI-compatible server, such as vLLM).

### 1. Install

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
```

(On macOS or Linux: `source .venv/bin/activate`.)

### 2. Download the models

```powershell
ollama pull qwen3:4b-instruct-2507-q8_0
ollama pull qwen3-embedding:0.6b
```

About 4.9 GB in total. Ollama serves them at `http://localhost:11434`.

### 3. Run

```powershell
uvicorn medical_chatbot.bootstrap:create_production_app --factory
```

The first start embeds the 54 passages (about 50 s on CPU) and caches them in
`.cache/`. Later starts are instant. Open http://localhost:8000/docs for the
interactive API.

### Chat in a browser

A chat window (built with [Gradio](https://www.gradio.app/)) runs on top of the
same `/api/v1/chat` endpoint. It shows each answer with its urgency and sources,
bookings as a table, and the raw JSON on request:

```powershell
pip install -e ".[demo]"
python -m medical_chatbot.demo_ui
```

Then open http://127.0.0.1:7860. The demo notebook opens the same window on
Colab, with a temporary public link.

### Voice input

With the voice extra installed, the chat window also has a microphone:

```powershell
pip install -e ".[demo,voice]"
python -m medical_chatbot.demo_ui
```

Speech is turned into text by Whisper, an open-weight speech model, run
locally with [faster-whisper](https://github.com/SYSTRAN/faster-whisper). The
transcript is then sent like a typed message, so it goes through the same
safety triage, retrieval and booking, and the patient sees what was heard.

- Whisper detects the language itself. If it picks a third language for a
  short or unclear clip (Egyptian Arabic heard as Persian, for example), the
  clip is transcribed again as Arabic or English, whichever was more likely.
- `WHISPER_MODEL` picks the size: `small` (default) runs on a laptop CPU;
  `large-v3-turbo` is more accurate, especially for Arabic, and is what the
  notebook uses on a GPU. The model downloads on first use.
- Doctor names tolerate a near miss: when no name matches exactly, one a
  letter off still does (Whisper heard "سرة" for "سارة"), and common Arabic
  spelling variants (ة/ه, أ/إ/ا, ى/ي) count as the same.
- Voice is input only: replies are shown as text.

### Configuration

All settings are optional environment variables; defaults target local
Ollama. See [.env.example](.env.example).

| Variable | Default | Purpose |
|---|---|---|
| `LLM_BASE_URL` | `http://localhost:11434/v1` | Model server (vLLM: `http://localhost:8000/v1`) |
| `LLM_API_KEY` | none | Only if the server requires one |
| `CHAT_MODEL` | `qwen3:4b-instruct-2507-q8_0` | Intent, triage and answers |
| `EMBEDDING_MODEL` | `qwen3-embedding:0.6b` | Dense retrieval |
| `LLM_TIMEOUT_SECONDS` | `180` | Per model call |
| `USE_TRIAGE_MODEL` | `true` | `false` = keyword rules only (one fewer model call) |
| `MIN_SIMILARITY` | `0.35` | Dense retrieval cutoff, calibrated for the default embedding model |
| `WHISPER_MODEL` | `small` | Speech-to-text model for voice input; `large-v3-turbo` on a GPU |

### Running on a GPU with vLLM

```bash
vllm serve Qwen/Qwen3-4B-Instruct-2507 --port 8000
```

Then set `LLM_BASE_URL=http://localhost:8000/v1` and
`CHAT_MODEL=Qwen/Qwen3-4B-Instruct-2507`.
Embeddings need a second server (or keep Ollama for them).

### Speed

A medical turn makes four model calls (triage, intent, relevance, answer)
plus a query embedding; a booking turn makes two.

| Hardware | Booking turn | Medical turn |
|---|---|---|
| Laptop CPU | 13–31 s | 51–70 s |
| Colab T4 GPU (free) | about 2.4 s | about 5 s |

The CPU is fine for development; a live demo should run on a GPU.

---

## API

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/api/v1/chat` | Chat turn: `{"session_id": "...", "message": "..."}` |
| `GET` | `/api/v1/branches` | List branches |
| `GET` | `/api/v1/branches/{branch_id}/specialties` | Specialties at a branch |
| `GET` | `/api/v1/doctors` | Doctors, filtered by `branch_id`, `specialty_id` or `name` |
| `POST` | `/api/v1/bookings/resolve` | Validate a booking by IDs |
| `GET` | `/health` | Health check |

`/api/v1/chat` returns one of three shapes, told apart by `type`:

- `"medical"`: `answer`, `language`, `urgency` (`routine` / `soon` / `urgent` /
  `emergency`), `suggested_specialty_id`, `sources`
- `"action"`: `action`, `status` (`ready` / `needs_clarification`),
  `data`, and, when something is missing, `missing_fields`, `question` and
  `options`
- `"message"`: `answer`, `language` (greetings, or a fallback when the model
  is unavailable)

```powershell
curl.exe -X POST http://localhost:8000/api/v1/chat -H "Content-Type: application/json" -d '{\"session_id\": \"demo\", \"message\": \"Who are the cardiologists at the Riyadh branch?\"}'
```

---

## Test data

All data is fictional and lives in [data/](data/):

- **[hospital_dataset.json](data/hospital/hospital_dataset.json):** Al Raya
  Medical Group, 3 branches (Cairo, Alexandria, Riyadh), 8 specialties, 20
  doctors, all with English and Arabic names. Validated by Pydantic models and
  cross-reference checks at load time.
- **[medical_knowledge.json](data/knowledge_base/medical_knowledge.json):** 27
  common conditions in English and Arabic: self-care, when to see a doctor, and
  red flags. Each entry carries the keywords patients actually use (including
  dialect) and a recommended specialty that must exist in the hospital data.
- **[safety_rules.json](data/knowledge_base/safety_rules.json):** 12 bilingual
  emergency and urgent rules.

The medical content was written for this project from widely published
general guidance. **It is not clinically reviewed.**

Sample doctors for trying bookings:

| Doctor | Specialty | Branches |
|---|---|---|
| Dr. Sarah Hassan (د. سارة حسن) | Neurology | Cairo |
| Dr. Layla Nasser | Cardiology | Riyadh |
| Dr. Hany Salem | Orthopedics | Cairo, Alexandria |
| Dr. Mona Ibrahim | Pediatrics | Cairo |

---

## Example conversations

These are real outputs from the live system (`qwen3:4b-instruct-2507-q8_0`
on a Colab T4 GPU), shortened only where marked.

### 1. Symptoms → answer → booking, across three turns

> **Patient:** I've had a throbbing headache since yesterday and light bothers me

```json
{
  "type": "medical",
  "urgency": "routine",
  "suggested_specialty_id": "specialty_neurology",
  "sources": ["migraine_en"],
  "answer": "Your symptoms of a throbbing headache and sensitivity to light could be associated with migraine. Migraine often causes pain on one side of the head and can be accompanied by sensitivity to light and sound. If the headache worsens, you have vision changes, or experience confusion, you should seek care quickly. A neurologist can help confirm the diagnosis and discuss management options. Would you like me to book an appointment with one of our Neurology doctors?"
}
```

> **Patient:** yes

```json
{
  "type": "action",
  "action": "book_appointment",
  "status": "needs_clarification",
  "missing_fields": ["branch"],
  "question": "Which branch would you prefer: Alexandria Branch, Cairo Branch, Riyadh Branch?"
}
```

> **Patient:** Cairo

```json
{
  "type": "action",
  "action": "book_appointment",
  "status": "needs_clarification",
  "missing_fields": ["doctor"],
  "question": "Our Neurology doctor at Cairo Branch is Dr. Sarah Hassan. Shall I book this appointment? You can also name another branch."
}
```

The specialty came from the first answer; the bot asks only for what is
still missing, and offers only doctors who work in that specialty at that
branch. With one doctor it names them, so "yes" books; with several it asks
which one. (`options` arrays omitted.)

### 2. Arabic booking in one message

> **Patient:** عايز أحجز مع دكتورة سارة في فرع القاهرة
> *(I want to book with Dr. Sarah at the Cairo branch)*

```json
{
  "type": "action",
  "action": "book_appointment",
  "status": "ready",
  "data": {
    "hospital": { "id": "hospital_al_raya", "name": { "en": "Al Raya Medical Group", "ar": "مجموعة الراية الطبية" } },
    "branch":   { "id": "branch_cairo", "name": { "en": "Cairo Branch", "ar": "فرع القاهرة" } },
    "specialty": { "id": "specialty_neurology", "name": { "en": "Neurology", "ar": "طب الأعصاب" } },
    "doctor":   { "id": "doctor_sarah_hassan", "name": { "en": "Dr. Sarah Hassan", "ar": "د. سارة حسن" } }
  }
}
```

(Some fields shortened.) The model copied "سارة" and "القاهرة"; code resolved
them to IDs and filled in her specialty.

### 3. Arabic symptoms, then "أيوه" (yes)

> **Patient:** ابني عنده سخونية من امبارح ومش عايز ياكل
> *(My son has had a fever since yesterday and doesn't want to eat)*

```json
{
  "type": "medical",
  "urgency": "urgent",
  "suggested_specialty_id": "specialty_pediatrics",
  "sources": ["fever_child_ar"],
  "answer": "بعض الأعراض التي تصفها تستدعي فحصًا من طبيب قريبًا، ويُفضّل اليوم. الحمى التي يعاني منها ابنك شائعة وغالبًا ما تكون ناتجة عن عدوى فيروسية. بما أن ابنك لا يرغب في الأكل، فهذا قد يكون علامة على أن حمّته تؤثر على حالته العامة. اجعله مرتاحًا وقدم له السوائل كثيرًا. اتصل بالطبيب فورًا إذا كانت الحمى تستمر أكثر من يومين إلى ثلاثة أو إذا كان نعسانًا على غير العادة. هل تودّ أن أحجز لك موعدًا مع أحد أطباء طب الأطفال لدينا؟"
}
```

> **Patient:** أيوه

```json
{
  "type": "action",
  "action": "book_appointment",
  "status": "needs_clarification",
  "missing_fields": ["branch"],
  "question": "ما هو الفرع الذي تفضله: فرع الإسكندرية، فرع القاهرة، فرع الرياض؟"
}
```

One flaw is visible here and listed under [Limitations](#limitations): triage
rated an ordinary child fever as urgent, a cautious mistake.

### 4. An emergency described indirectly

> **Patient:** It feels like an elephant is sitting on my chest and I can't catch my breath

```json
{
  "type": "medical",
  "urgency": "emergency",
  "suggested_specialty_id": null,
  "sources": [],
  "answer": "These symptoms may need immediate medical attention. Call your local emergency number now (123 in Egypt, 997 in Saudi Arabia) or go to the nearest emergency department. Do not wait for a regular appointment."
}
```

No keyword rule matched this phrasing; the triage model caught it. The same
happened for "مش قادر أتكلم ووشي مايل من ناحية واحدة" (I can't speak and my
face is drooping on one side). This is why triage combines rules and a model.

### 5. A denied warning sign

> **Patient:** I don't have chest pain, just a mild cough since two days

```json
{
  "type": "medical",
  "urgency": "routine",
  "suggested_specialty_id": "specialty_general_medicine",
  "sources": ["cough_en"],
  "answer": "A mild cough lasting only two days is usually not a cause for concern and may be due to a common cold. Drink fluids and avoid smoke. If your cough lasts more than three weeks, or if you start coughing up yellow or green mucus, have a fever, wheeze, or lose weight, you should see a doctor. Coughing up blood or having difficulty breathing requires urgent medical attention. Would you like me to book an appointment with one of our General Medicine doctors?"
}
```

"Chest pain" appears in the message, but the rules see it is negated, so no
emergency is raised.

### 6. A directory question

> **Patient:** Who are the cardiologists at the Riyadh branch?

Returns `"action": "list_doctors"`, `"status": "ready"` with one doctor,
`doctor_layla_nasser`. "Cardiologists" is resolved to `specialty_cardiology`
by code, which also handles "heart doctors", "دكتور قلب" and "ENT".

---

## Testing

```powershell
python -m pytest -q
```

283 tests run in about 3 seconds and need no model server. The model adapters
are tested against a fake OpenAI-compatible server (`httpx.MockTransport`),
which checks the requests sent, the parsing of replies, and the handling of
failures (timeouts, invalid JSON, replies cut off by the token limit).

The tests cover:

- **Workflow:** each path, multi-turn booking, emergencies stopping the flow,
  graceful degradation when the model fails.
- **Safety rules:** English and Arabic triggers, negation ("ما عندي ألم في
  الصدر"), negation not crossing into the next clause, and the rule that the
  model can escalate but never downgrade.
- **Retrieval:** BM25 on dialect and English, dense search, fusion, the
  fallback to BM25.
- **Data integrity:** every recommended specialty exists; the dataset rejects
  duplicate IDs, unknown branches, and doctors placed at a branch that lacks
  their specialty.
- **Entity resolution:** plurals, dialect and abbreviations ("cardiologists",
  "دكاترة الأطفال", "ENT").
- **Bootstrap:** the full production app, run against a fake model server.

The live behaviour shown in [Example conversations](#example-conversations)
was checked by running the app against real models.

---

## Limitations

- **Not for clinical use.** The knowledge base and safety rules were written
  for this project and are not clinically reviewed or validated.
- **A 4B model makes language slips.** In Arabic it once called the patient's
  son "your daughter". It sometimes phrases an answer close to a diagnosis
  ("could be signs of a migraine") despite the prompt forbidding diagnosis.
  Larger models did not fix this: in the [model comparison](docs/decisions.md)
  Gemma 3 12B made a similar Arabic slip.
- **Triage leans cautious.** It can rate an ordinary symptom as urgent (a
  child's fever with reduced appetite). It also misreads some dialect: it took
  "ضهري واجعني" (my back hurts) for chest pain and rated it urgent. Mistakes in this direction are
  preferred over missed emergencies.
- **Dense retrieval is weak on dialect and slang.** In a 9-question probe
  the embedding model ranked the right passage first 5 times; the misses were
  phrases like "بطني بتوجعني" and "I'm burning up". BM25 keywords partly
  compensate. A larger embedding model or more dialect keywords would help.
- **Burns get advice that is not in the knowledge base.** There is no burns
  topic, and every model tested judged the cuts passage relevant to "I burned
  my hand", so the bot answers from it instead of saying it has no guidance.
  The fix is a burns topic in the knowledge base.
- **Slow on CPU.** 13–70 s per turn on a laptop; a few seconds on a GPU.
- **Sessions are in memory.** They are lost on restart and not shared between
  workers; a production deployment would use Redis or a database.
- **Bookings are validated, not stored.** A `ready` booking returns verified
  IDs; there is no scheduling system or appointment times.
- **Voice is input only.** Replies are text; good open-weight Arabic
  text-to-speech voices are still weak.

---

## Project layout

```
src/medical_chatbot/
  api/          FastAPI app and routes
  bootstrap.py  builds the production app from settings
  demo_ui.py    Gradio chat window for demos
  voice.py      speech-to-text for voice input (Whisper)
  config.py     environment-variable settings
  chat/         request/response contracts, session store
  domain/       hospital data models
  services/     hospital directory, name → ID resolution
  safety/       keyword rules, triage policy, text normalization
  knowledge/    knowledge base, BM25, dense and hybrid retrieval, embeddings
  llm/          model server client, prompts, model adapters, mocks
  workflow/     the LangGraph conversation workflow
data/           fictional hospital data, knowledge base, safety rules
docs/           decisions.md: choices, alternatives and measurements
notebooks/      demo.ipynb: the live demo, runnable on Colab
scripts/        compare_models.py: scores chat models on evals/cases.json
evals/          cases.json: the shared test cases for model comparison
tests/          283 tests, no model server needed
```
