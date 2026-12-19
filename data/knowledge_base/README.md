# Medical Knowledge Base

## `medical_knowledge.json`

This is Al Raya Medical Group's approved patient guidance, which grounds the
chatbot's medical answers. Each entry covers one common condition and has:

- `topic` and `content`: written in both English and Arabic. The content covers
  self-care, when to see a doctor, and red flags that need urgent care.
- `keywords`: phrases patients actually use, including colloquial Arabic such
  as "كحة", "سخونية" and "وجع في ضهري".
- `recommended_specialty_id`: a specialty that exists in the hospital dataset.
  A test enforces this.

At load time each entry becomes two retrievable passages, `<id>_en` and
`<id>_ar`.

The content was written for this demonstration project and follows widely
published general guidance. **It has not been clinically reviewed.**
`source_url` is left empty because no external page has been verified for
each entry.

## `safety_rules.json`

These are deterministic emergency and urgent warning-sign rules, used for safety
triage before ordinary retrieval or generation runs. A rule matches only when
every group in `required_groups` has at least one phrase in the user's recent
messages that is not negated. Each group can match in English or in Arabic.

Rule levels:

- `emergency`: the normal chatbot flow stops and the user is told to seek
  emergency care.
- `urgent`: the normal flow continues, but the answer is raised to urgent and
  advises seeing a doctor soon.

The rules are a transparent baseline for a demonstration project, based on public
emergency warning-sign guidance (MedlinePlus). **They have not been clinically
validated.** Phrase coverage is limited by design. A model-based assessment covers
indirect phrasing, and the safety policy can escalate a case but never downgrade
it.
