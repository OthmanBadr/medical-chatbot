# Medical Knowledge Base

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
