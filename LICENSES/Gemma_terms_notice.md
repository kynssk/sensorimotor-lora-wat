# Gemma model and output notice

Checked on 2026-12-26 against the official pages:

- Gemma Terms of Use: https://ai.google.dev/gemma/terms and https://gemma.ai/resources/terms
- The terms page states that it was last modified on April 1, 2026
- Gemma Prohibited Use Policy: https://ai.google.dev/gemma/prohibited_use_policy and https://gemma.ai/resources/prohibited_use_policy
- The prohibited-use page states that it was last modified on February 21, 2024

The appendix of the Gemma Terms of Use lists Gemma 3.

Relevant official statements, recorded here without expanding them into a legal opinion:

- “Output” means the information content output of Gemma or a Model Derivative that results from operating or using Gemma or the Model Derivative.
- “For clarity, Outputs are not deemed Model Derivatives.”
- Section 3.3: “Google claims no rights in Outputs you generate using Gemma. You and your users are solely responsible for Outputs and their subsequent uses.”
- Section 3.1 imposes notice, agreement-copy, modification-notice, and use-restriction conditions on Distribution of Gemma or Model Derivatives. Those conditions concern Gemma and Model Derivatives, not Outputs, because Outputs are not Model Derivatives.
- Use of Gemma or Model Derivatives must not violate the Prohibited Use Policy.

The study used `mlx-community/gemma-3-4b-it-4bit`, a 4-bit MLX conversion of Gemma 3, revision `93724907d4ed1745d2fe50baadf3b0b01a65abf2`. The Hugging Face card for that revision lists `license: gemma`.

This package does not include base-model weights or LoRA adapter weights. A later distribution of adapters would be a distribution of model modifications and would need a separate check against Section 3.1.

Saved generation outputs are included. They are not placed under the study MIT or CC BY grants. Google’s statement that it claims no rights in Outputs is not treated as a copyright licence from the researcher.

One saved instruction-following response was edited only to replace an email-like string with `[REDACTED_EMAIL_LIKE_STRING]`. The stored score for that item was unchanged.
