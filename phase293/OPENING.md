# Pairing diagnostic specified before observing the repaired complex transition

The default first greeting was the same for all 34 simple IDs. The first simulated customer message matched exactly on only 2/34 IDs between the raw workflow and the learned simple workflow. In 13/34 pairs, only one side had an opportunity to act. Both runs used the same task seeds and a greedy local simulator. We do not infer a specific numeric cause from this observation.

Do not alter the original one-rollout outcomes, training examples, selection, labels, model, grades, or task order. Include every selected complex workflow that actually differs from the simple seed, regardless of effect direction. If both complex branches yield the same workflow, deduplicate. If there is no actual transition, there is nothing to replay.

For this supplemental check, hold the simulated customer's first message fixed to the **exact first customer message from the selected simple workflow** for each request. Use this reference for all comparators. All score-bearing responses, dialogue continuation, tools and original evaluation code remain on the same pinned engine. Subsequent turns can still vary. Keep the same role seeds and step limit. No response receives a future message, reference action or task score as input.

- If the reference user stops before there can be a modeled agent action, all workflows have the same transcript with that opening. Assign the same reference outcome. Early stops remain in the full denominator.
- When the original final workflow already received that exact opening, reuse its observed result. For a changed workflow and a different opening, run one fresh continuation with the reference opener. No outcome-based retries or refitting.
- Report paired success, wrong-to-right and right-to-wrong separately for the 34 simple and 64 complex requests. Also report 12 and 28 untouched test IDs. This is a sensitivity check conditional on a particular sampled user opener. Do not choose among results by which looks better.
- Same 1-GPU, shared original 79,800-second clock and disk ceiling. Record incomplete pairs if the guard fires. Do not start additional domains.
