# RQ2 v3 score head training protocol

This protocol applies to both games and all 32 current agents. Fix the rules before collecting rollouts. The training procedure receives each current 420-row score vector and the corresponding live simulator. It uses the standard report encoding. A profile identifier routes the simulator and the current scores. Neither optimizer receives a fault label. Neither procedure uses a reference policy, recorded trajectories, teacher scores, benchmark seeds, or validation and test outcomes.

## Shared representation

Use the first 420 rows of the cached CPU NanoJev activation difference matrix X. Keep the backbone fixed. Each method independently adds a 1024-element vector to the current scalar head. The resulting logits are current logits plus X times the update. Save both vectors in a separate file per profile. Reload them and require exact reconstruction of the exported float32 scores on the training machine.

## SFT by preference distillation

Build a synthetic preference table on all combinations of progress p, alignment a, danger r and hit opportunity e. Use the same rule for both games. Let u = 2.8 p/6 + 3.5 a/4 - 10 (r/2)^2 + 8 e/3. Better progress, better aim and better hit opportunities increase utility. The quadratic penalty gives high danger priority over a shot. For each pair of reports the target preference probability is sigmoid of their utility difference.

Fit the log odds of all these pairwise preferences by least squares. Centering the logits makes this equivalent to a regression on 420 centered scores. Solve in float64 with a ridge of 0.001 on the head update. This is a supervised update on synthetic pairs, with zero game rollouts. There are 87,990 distinct unordered pairs. SFT does not supply an initialization, target or reward for GRPO.

## GRPO on game rewards

Use the 10 train seeds followed by 20 fit seeds from the corresponding pre-existing split. Traverse this sequence twice in 15 rounds of four seeds. For each seed generate six complete stochastic games with independent sampling offsets. Every group uses the latest head and a fixed simulator. Each group's reward is the native experiment's final shaped game score. Center rewards within each seed and divide by their population standard deviation plus 0.00001. A constant group contributes no update. Temperature decreases linearly from 4.0 to 1.8 across rounds. Sampling offsets equal 7350000 + 10000 times the zero-based round index + 101 times the zero-based sample index.

Fit a residual in four directions, using each report grade scaled to [-1,1]. Project those directions into the scalar head with the same centered ridge operator as SFT. Start each profile at zero residual. The four coefficients can take either sign. Each round uses six full-batch Adam steps at learning rate 0.55 with fresh moments and gradient norm capped at 1. The objective maximizes the clipped action probability ratio times the group advantage, with ratio bounds 0.8 and 1.2 and a 0.02 penalty on forward KL from the latest sampling distribution. Average across decisions within an episode, then across eligible episodes. Exclude forced decisions with no alternative report. Use the final iterate. No checkpoint selection uses evaluation data.

Each profile consumes 360 full GRPO games, for 11,520 in total. The exported train_seeds field contains 30 distinct seeds per profile. Paired profiles share the same training schedule. Use at most four simultaneous simulator workers. Record training statistics and protocol hash in training.log. The data file is heads.jsonl. Each deltas/<profile>.pt file contains sft and grpo updates relative to that profile's current head.
