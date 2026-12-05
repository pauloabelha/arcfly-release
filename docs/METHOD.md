# How ARC-Fly works

The experiment asks whether a policy can execute through a circuit built from fly connectome wiring. The policy was fitted offline, deliberately on the public games evaluated here. The interesting unknown is whether this particular wiring makes any policies easier to fit or generalize. The present runs do not answer that.

## One decision

1. The SDK adapter reads the settled 64 × 64 frame and legal actions.
2. An engineered pixel projection drives currents into selected photoreceptors. The checkpoint masks the last frame row.
3. A leaky integrate-and-fire simulation advances 300 ms. The checkpoint uses a graph with 166,700 neurons and carries its state across moves and levels.
4. A fixed decoder reads selected descending-neuron spikes after the first 100 ms of simulated time. It chooses a button or a click coordinate. The environment, not the simulator, applies the action and returns the next frame.

The weights are fixed during play. The experiment uses an engineered readout, optical projection and circuit modifications; it does not model the body or establish biologically realistic learning. The ground truth for action timing is the simulation log, not the animation.

## Where to look in the code

| Question | File |
| --- | --- |
| What does the policy receive from ARC? | [Official SDK boundary](../research/official_arc_sdk.py) |
| How do spikes become an action? | [Continuous controller](../research/continuous_relay.py) |
| What integrates the spiking state? | [Native kernel](../flywirehead/neural/kernel.cpp) |
| How do I tell if my run matched? | [TR87 runner](../scripts/reproduce_tr87.py) and [release lock](../release-lock.json) |

## Limits

- The three runs were capped at 5/4/2 levels. No game was completed. These counts are not a leaderboard score, transfer result, or estimate of maximum performance.
- A baseline imitation model, a state-reset ablation, and a degree-preserving graph rewiring under the same fitting budget would test different explanations. None is supplied as decisive evidence for this checkpoint.
- This repository is an inference release. It does not claim to reproduce the historical training search or distribute the teacher trajectories.
