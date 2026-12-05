# ARC-Fly 🪰

Can a policy fitted into a fruit fly’s wiring play ARC-AGI-3 from pixels? I tried it with a recurrent spiking model of the [MaleCNS connectome](https://male-cns.janelia.org/).

**[Watch the 79-second demo and read the original thread](https://x.com/pauloabelha/status/2105741839089139847)**

One frozen checkpoint cleared **11 levels across three fitted public games**: AR25 (5/8), FT09 (4/6), and TR87 (2/6). The runs stopped at those level caps; none completed a game. The video shows three FT09 levels from an earlier checkpoint; its body animation is illustrative.

An engineered projection turns each game frame into input currents. The recurrent spiking network carries state from move to move, and a fixed decoder maps its outputs to game actions. Fitting happened offline, using demonstrations and additional generated examples. No LLM chooses the next move during play.

This tests whether a fitted circuit can execute the policy. It doesn’t show that the native wiring is better than a rewired control, that the controller transfers to unfamiliar games, or that it earns an official ARC-AGI-3 score.

This is the project and demo page. It doesn’t yet include a runnable release.

[ARC-AGI-3](https://arcprize.org/arc-agi/3) · [MaleCNS paper](https://doi.org/10.1016/j.cell.2026.08.015) · [VisHarness, source of the starting demonstrations](https://ming-zch.github.io/visharness/)
