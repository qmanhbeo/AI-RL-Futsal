# Stamina as a sprint reserve (31 December 2026)

The default stamina model since commit `80b075f` (`stamina_model="reserve"`). The earlier pace model
of commit `c7cfb69` is still available as `stamina_model="pace"` (`--stamina-model pace`); its
fixed-behaviour numbers below match [STAMINA_PILOTS.md](STAMINA_PILOTS.md) exactly.

## Why change

The pace model fixed the old late-match collapse, but in trained pilots about four in ten
player-seconds were spent nearly empty. Its recovery did not depend on how a player recovered, and
an empty player at full input sat exactly at break-even, so running on empty was a stable place to
live rather than a state to climb out of.

## The model, and where each part comes from

1. **Critical speed.** Endurance exercise has a threshold, critical power or, for running, critical
   speed, below which effort is sustainable; effort above it spends a fixed reserve, W′ (D′ in
   metres for running). Here critical speed is 60% of top speed and the reserve is 24 m run above it.
   Sources: the critical power concept and W′ balance,
   [Skiba et al. 2012](https://pubmed.ncbi.nlm.nih.gov/22382171/).
2. **Recovery depends on how far below the threshold a player is.** In the differential W′ balance
   model the reserve refills exponentially with time constant W′ / (CP − P): standing refills
   quickest, cruising near critical speed hardly at all. Here τ / (1 − effort / critical speed).
   Source: Skiba's differential model as written in
   [Weigend et al. 2022](https://arxiv.org/pdf/2108.04510).
3. **Two parts.** Recovery after hard exercise is bi-exponential: a fast part (about 36% of W′,
   τ about 15 s at low intensity, the phosphocreatine-like part) and a slow part (τ several
   minutes). Depletion is shared in proportion to what is left in each.
   Source: [Chorley et al. 2023](https://hira.hope.ac.uk/4141/1/European%20Journal%20of%20Sport%20Science%20-%202023%20-%20Chorley%20-%20A%20dynamic%20model%20of%20the%20bi%E2%80%90exponential%20reconstitution%20and%20expenditure.pdf);
   PCr-paced recovery of sprint power, [Bogdanis et al. 1995](https://pubmed.ncbi.nlm.nih.gov/7714837/);
   repeated-sprint fatigue, [Girard et al. 2011](https://pubmed.ncbi.nlm.nih.gov/21780851/).
   Here the fast part is 40% with τ 5 s standing and the slow part 60% with τ 25 s standing.
4. **Accelerating costs extra.** Speeding up costs like running uphill (equivalent slope), which is
   how metabolic power is estimated in football. Here a gain in kinetic energy is charged so that
   a standing start to top speed spends 10% of a full reserve; slowing down costs nothing beyond the
   running itself. Using kinetic energy rather than raw acceleration keeps changes of direction at
   constant speed, which come mostly from exploration noise, free.
   Source: di Prampero et al. 2005 and [Osgnach et al. 2010](https://pubmed.ncbi.nlm.nih.gov/20010116/).
5. **What an empty reserve does.** In Morton's 3-parameter model the highest power available falls
   in a straight line as W′ is spent. Here top speed and acceleration fall in a straight line with
   the reserve, to 50% of the fresh values when empty. That is below critical speed, so an empty
   player recovers slowly even when running flat out, and running on empty is no longer a stable place.
   Source: [Morton 1996](https://pubmed.ncbi.nlm.nih.gov/8854981/).

**Compressed time.** A match lasts two minutes instead of 40 and has no substitutes, so the time
constants run faster than in people: the fast part about 3 times faster than Chorley's cyclists,
the slow part about 20 times. Overdoing it costs about a minute, not the rest of the match.
The speeds and critical speed are scaled to the simulator's 5.4 m/s top speed.

**Observations.** Every player sees its own reserve, team-mates' and rivals' (51 numbers as before)
and, new, how full the slow part of its own reserve is (52). Rivals' reserves stay visible: a tired
opponent is easy to read on a real pitch, and it lets "run at the tired defender" emerge.

## Fixed behaviours (no training), 40 matches of 120 s, seeds 7000-7039

| Model | Behaviour | Speed by quarter, m/s | Kicks/s by quarter | Mean stamina by quarter | Under 5% |
| --- | --- | --- | --- | --- | --- |
| pace | chase | 4.08, 3.95, 3.95, 3.96 | 0.24, 0.19, 0.20, 0.19 | 0.18, 0.00, 0.00, 0.00 | 68%, 99%, 99%, 99% |
| pace | pacer | 3.37, 3.22, 3.20, 3.22 | 0.24, 0.20, 0.20, 0.18 | 0.70, 0.51, 0.56, 0.55 | 5%, 13%, 12%, 12% |
| reserve | chase | 3.52, 2.94, 2.80, 2.84 | 0.27, 0.26, 0.32, 0.34 | 0.39, 0.19, 0.18, 0.18 | 0% |
| reserve | pacer | 3.00, 2.57, 2.55, 2.53 | 0.21, 0.17, 0.16, 0.16 | 0.63, 0.46, 0.47, 0.47 | 0% |

Fixed behaviours never ease off on purpose, so they spend the fresh start in the first quarter and
then settle; nobody sits empty. Whether trained players learn to pace is what the pilots measure.
