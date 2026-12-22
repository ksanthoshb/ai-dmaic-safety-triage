# Golden Set Labeling Rubric (v1.0)

**Purpose:** these are the operational definitions a human labeler uses to assign one **Severity
Tier** and one **Primary Hazard Category** to each NHTSA complaint narrative in
`data/processed/labeling_queue.jsonl`. The result, `evals/golden_set.jsonl`, is the ground truth
that every triage method (rules baseline, hybrid LLM pipeline) is scored against.

> **Human-labeled ONLY.** No model, script or rule may write, pre-fill or suggest labels in
> `evals/golden_set.jsonl` or `evals/msa_relabel.jsonl`. `src/label_tool.py` refuses to write
> those files unless it runs in an interactive console.

---

## 1. How to label (process)

1. Run `python src/label_tool.py` from an activated `.venv`. The tool resumes where you left off.
2. Read the **whole narrative (CDESCR)** first. Then check COMPONENTS and FLAGS.
   - The structured flags (CRASH, FIRE, INJURED, DEATHS) are what the consumer ticked on the form.
     They are evidence, not the answer.
   - Label what the **narrative describes actually happened or is happening** to this vehicle.
3. Press one **severity** key (`1`-`4`), then one **category** key (`f c p e s o`). Then type an
   optional note and press Enter.
   - Add a note whenever you used a tie-breaker (section 5) or the text is ambiguous.
4. Label in one sitting when you can. If not, do batches of 50 or fewer with breaks, to limit fatigue drift.
5. Don't look up the vehicle's recalls while labeling. Judge only the narrative and flags shown.
6. `hidden_hazard` is **derived automatically**. Don't try to set it:
   `hidden_hazard = severity in {P1_CRITICAL, P2_HIGH} AND CRASH != Y AND FIRE != Y AND INJURED == 0 AND DEATHS == 0`.

---

## 2. Severity Tiers

Decide from the **most severe event the narrative describes**, not from the typical or average
experience.

### P1_CRITICAL (key `1`)
An event that **happened** and is one of the following:

| Trigger | Counts as P1 | Does NOT by itself count as P1 |
|---|---|---|
| Crash | Any collision, including low speed and parking-lot impacts, caused or worsened by the defect | A crash the narrative clearly blames on something unrelated (another driver, weather) with no defect alleged → label the defect described, usually P3/P4 |
| Fire / smoke / thermal event | Visible flames, smoke from the vehicle, a melted or charred part found after a heat event, a battery thermal event | Only a burning *smell*, with no smoke or damage → P2 |
| Injury or death | Any person hurt or killed in an event involving the vehicle | |
| Loss of motive power **while driving** | Engine/propulsion shuts off, stalls, or drops into a no-propulsion/limp mode while moving in traffic, on a road or at speed | Stall while stationary or idling, or failure to start → P2 or P3 |
| Loss of brakes **while driving** | Pedal to the floor, brakes did not stop the vehicle, unintended full braking at speed | Longer stopping, noise, a soft pedal that still stops → P2 |
| Loss of steering / vehicle control **while driving** | Steering locked or went out, sudden heavy steering at speed, violent oscillation the driver can't control ("death wobble") | Mild pull, play, or vibration → P2 or P3 |
| Imminent fire / rollaway hazard | Vehicle rolled away in Park or Neutral, a park-outside-type warning, a fuel leak onto hot parts with smoke | A shift-to-park warning message only → P2 |

### P2_HIGH (key `2`)
A **safety-relevant defect without an active loss-of-control event yet**. For example:
- intermittent or degraded brakes or steering: soft or spongy pedal, ABS/ESC fault while
  braking, heavy steering at low speed, a clunk in a steering or suspension joint
- a fuel leak, or a strong fuel odor in or around the cabin
- an airbag/SRS warning light, an airbag that did not deploy in a crash, seat belt failure,
  a child-seat anchor defect
- an electrical short, sparks, or a melting or burning smell without smoke
- a stall at low speed or while stopped, a stall with a successful restart, or
  repeated no-start that leaves the vehicle stranded and needing a tow
- a false or phantom automatic emergency braking (AEB) event that did not cause a crash,
  or loss of the rearview camera while reversing near people
- a moonroof or glass panel that cracked or detached, or a tailgate or hood that opened
  while driving

### P3_MODERATE (key `3`)
A **functional or drivability defect without a clear, immediate safety hazard**. For example:
- transmission shudder, harsh or delayed shifts, gear hunting (without power loss in traffic)
- a check-engine light, misfire, or rough idle with no stall
- a battery that drains while parked, or no-start at home with no stranding risk
- an infotainment, radio, screen, camera or software glitch while parked (no reversing hazard)
- a door, window, HVAC, water leak or sensor nuisance fault

### P4_LOW (key `4`)
- a cosmetic issue (paint, trim), comfort or noise only, or routine wear
- a dealer, warranty, parts-availability or customer-service dispute with no defect described
- **insufficient text**: the narrative is blank, unreadable, or too vague to identify a defect

---

## 3. Primary Hazard Categories

Pick the **one** category that best explains *why* the event matters for safety. If several
apply, use the category of the **highest-severity mechanism** in the narrative.

| Key | Category | Typical evidence |
|---|---|---|
| `f` | **F**: Fire / Thermal / Fuel | flames, smoke, melting, burning smell, overheating wiring, fuel leak or odor, HV battery thermal event |
| `c` | **C**: Loss of Control / Brakes / Steering / Suspension | brake failure or degradation, steering lock or loss, death wobble, ball joint or control arm, ESC/ABS, rollaway |
| `p` | **P**: Powertrain / Stall / Loss of Motive Power | engine stall or shutoff, limp mode, loss of propulsion, transmission, driveshaft, fuel pump stall (no leak) |
| `e` | **E**: Electrical / Software / ADAS / Lighting | 12 V battery and BCM, infotainment, camera display, AEB/ACC/lane-keep behavior, lighting, sensors, software |
| `s` | **S**: Structural / Airbag / Restraint / Visibility | airbags, seat belts, frame, body, glass, moonroof, wipers, defroster, mirrors, tailgate |
| `o` | **O**: Other / Non-Safety | cosmetic, service dispute, insufficient text, or none of the above |

---

## 4. Boundary rules (deterministic, apply in order)

1. **Happened, not hypothetical.** Text like "this could cause a crash" or "I'm afraid it will
   catch fire" does not make an event P1. Label the defect that actually occurred.
2. **Moving vs stationary.** Loss of power, brakes or steering is **P1 only while the vehicle is
   moving** (in traffic, on a road, at speed). The same failure while parked, idling or
   starting is P2 (stranded or stalled) or P3 (nuisance).
3. **Flags vs narrative.** If a structured flag is Y or above zero but the narrative clearly
   contradicts it (for example "FIRE: Y" with text about a radio fault and no heat event),
   label from the narrative and add the note `flag contradicts narrative`. If the narrative
   supports the flag, or doesn't mention it, trust the flag.
4. **Recurrence doesn't escalate on its own.** A P3 defect that happened ten times is still P3,
   unless one of those times meets a P1 or P2 trigger.
5. **Smell vs smoke.** A burning or melting smell alone is P2 (F). Visible smoke or charring is P1 (F).
6. **Warning lights.** An airbag/SRS, brake or steering warning light alone is P2 (S or C). A
   check-engine or other powertrain warning light alone is P3 (P).
7. **ADAS events.** Phantom AEB braking hard at speed, with near-collision or loss of control
   described, is P1 (E). A false alert or mild unwanted braking is P2 (E). A disabled or
   unavailable ADAS feature with no event is P3 (E).
8. **Multiple complaints in one narrative.** Label the most severe event. Choose the category of
   that event, not the most frequently mentioned problem.

---

## 5. Edge-case tie-breakers

> **Asymmetric risk rule:** missing a true hazard (false negative) costs more than sending an
> extra record to review (false positive). **When you are truly in doubt between two
> adjacent safety tiers, choose the higher tier** and add the note `tie-break: up`.

- **TB-1: Adjacent safety tiers (P1 vs P2, P2 vs P3).** If the narrative supports both
  readings, for example "the engine shut off while I was pulling out of the driveway" (moving,
  but barely), pick the higher tier (P1) and note `tie-break: up`. Don't apply this between
  P3 and P4. That boundary is not safety-relevant, so pick the better fit.
- **TB-2: Category ties.** When two mechanisms are equally severe (a fuel pump failure that
  both stalls the engine at speed AND leaks fuel), pick the category whose hazard is harder to
  recover from, in this order: **F > C > P > S > E > O**. Note the second category.
- **TB-3: Vague but alarming text.** If the narrative says something like "almost caused a
  crash" or "nearly got hit" but describes no mechanism, label at least P2 and choose the
  category from COMPONENTS. If it also describes a P1 trigger (for example "lost power on the
  interstate and nearly got hit"), it is P1.

---

## 6. MSA (intra-rater repeatability) protocol

- `python src/label_tool.py --msa` re-presents 40 of the 200 items (drawn proportionally across
  strata, seed 4242) in a new order. ODINO and your earlier labels are hidden.
- Run it **at least 48 hours after** you finish the 200-item Golden Set, without re-reading
  your earlier labels or notes.
- `python src/msa_calc.py` reports exact agreement, Cohen's kappa, quadratic weighted kappa,
  binary P1/P2 vs P3/P4 kappa, and category kappa.
  - **Gate:** severity kappa ≥ 0.75 **and** binary critical kappa ≥ 0.75. A kappa of 0.85 or
    more is strong.
  - If the gate fails, revise this rubric from the disagreement list, bump its version, and
    re-label.

## 7. Record schema (written by `label_tool.py`)

`odino, vehicle, severity, category, category_name, hidden_hazard, crash, fire, injured, deaths,
note, labeler, labeled_at_utc, rubric_version, source` (MSA records also carry `msa_id`).
