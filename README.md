# 20262R0136COSE34202

COSE342 Computer Networks (Korea University, Fall 2026) — **Project 2: Congestion Control**
고려대학교 컴퓨터네트워크(COSE342) 프로젝트 2 제출 코드입니다.

## What the project is

The course ran a bidding-game network simulator. Five teammates each run their own
client against one shared link whose bandwidth is hidden and changes over time.
Every round each client bids how much data to send, using only its own feedback
(delivered, lost, penalty). Over-bidding is penalised at 1.5x the lost amount, so the
controller has to probe the link carefully, much like TCP congestion control.
Week 1 is a steady link with small variations; Week 2 swings between a low and a high
level in short runs.

## Files

| File | Content |
|---|---|
| `proj2_client.py` | The submitted client. Only the `Algorithm` class is my work; the HTTP and synchronisation code is the course skeleton, unchanged except that the login password is no longer hard-coded. |

## Running

```bash
python -m pip install requests
python proj2_client.py --student-id <ID> --password <password>          # Week 1
python proj2_client.py --student-id <ID> --password <password> --week 2 # Week 2
```

`PROJ2_PASSWORD` can be set instead of `--password`. No credentials or student IDs are
stored in this repository.

## Algorithm in brief

- **Own units.** Every target is expressed in units of the player's own *pace*
  (initial data / 1,000 rounds), so the same code works for any data allocation and
  uses nothing about the team.
- **Steady network (Week 1).** A multiplicative increase/decrease loop on the bid
  target, tuned so that losses settle near one round in four, which is the newsvendor
  optimum under a 1.5x penalty. Steps shrink once the target settles and grow again
  when the observed loss share drifts.
- **Swinging network (Week 2).** Repeated deep drops switch the controller to a
  two-state run model. A Bayesian belief over (state, run age) is updated each round
  from the player's own result; run-length hazards and the two bandwidth levels are
  learned online, starting from a prior measured in practice. The bid maximises the
  expected progress one round ahead, including the information the outcome will
  reveal about the state. If the two levels merge, the controller returns to the
  steady mode.
- **Robustness.** Every bid is an `int` clamped to `[0, remaining]`; an unexpected
  error repeats the previous bid instead of stopping the client.

## Rules followed

Decisions depend only on this player's own bids and feedback. No team size, teammate
bids or pre-agreed sending schedules are used.
