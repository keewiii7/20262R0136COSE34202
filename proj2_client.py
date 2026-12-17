#!/usr/bin/env python3
"""Proj2 student skeleton: one program, one student account.

    python -m pip install requests
    python proj2_client.py --student-id YOUR_STUDENT_ID --password YOUR_PASSWORD
    python proj2_client.py --student-id YOUR_STUDENT_ID --password YOUR_PASSWORD --week 2

The password is not stored in this file: pass --password or set PROJ2_PASSWORD.
Week 1 is the default. Week 2 opens on 23 October 2026, 00:00 KST.
To test both networks, run the same file in two terminals, one per week.

Edit only the Algorithm class. Each teammate runs their own copy on their own
computer, and teammates may use different algorithms. All teammates must keep
running their programs until the 1,000-round attempt finishes.

For each round, the client calls choose_bid(observation), submits your bid,
waits for all teammates, then calls on_result(result) with your feedback.
The same Algorithm object is reused: store values on self to remember them
between rounds. Login, requests, waiting and retries are handled for you.
"""
import argparse
import os
import time

import requests


# ---------- Your work: edit the methods in this class ----------
class Algorithm:
    """Loss-driven bidding that learns the network from this player's own feedback.

    Decisions use only this player's own data, bids and results. Nothing about
    the team is used: not its size, its total data, or anyone else's bids.
    Targets are kept in units of this player's pace, its own initial data spread
    evenly over the 1,000 rounds, so the bid is target * pace, and a lossy round
    measures the level as delivered / pace.

    A steady network gets one target tracked just under the bandwidth, with
    steps that shrink once it settles and grow again if the loss share drifts. A deep
    drop (a measured level under half of that target) is checked with a cautious
    half-size bid, and three within four rounds mean the network swings between a
    low and a high level in runs. The _Swing model then keeps a belief over the
    state and how long it has lasted, learns run lengths online, and picks the bid
    with the best expected progress one round ahead. Each level's size is
    estimated by likelihood over a grid of scales from every round's evidence (the
    measured level of a lossy round, the "at least the bid" of a clean one), with
    a prior at the practice levels. The extra
    cost of a lossy round beyond the plain loss and penalty (rounding) is learned
    from this player's own penalties. The prior on run lengths weakens once runs
    end where it says they rarely do, and if the two levels stop looking apart
    the controller falls back to the steady mode. The swing model follows
    a teammate's v11 design; the starting values come from practice measurements.

    Note on the constants: the level quantiles (PL, PH) and the run-length prior
    are distribution shapes measured in our own practice attempts (how large each
    level is and how long runs tend to last). They carry no information about the
    order of the practice bandwidth sequence, and the sizes are re-estimated
    online. choose_bid and on_result are wrapped so that an unexpected error can
    never stop the client: the previous bid is repeated and the error is ignored.
    """

    ROUNDS = 1000           # rounds per attempt, from the specification
    START_TARGET = 0.96
    STEADY_UP, STEADY_DOWN = 0.0015, 0.004  # holds losses near 1 round in 4
    PATIENCE = 15           # clean rounds before the rise speeds up
    STEP_DECAY = 100        # steady rounds over which the step shrinks toward its floor
    STEP_FLOOR = 0.5
    LOSS_RATE = 0.27        # loss share the steady steps settle at: STEADY_UP / (UP + DOWN)
    DRIFT_MEMORY = 0.05
    DRIFT_LIMIT = 0.10      # a loss share this far from LOSS_RATE restarts the larger steps
    DEEP_LOSS = 0.8         # two such losses in a row reset the steady target
    DROP_RATIO = 0.5        # a measured level below this share of the target is a deep drop
    DROPS_TO_SWING = 3      # deep drops within DROP_WINDOW rounds that mean a swinging network
    DROP_WINDOW = 4
    CHECK_RATIO = 0.5       # cautious bid after a deep drop, as a share of the target
    REENTRY_BLOCK = 150     # rounds without the swing mode after leaving it
    START_EXTRA = 1.25      # extra cost of a lossy round in own units, before any is seen
    EXTRA_MEMORY = 0.02

    def __init__(self):
        self.pace = None
        self.steady = self.START_TARGET
        self.clean_streak = 0
        self.deep_losses = 0
        self.settled = 0
        self.drift = 0.0
        self.rounds_seen = 0
        self.deep_drops = []
        self.checking = False
        self.swing = None
        self.blocked_until = 0
        self.extra = self.START_EXTRA
        self.target = self.steady
        # A random phase for the fractional part of the bid.
        import random
        self.carry = random.random()
        self.last_bid = None

    def choose_bid(self, observation: dict) -> int:
        remaining = int(observation["player"]["remaining"])
        try:
            bid = int(self._choose_bid(observation))
        except Exception:
            # Never let an unexpected error stop the client: repeat the last bid.
            bid = self.last_bid if self.last_bid is not None else max(1, remaining // self.ROUNDS)
        bid = max(0, min(bid, remaining))
        self.last_bid = bid
        return bid

    def on_result(self, result: dict) -> None:
        try:
            self._on_result(result)
        except Exception:
            pass

    def _choose_bid(self, observation: dict) -> int:
        player = observation["player"]
        if self.pace is None:
            self.pace = (player["remaining"] + player["delivered"]) / self.ROUNDS
        if self.swing is not None:
            self.target = self.swing.choose(self.extra / self.pace)
        elif self.checking:
            self.target = self.CHECK_RATIO * self.steady
        else:
            self.target = self.steady
        # Carry the fraction forward so the average bid matches the target.
        wanted = self.target * self.pace + self.carry
        bid = max(1, int(wanted))
        self.carry = wanted - bid
        return min(bid, player["remaining"])

    def _on_result(self, result: dict) -> None:
        bid = result["bid"]
        if bid <= 0:
            return
        self.rounds_seen += 1
        clean = result["lost"] == 0
        sent = bid / self.pace                           # this round's bid in pace units
        level = None if clean else (result["delivered"] + 0.5) / self.pace
        if not clean:
            # Beyond 1.5 times our loss, the penalty also carries rounding; the
            # 1.25 accounts for our own rounding of a half unit on average.
            extra = result["penalty"] - 1.5 * result["lost"] + 1.25
            self.extra += self.EXTRA_MEMORY * (extra - self.extra)
        if self.swing is not None:
            self.swing.update(sent, level, 0.5 / self.pace)
            if self.swing.merged():
                self._leave_swing()
            return
        deep = level is not None and level < self.DROP_RATIO * self.steady
        if deep:
            self.deep_drops.append(self.rounds_seen)
        self.deep_drops = [r for r in self.deep_drops if self.rounds_seen - r < self.DROP_WINDOW]
        if len(self.deep_drops) >= self.DROPS_TO_SWING and self.rounds_seen >= self.blocked_until:
            self.swing = self._Swing(low_rounds=len(self.deep_drops))
            self.checking = False
            return
        if self.checking:
            # A cautious round only tells whether the drop lasted; the target stays.
            self.checking = deep
            return
        if deep:
            self.checking = True
            return
        self._on_steady_result(sent, level, clean)

    def _on_steady_result(self, sent, level, clean):
        # Once the target has settled, smaller steps keep it closer to the best level;
        # a loss share that wanders off means the network moves, so steps grow again.
        self.drift += self.DRIFT_MEMORY * ((0.0 if clean else 1.0) - self.LOSS_RATE - self.drift)
        if abs(self.drift) > self.DRIFT_LIMIT:
            self.settled = 0
        scale = max(self.STEP_FLOOR, 1 / (1 + self.settled / self.STEP_DECAY))
        self.settled += 1
        if clean:
            self.clean_streak += 1
            self.deep_losses = 0
            if self.clean_streak < self.PATIENCE:
                self.steady *= 1 + self.STEADY_UP * scale
            else:
                self.steady *= 1 + self.STEADY_UP * (self.clean_streak - self.PATIENCE + 1)
            return
        self.clean_streak = 0
        self.steady *= 1 - self.STEADY_DOWN * scale
        if level >= self.DEEP_LOSS * sent:
            self.deep_losses = 0
            return
        self.deep_losses += 1
        if self.deep_losses >= 2:
            self.steady = min(self.steady, level)
            self.settled = 0

    def _leave_swing(self):
        self.steady = self.swing.high_level()
        self.settled = 0
        self.swing = None
        self.deep_drops = []
        self.checking = False
        self.blocked_until = self.rounds_seen + self.REENTRY_BLOCK

    class _Swing:
        """Two-level run model in pace units (own data per round)."""

        K = 40                 # longest run age tracked separately
        PRIOR_WEIGHT = 30.0    # pseudo-observations behind the prior run-end chances
        MIN_PRIOR_WEIGHT = 3.0
        SURPRISE_RATE = 0.006  # background surprise per round from belief uncertainty
        SURPRISE_MARGIN = 2.0
        SURPRISE_HALF = 2.0    # excess surprise that halves the prior weight
        KERNEL = 0.05
        STEP, MAX_BID = 0.0125, 3.0
        SCALE_POINTS = 61      # grid of log scales for each level, SCALE_STEP apart
        SCALE_STEP = 0.03
        SCALE_PRIOR_SD = 0.15  # prior spread of the log scale around the practice levels
        SCALE_FORGET = 0.995   # per-observation forgetting of level evidence
        P_GRID = 51
        GAP_EXIT = 2.0         # leave when the high level is under this multiple of the low one
        # Measured practice levels in pace units, 40 quantiles for each state.
        PL = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.05, 0.06, 0.06, 0.07, 0.09, 0.09, 0.11,
              0.12, 0.12, 0.13, 0.14, 0.14, 0.15, 0.16, 0.16, 0.18, 0.18, 0.19, 0.21, 0.22,
              0.22, 0.23, 0.24, 0.25, 0.26, 0.27, 0.29, 0.29, 0.31, 0.34, 0.36, 0.4, 0.46]
        PH = [1.58, 1.62, 1.65, 1.67, 1.68, 1.7, 1.71, 1.72, 1.73, 1.74, 1.75, 1.76, 1.77,
              1.78, 1.79, 1.79, 1.8, 1.81, 1.82, 1.83, 1.83, 1.84, 1.85, 1.85, 1.86, 1.87,
              1.88, 1.9, 1.91, 1.92, 1.93, 1.94, 1.95, 1.97, 1.98, 1.99, 2.0, 2.02, 2.07, 2.11]

        def __init__(self, low_rounds):
            self.grid = [i * self.STEP for i in range(int(self.MAX_BID / self.STEP) + 1)]
            self.bel = {(0, low_rounds): 1.0}   # state 0 = LOW, 1 = HIGH, and rounds in it
            self.stay = [[0.0] * (self.K + 1) for _ in range(2)]
            self.switch = [[0.0] * (self.K + 1) for _ in range(2)]
            self.log_high = 0.0
            self.log_low = 0.0
            half_span = (self.SCALE_POINTS - 1) / 2
            self.scale_grid = [self.SCALE_STEP * (i - half_span) for i in range(self.SCALE_POINTS)]
            self.scale_prior = [-0.5 * (g / self.SCALE_PRIOR_SD) ** 2 for g in self.scale_grid]
            self.scale_loglik = [[0.0] * self.SCALE_POINTS for _ in range(2)]
            self.surprise = 0.0
            self.rounds = 0
            self.extra = None
            self._rebuild(0.0)

        # ---------- expected progress ----------
        def _rebuild(self, extra):
            # Recompute per-bid gains; extra is the rounding cost of a lossy round.
            import math
            self.extra = extra
            self.low = [v * math.exp(self.log_low) for v in self.PL]
            self.high = [v * math.exp(self.log_high) for v in self.PH]
            self.g_low = [self._gain(b, self.low) for b in self.grid]
            self.g_high = [self._gain(b, self.high) for b in self.grid]
            self.f_low = [self._below(self.low, b) for b in self.grid]
            self.f_high = [self._below(self.high, b) for b in self.grid]
            n = self.P_GRID - 1
            self.best = [max(j / n * h + (1 - j / n) * l for h, l in zip(self.g_high, self.g_low))
                         for j in range(self.P_GRID)]

        def _gain(self, b, levels):
            if b <= 0:
                return 0.0
            total = 0.0
            for v in levels:
                total += b if v >= b else 2.5 * v - 1.5 * b - self.extra
            return total / len(levels)

        @staticmethod
        def _below(levels, b):
            return sum(1 for v in levels if v < b) / len(levels)

        def _best_gain(self, p):
            # Best expected one-round gain when P(HIGH) = p, interpolated.
            if p <= 0:
                return self.best[0]
            if p >= 1:
                return self.best[-1]
            x = p * (self.P_GRID - 1)
            i = int(x)
            f = x - i
            return self.best[i] * (1 - f) + self.best[i + 1] * f

        # ---------- run lengths ----------
        @staticmethod
        def _prior_end(k):
            return {1: 0.02, 2: 0.02, 3: 2 / 7, 4: 0.2, 5: 0.25, 6: 1 / 3, 7: 0.5}.get(k, 0.98)

        def _prior_weight(self):
            # Runs that end where the prior says they almost never do weaken the prior,
            # beyond the small amount that belief uncertainty adds in every network.
            excess = self.surprise - self.SURPRISE_RATE * self.rounds - self.SURPRISE_MARGIN
            weight = self.PRIOR_WEIGHT * 0.5 ** (max(0.0, excess) / self.SURPRISE_HALF)
            return max(self.MIN_PRIOR_WEIGHT, weight)

        def _end_chance(self, s, k):
            k = min(k, self.K)
            weight = self._prior_weight()
            prior = weight * self._prior_end(k)
            return (self.switch[s][k] + prior) / (self.switch[s][k] + self.stay[s][k] + weight)

        def _predict(self):
            nxt = {}
            for (s, k), p in self.bel.items():
                end = self._end_chance(s, k)
                if end < 1:
                    key = (s, min(self.K, k + 1))
                    nxt[key] = nxt.get(key, 0.0) + p * (1 - end)
                if end > 0:
                    key = (1 - s, 1)
                    nxt[key] = nxt.get(key, 0.0) + p * end
            return nxt

        def _likelihood(self, levels, sent, level, half):
            import math
            if level is None:
                return max(1e-4, sum(1 for v in levels if v >= sent - half) / len(levels))
            dens = sum(math.exp(-0.5 * ((level - v) / self.KERNEL) ** 2) for v in levels) / len(levels)
            return max(1e-6, dens)

        # ---------- interface ----------
        def choose(self, extra):
            """Bid in pace units: gain now plus the best gain next round given what it reveals."""
            if extra != self.extra:
                self._rebuild(extra)
            ahead = self._predict()
            p_low = p_high = next_high_if_low = next_high_if_high = 0.0
            for (s, k), p in ahead.items():
                end = self._end_chance(s, k)
                if s == 0:
                    p_low += p
                    next_high_if_low += p * end
                else:
                    p_high += p
                    next_high_if_high += p * (1 - end)
            total = (p_low + p_high) or 1.0
            p_low /= total
            p_high /= total
            next_high_if_low /= total
            next_high_if_high /= total
            then_low = self._best_gain(next_high_if_low / p_low) if p_low > 1e-12 else 0.0
            then_high = self._best_gain(next_high_if_high / p_high) if p_high > 1e-12 else 0.0
            best_i, best_v = 0, None
            for i in range(len(self.grid)):
                lost_low, lost_high = self.f_low[i], self.f_high[i]
                clean = p_low * (1 - lost_low) + p_high * (1 - lost_high)
                v = (p_high * self.g_high[i] + p_low * self.g_low[i]
                     + p_low * lost_low * then_low + p_high * lost_high * then_high)
                if clean > 1e-12:
                    v += clean * self._best_gain(((1 - lost_low) * next_high_if_low
                                                  + (1 - lost_high) * next_high_if_high) / clean)
                if best_v is None or v > best_v:
                    best_i, best_v = i, v
            return self.grid[best_i]

        def update(self, sent, level, half):
            """Record one round: the bid and, after a loss, the measured level (pace units)."""
            self.rounds += 1
            prior = self._predict()
            like = (self._likelihood(self.low, sent, level, half),
                    self._likelihood(self.high, sent, level, half))
            # Learn run-end chances from how this round fits each belief state.
            terms = []
            for (s, k), p in self.bel.items():
                end = self._end_chance(s, k)
                terms.append((s, min(k, self.K), p * (1 - end) * like[s], p * end * like[1 - s]))
            z = sum(a + c for _, _, a, c in terms) or 1.0
            for s, k, a, c in terms:
                self.stay[s][k] += a / z
                self.switch[s][k] += c / z
                end = self._prior_end(k)
                if end >= 0.9:
                    self.surprise += a / z
                elif end <= 0.05:
                    self.surprise += c / z
            # Re-estimate each level's scale from all evidence so far: the measured level
            # of a lossy round and the "at least the bid" of a clean one, each weighted by
            # how likely this round was in that state.
            w_high = sum(p * like[1] for (s, _), p in prior.items() if s == 1)
            w_low = sum(p * like[0] for (s, _), p in prior.items() if s == 0)
            z = (w_high + w_low) or 1.0
            for state, weight, base in ((0, w_low / z, self.PL), (1, w_high / z, self.PH)):
                if weight < 1e-3:
                    continue
                table = self.scale_loglik[state]
                for j, g in enumerate(self.scale_grid):
                    table[j] = table[j] * self.SCALE_FORGET + weight * self._scale_loglik(base, g, sent, level, half)
            self.log_low = max(-1.5, min(1.5, self._scale_estimate(0)))
            self.log_high = max(-1.0, min(1.0, self._scale_estimate(1)))
            post = {key: p * like[key[0]] for key, p in prior.items()}
            z = sum(post.values()) or 1.0
            self.bel = {key: v / z for key, v in post.items() if v / z > 1e-6} or {(1, 1): 1.0}
            self._rebuild(self.extra)

        def _scale_loglik(self, base, log_scale, sent, level, half):
            # Log-likelihood of one round's observation for a level with this log scale.
            import math
            scale = math.exp(log_scale)
            if level is None:
                at_least = (sent - half) / scale
                return math.log(max(1e-3, sum(1 for q in base if q >= at_least) / len(base)))
            dens = sum(math.exp(-0.5 * ((level - q * scale) / self.KERNEL) ** 2) for q in base) / len(base)
            return math.log(max(1e-6, dens))

        def _scale_estimate(self, state):
            # Posterior mean of the log scale over the grid, with the prior on top.
            import math
            post = [ll + pr for ll, pr in zip(self.scale_loglik[state], self.scale_prior)]
            top = max(post)
            weights = [math.exp(v - top) for v in post]
            return sum(w * g for w, g in zip(weights, self.scale_grid)) / sum(weights)

        def merged(self):
            low, high = sum(self.low) / len(self.low), sum(self.high) / len(self.high)
            return high < self.GAP_EXIT * max(low, 0.05)

        def high_level(self):
            return sorted(self.high)[len(self.high) // 4]


# ---------- HTTP client: course skeleton (only the password handling differs) ----------
# You can implement your controller using only the class above.
# This section logs in, submits one bid per round and retrieves your feedback.
# When remaining reaches 0, it skips choose_bid() and submits 0 automatically;
# keep the program running so your team can complete all 1,000 rounds.
def run(base, student_id, password, poll_seconds=0.1, week=1):
    url = base.rstrip("/")
    if not url.endswith("/proj2"):
        url += "/proj2"
    with requests.Session() as http:
        def request(method, path, **kwargs):
            # Select the week on every request; two programs can use the same ID.
            kwargs["params"] = {**kwargs.get("params", {}), "week": week}
            # If a response is lost, retry the exact same request safely.
            while True:
                try:
                    response = http.request(method, url + path, timeout=(3, 10), **kwargs)
                    if response.status_code >= 500:
                        response.raise_for_status()
                    if not response.ok:
                        raise RuntimeError(response.json().get("error", "Request failed."))
                    return response.json()
                except (requests.Timeout, requests.ConnectionError, requests.HTTPError):
                    print(f"[{student_id}] Connection interrupted; retrying.")
                    time.sleep(1)

        request("POST", "/login", json={"student_id": student_id, "password": password})
        state = request("GET", "/api/me")
        if not state["player"]:
            raise RuntimeError("Your student ID has not been assigned to a team.")
        run_id = request("POST", "/api/ready", json={"run_id": state["run_id"]})["run_id"]
        algorithm, seen_round = Algorithm(), 0
        print(f"[{student_id}] Week {week} connected. Waiting for every teammate's own program.")

        def feedback(result):
            nonlocal seen_round
            # Polling/retries can return the same result; process it only once.
            if result["round"] <= seen_round:
                return
            algorithm.on_result(result)
            seen_round = result["round"]
            print(f"[{student_id}] R{seen_round:04d} bid={result['bid']} delivered={result['delivered']} "
                  f"lost={result['lost']} penalty={result['penalty']} left={result['after']}")

        while True:
            state = request("GET", "/api/me", params={"after_round": seen_round})
            if state["run_id"] != run_id:
                raise RuntimeError("Your team prepared another attempt. Restart your program to join it.")
            for result in state["player"]["history"]:
                # Also recover any missed feedback when joining an active run.
                feedback(result)
            if state["phase"] == "aborted":
                raise RuntimeError(state["abort_reason"] + " Restart all teammates' programs to retry.")
            if state["phase"] == "finished":
                print(f"[{student_id}] Week {week} completed. Team standing:", state.get("standing"))
                return state["grade"]
            player = state["player"]
            amount = player["bid"]  # Resume a request already accepted by the server.
            if amount is None:
                amount = 0 if player["remaining"] == 0 else algorithm.choose_bid(state)
            if type(amount) is not int or not 0 <= amount <= player["remaining"]:
                raise ValueError("choose_bid must return an integer from 0 to your remaining data.")
            receipt = request("POST", "/api/bid", json={"run_id": run_id, "round": state["round"], "bid": amount})
            while receipt["status"] == "waiting":
                # Your bid is accepted; wait until every teammate has submitted.
                time.sleep(poll_seconds)
                receipt = request("GET", "/api/result", params={"run_id": run_id, "round": state["round"]})
            feedback(receipt["result"])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--student-id", required=True, help="Your own student ID.")
    parser.add_argument("--base-url", default="http://www.toysugang.korea.ac.kr")
    parser.add_argument("--week", type=int, choices=[1, 2], default=1, help="Network to use (default: 1).")
    parser.add_argument("--password", default=os.environ.get("PROJ2_PASSWORD"),
                        help="Account password, or set PROJ2_PASSWORD. It is not stored in this repository.")
    args = parser.parse_args()
    if not args.password:
        parser.error("--password is required (or set PROJ2_PASSWORD).")
    try:
        run(args.base_url, args.student_id, args.password, week=args.week)
    except KeyboardInterrupt:
        print("Client stopped. Missing requests for 60 seconds will stop your team's attempt.")
    except (RuntimeError, ValueError, requests.RequestException) as exc:
        parser.exit(1, str(exc) + "\n")


if __name__ == "__main__":
    main()
