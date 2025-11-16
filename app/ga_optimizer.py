# ga_optimizer.py
# Final GA optimizer with exponential lunch distance penalty and multi-CSP seed support
# Includes idle-aware penalties, faculty constraints, compactness rewards

import random
import math
from copy import deepcopy
from typing import List, Tuple, Dict
import pandas as pd

random.seed(0)

# ----------------- Utilities -----------------

def flatten_slot(day: int, slot: int, slots_per_day: int) -> int:
    return day * slots_per_day + slot

def unflatten_slot(flat: int, slots_per_day: int) -> Tuple[int, int]:
    return divmod(int(flat), slots_per_day)


# ----------------- Prepare resources -----------------

def prepare_allowed_resources(sessions: List[dict], rooms: List[dict], all_faculty: List[str]):
    """
    Build per-session allowed rooms (indices) and allowed faculties (indices).
    """
    allowed_rooms = []
    allowed_faculties = []
    fac_map = {f: i for i, f in enumerate(all_faculty)}

    for s in sessions:
        s_type = str(s.get("type", "")).strip().lower()
        s_dom = str(s.get("domain", "") or "").strip().lower()

        # rooms
        valid_rooms = []
        for r_idx, r in enumerate(rooms):
            r_type = str(r.get("type", "")).strip().lower()
            if r_type != s_type:
                continue
            if s_type == "p":  # practical requires domain match when provided
                r_dom = str(r.get("domain", "") or "").strip().lower()
                if r_dom and s_dom and r_dom != s_dom:
                    continue
            valid_rooms.append(r_idx)
        if not valid_rooms:
            raise ValueError(f"No valid room for session '{s.get('subject')}' (batch {s.get('batch')})")
        allowed_rooms.append(valid_rooms)

        # faculties
        facs = [fac_map[f] for f in s.get("faculties", []) if f in fac_map]
        if not facs:
            facs = list(range(len(all_faculty))) if all_faculty else [0]
        allowed_faculties.append(facs)

    return allowed_rooms, allowed_faculties


def compute_allowed_flat_slots_per_session_no_lunch(sessions: List[dict], ndays: int, slots_per_day: int):
    """
    For each session, compute allowed flattened start positions ensuring the session fits within a day.
    """
    allowed = []
    for s in sessions:
        dur = int(s.get("duration", 1))
        flats = []
        last_start = max(0, slots_per_day - dur)
        for d in range(ndays):
            for slot in range(0, last_start + 1):
                flats.append(flatten_slot(d, slot, slots_per_day))
        if not flats:
            flats = [flatten_slot(0, 0, slots_per_day)]
        allowed.append(flats)
    return allowed


# ----------------- Population initialization -----------------

def greedy_init_population(pop_size: int, sessions: List[dict], allowed_rooms: List[List[int]],
                           allowed_faculties: List[List[int]], allowed_flat_slots: List[List[int]]):
    pop = []
    for _ in range(pop_size):
        individual = []
        for i in range(len(sessions)):
            flat = random.choice(allowed_flat_slots[i])
            room = random.choice(allowed_rooms[i])
            fac = random.choice(allowed_faculties[i])
            individual.append((flat, room, fac))
        pop.append(individual)
    return pop


# ----------------- Fitness function (hard + soft) -----------------

def evaluate_fitness(
    individual: List[Tuple[int,int,int]],
    sessions: List[dict],
    rooms: List[dict],
    batches: List[str],
    working_days: List[str],
    slots_per_day: int,
    csp_lunch_map: Dict[Tuple[str,int], int],
    all_faculty: List[str],
    preferred_lunch_slots: List[int] = None,
    debug_mode: bool = False,

    # weights (tunable)
    idle_weight: float = 900.0,               # heavy weight for batch idle fraction penalty
    compact_bonus: float = 1000.0,              # reward for consecutive occupied slots
    compact_gap_penalty: float = 800.0,        # penalty for gaps within span
    faculty_idle_weight: float = 20.0,         # lower weight for faculty idle
    practical_batch_penalty: float = 10_000.0, # very strong soft penalty for >1 practical/day per batch
    slot_limit_penalty: float = 5_000.0,       # strong soft penalty for exceeding 6 total slots per day
    faculty_consecutive_penalty: float = 3_000.0,  # soft penalty for >2 consecutive faculty slots
    faculty_overload_penalty: float = 4_000.0,  # soft penalty for faculty >4 slots per day
    faculty_practical_penalty: float = 8_000.0,  # soft penalty for faculty >1 practical per day
    lunch_overlap_penalty: float = 15_000.0,   # very strong penalty for session overlapping with lunch
    lunch_distance_base: float = 500.0,        # NEW: base weight for exponential lunch penalty
    lunch_distance_exp: float = 3            # NEW: exponent for lunch distance penalty
):
    """
    Returns (penalty: float, feasible: bool).
    If feasible==False, the individual is rejected (hard violation).
    
    NEW: Exponential lunch distance penalty - heavily penalizes lunch times far from preferred slots.
    Example with exp=2.0, base=500:
      - 1 slot away: 1^2 * 500 = 500
      - 2 slots away: 2^2 * 500 = 2000
      - 3 slots away: 3^2 * 500 = 4500
    """

    n_sessions = len(sessions)
    if len(individual) != n_sessions:
        if debug_mode: print(f"REJECT: individual length {len(individual)} != {n_sessions}")
        return 1e12, False

    # occupancy sets to detect overlaps at subslot granularity
    occ = set()  # keys: (day, subslot, 'room', room_idx) etc.

    batch_day_subslots = {}   # (batch, day) -> set(subslots)
    batch_day_pracs = {}      # (batch, day) -> count of practical sessions
    batch_lunch_overlaps = {} # (batch, day) -> count of sessions overlapping lunch

    faculty_day_subslots = {} # (fac_idx, day) -> set(subslots)
    faculty_day_prac_count = {}

    # ----- HARD checks: per-session -----
    for i, gene in enumerate(individual):
        flat, room_idx, fac_idx = gene
        day, slot = unflatten_slot(flat, slots_per_day)
        dur = int(sessions[i].get("duration", 1))
        batch = sessions[i]["batch"]
        s_type = str(sessions[i].get("type", "l")).lower()

        # Defensive: session must fit within day
        if slot + dur > slots_per_day:
            if debug_mode: print(f"REJECT Session {i}: slot {slot} + dur {dur} > {slots_per_day}")
            return 1e12, False

        # Check lunch overlap for this batch/day (soft penalty tracked)
        lunch_slot = csp_lunch_map.get((batch, day))
        if lunch_slot is not None:
            session_slots = set(range(slot, slot + dur))
            if lunch_slot in session_slots:
                batch_lunch_overlaps[(batch, day)] = batch_lunch_overlaps.get((batch, day), 0) + 1

        # check per-subslot overlaps for room/faculty/batch
        for off in range(dur):
            sub = slot + off
            key_room = (day, sub, "room", int(room_idx))
            key_fac = (day, sub, "fac", int(fac_idx))
            key_batch = (day, sub, "batch", batch)
            if key_room in occ:
                if debug_mode: print(f"REJECT Session {i}: room {room_idx} overlap at day={day}, slot={sub}")
                return 1e12, False
            if key_fac in occ:
                if debug_mode: print(f"REJECT Session {i}: faculty {fac_idx} overlap at day={day}, slot={sub}")
                return 1e12, False
            if key_batch in occ:
                if debug_mode: print(f"REJECT Session {i}: batch {batch} overlap at day={day}, slot={sub}")
                return 1e12, False
            occ.add(key_room); occ.add(key_fac); occ.add(key_batch)

        # populate tracking maps
        batch_day_subslots.setdefault((batch, day), set()).update(range(slot, slot + dur))
        if s_type == "p":
            batch_day_pracs[(batch, day)] = batch_day_pracs.get((batch, day), 0) + 1

        faculty_day_subslots.setdefault((fac_idx, day), set()).update(range(slot, slot + dur))
        if s_type == "p":
            faculty_day_prac_count[(fac_idx, day)] = faculty_day_prac_count.get((fac_idx, day), 0) + 1

    # ----- Track faculty constraint violations (all SOFT) -----
    faculty_consecutive_violations = {}
    faculty_overload_violations = {}
    faculty_practical_violations = {}
    
    for (fac, day), used in faculty_day_subslots.items():
        # max 4 slots/day (SOFT)
        if len(used) > 4:
            faculty_overload_violations[(fac, day)] = len(used) - 4
        
        # max 2 consecutive (SOFT)
        seq = sorted(used)
        max_consecutive = 1
        run = 1
        for a, b in zip(seq, seq[1:]):
            if b == a + 1:
                run += 1
                max_consecutive = max(max_consecutive, run)
            else:
                run = 1
        if max_consecutive > 2:
            faculty_consecutive_violations[(fac, day)] = max_consecutive - 2
        
        # faculty practical per day <= 1 (SOFT)
        prac_count = faculty_day_prac_count.get((fac, day), 0)
        if prac_count > 1:
            faculty_practical_violations[(fac, day)] = prac_count - 1

    # ----- SOFT penalties -----
    penalty = 0.0

    # 1) VERY STRONG: Lunch overlap penalty (sessions overlapping with lunch slot)
    for (batch, day), overlap_count in batch_lunch_overlaps.items():
        penalty += lunch_overlap_penalty * overlap_count

    # 2) NEW: EXPONENTIAL lunch distance penalty from preferred slots
    if preferred_lunch_slots and csp_lunch_map:
        for (batch, day), lunch_slot in csp_lunch_map.items():
            # Find minimum distance to any preferred lunch slot
            min_distance = min(abs(lunch_slot - pref) for pref in preferred_lunch_slots)
            # Exponential penalty: distance^exp * base_weight
            if min_distance > 0:
                penalty += (min_distance ** lunch_distance_exp) * lunch_distance_base

    # 3) SOFT: batch day total teaching slots + lunch > 6
    for (batch, day), used in batch_day_subslots.items():
        lunch_slot = csp_lunch_map.get((batch, day))
        total = len(used) + (1 if lunch_slot is not None else 0)
        if total > 6:
            penalty += slot_limit_penalty * (total - 6)

    # 4) SOFT: faculty overload (>4 slots per day)
    for (fac, day), excess in faculty_overload_violations.items():
        penalty += faculty_overload_penalty * excess

    # 5) SOFT: faculty consecutive slots > 2
    for (fac, day), excess in faculty_consecutive_violations.items():
        penalty += faculty_consecutive_penalty * excess

    # 6) SOFT: faculty >1 practical per day
    for (fac, day), excess in faculty_practical_violations.items():
        penalty += faculty_practical_penalty * excess

    # 7) strong penalty for batch having >1 practical per day (soft-hard)
    for (batch, day), pc in batch_day_pracs.items():
        if pc > 1:
            penalty += practical_batch_penalty * (pc - 1)

    # 8) batch idle penalties (fair per day) + compactness
    for (batch, day), used_set in batch_day_subslots.items():
        used = sorted(used_set)
        if not used:
            continue
        first, last = used[0], used[-1]
        span = last - first + 1
        occupied = len(used)
        idle = span - occupied
        if span > 0:
            idle_fraction = idle / span
            # strong convex penalty on fraction to favor fairness
            penalty += (idle_fraction ** 2.5) * idle_weight

        # compactness: reward consecutive slots and penalize gaps inside span
        for s in range(first, last):
            if (s in used_set) and ((s + 1) in used_set):
                penalty -= compact_bonus
            else:
                penalty += compact_gap_penalty

    # 9) faculty idle (lower weight) to avoid forcing impossible schedules
    for (fac, day), used_set in faculty_day_subslots.items():
        seq = sorted(used_set)
        if not seq:
            continue
        first, last = seq[0], seq[-1]
        span = last - first + 1
        occupied = len(seq)
        idle = span - occupied
        if span > 0:
            penalty += (idle / span) * faculty_idle_weight

    return penalty, True


# ----------------- Genetic operators -----------------

def crossover(a: List[Tuple[int,int,int]], b: List[Tuple[int,int,int]]):
    n = len(a)
    if n <= 1:
        return deepcopy(a), deepcopy(b)
    pt = random.randint(1, n - 1)
    return a[:pt] + b[pt:], b[:pt] + a[pt:]


def mutate(
    ind,
    allowed_flat_slots,
    allowed_rooms,
    allowed_faculties,
    sessions,
    slots_per_day,
    mutation_rate=0.1,
    aggressive_prob=0.2,
    csp_lunch_map=None
):
    """
    Conflict-aware mutate: repairs with respect to the individual's other assignments.
    Returns a new individual.
    """
    new = deepcopy(ind)
    n = len(new)

    # helper to check whether a candidate assignment for session j conflicts with the
    # rest of the individual's assignments (excluding the old assignment for j).
    def is_conflict_for_gene(candidate_flat, candidate_room, candidate_fac, j, individual_local):
        day_c, slot_c = unflatten_slot(candidate_flat, slots_per_day)
        dur_c = int(sessions[j].get("duration", 1))
        batch_c = sessions[j]["batch"]

        # check collisions against other genes in this individual
        for k, (flat_k, room_k, fac_k) in enumerate(individual_local):
            if k == j:
                continue
            day_k, slot_k = unflatten_slot(flat_k, slots_per_day)
            dur_k = int(sessions[k].get("duration", 1))
            # only same day can collide in our discrete model
            if day_k != day_c:
                continue
            # check time overlap
            s1 = set(range(slot_c, slot_c + dur_c))
            s2 = set(range(slot_k, slot_k + dur_k))
            if s1 & s2:
                # room collision?
                if room_k == candidate_room:
                    return True
                # faculty collision?
                if fac_k == candidate_fac:
                    return True
                # batch collision?
                if sessions[k]["batch"] == batch_c:
                    return True
        # check day overflow
        if slot_c + dur_c > slots_per_day:
            return True
        return False

    for i in range(n):
        if random.random() >= mutation_rate:
            continue

        orig_flat, orig_room, orig_fac = new[i]

        # pick mutation type
        r = random.random()
        if r < (1 - aggressive_prob):
            # simple mutation: randomly pick one of slot/room/faculty
            r2 = random.random()
            if r2 < 0.33:
                # slot mutation
                candidates = allowed_flat_slots[i][:]
                random.shuffle(candidates)
                for cand_flat in candidates[:6]:
                    if not is_conflict_for_gene(cand_flat, orig_room, orig_fac, i, new):
                        new[i] = (cand_flat, orig_room, orig_fac)
                        break
            elif r2 < 0.66:
                # room mutation
                candidates = allowed_rooms[i][:]
                random.shuffle(candidates)
                for cand_room in candidates[:6]:
                    if not is_conflict_for_gene(orig_flat, cand_room, orig_fac, i, new):
                        new[i] = (orig_flat, cand_room, orig_fac)
                        break
            else:
                # faculty mutation
                candidates = allowed_faculties[i][:]
                random.shuffle(candidates)
                for cand_fac in candidates[:6]:
                    if not is_conflict_for_gene(orig_flat, orig_room, cand_fac, i, new):
                        new[i] = (orig_flat, orig_room, cand_fac)
                        break
        else:
            # aggressive: change all three – try to find a conflict-free triple
            flats = allowed_flat_slots[i][:]
            rooms = allowed_rooms[i][:]
            facs = allowed_faculties[i][:]
            random.shuffle(flats); random.shuffle(rooms); random.shuffle(facs)
            placed = False
            for cand_flat in flats[:4]:
                for cand_room in rooms[:4]:
                    for cand_fac in facs[:4]:
                        if not is_conflict_for_gene(cand_flat, cand_room, cand_fac, i, new):
                            new[i] = (cand_flat, cand_room, cand_fac)
                            placed = True
                            break
                    if placed:
                        break
                if placed:
                    break

    return new


# ----------------- GA main loop -----------------

def run_timetable_ga(
    sessions: List[dict],
    rooms: List[dict],
    batches: List[str],
    working_days: List[str],
    slots_per_day: int,
    slot_duration: float,
    all_faculty: List[str],
    preferred_lunch_slots: List[int] = None,
    pop_size: int = 120,
    generations: int = 200,
    mutation_rate: float = 0.1,
    seed_solution: List[Tuple[int,int,int]] = None,
    csp_lunch_map: Dict[Tuple[str,int], int] = None
):
    """
    Runs the GA and returns a pandas DataFrame and metadata.
    sessions, rooms, batches, working_days, slots_per_day, all_faculty are required.
    csp_lunch_map must be provided (lunch placements from CSP).
    preferred_lunch_slots used for exponential lunch distance penalty.
    """

    ndays = len(working_days)
    n_sessions = len(sessions)

    # prepare allowed resources
    allowed_rooms, allowed_faculties = prepare_allowed_resources(sessions, rooms, all_faculty)
    allowed_flat_slots = compute_allowed_flat_slots_per_session_no_lunch(sessions, ndays, slots_per_day)

    # initialize population
    pop = greedy_init_population(pop_size, sessions, allowed_rooms, allowed_faculties, allowed_flat_slots)

    # seed (CSP) if provided
    if seed_solution and len(seed_solution) == n_sessions:
        pop[0] = seed_solution
        
        # Test seed solution
        seed_f, seed_ok = evaluate_fitness(
            seed_solution, sessions, rooms, batches, 
            working_days, slots_per_day, csp_lunch_map or {}, all_faculty,
            preferred_lunch_slots, debug_mode=True
        )
        print(f"Seed solution feasible: {seed_ok}, fitness: {seed_f:.2f}")
        if not seed_ok:
            print("WARNING: CSP seed solution is rejected by GA fitness!")

    best_ind = None
    best_f = float("inf")
    diagnostics = {"generations_ran": 0, "rejects_per_gen": [], "best_history": []}

    for gen in range(generations):
        scored = []
        rejected = 0

        for ind in pop:
            f, ok = evaluate_fitness(
                ind, sessions, rooms, batches, working_days, slots_per_day,
                csp_lunch_map or {}, all_faculty, preferred_lunch_slots
            )
            if not ok:
                rejected += 1
                continue
            scored.append((f, ind))

        valid_count = len(scored)
        current_best = scored[0][0] if valid_count > 0 else None

        print(
            f"GEN {gen+1:03d} | "
            f"VALID: {valid_count:03d} | "
            f"REJECTED: {rejected:03d} | "
            f"BEST GEN: {current_best} | "
            f"BEST OVERALL: {best_f}"
        )

        diagnostics["rejects_per_gen"].append(rejected)

        if not scored:
            # population collapsed; reinitialize half
            pop = greedy_init_population(max(1, pop_size//2), sessions, allowed_rooms, 
                                        allowed_faculties, allowed_flat_slots) + pop[:max(0, pop_size//2)]
            continue

        scored.sort(key=lambda x: x[0])
        if scored[0][0] < best_f:
            best_f = scored[0][0]
            best_ind = deepcopy(scored[0][1])

        diagnostics["best_history"].append(best_f)

        # selection: take top fraction as parents
        num_elites = max(1, len(scored)//10)
        elites = [deepcopy(x[1]) for x in scored[:num_elites]]

        # create next generation
        new_pop = elites[:]
        while len(new_pop) < pop_size:
            # tournament selection among scored
            p1 = random.choice(scored)[1]
            p2 = random.choice(scored)[1]
            c1, c2 = crossover(p1, p2)
            # apply mutate
            c1 = mutate(c1, allowed_flat_slots, allowed_rooms, allowed_faculties, 
                       sessions, slots_per_day, mutation_rate, csp_lunch_map=csp_lunch_map)
            c2 = mutate(c2, allowed_flat_slots, allowed_rooms, allowed_faculties, 
                       sessions, slots_per_day, mutation_rate, csp_lunch_map=csp_lunch_map)
            new_pop.append(c1)
            if len(new_pop) < pop_size:
                new_pop.append(c2)

        pop = new_pop
        diagnostics["generations_ran"] = gen + 1

    # build final DataFrame from best_ind
    if best_ind is None:
        return pd.DataFrame(), {"_diag": diagnostics}

    rows = []
    for i, (flat, room_idx, fac_idx) in enumerate(best_ind):
        day, slot = unflatten_slot(flat, slots_per_day)
        s = sessions[i]
        rows.append({
            "Day": working_days[day],
            "Slot": int(slot),
            "Duration": int(s.get("duration", 1)),
            "Batch": s["batch"],
            "Subject": s["subject"],
            "Faculty": all_faculty[int(fac_idx)] if int(fac_idx) < len(all_faculty) else "-",
            "Room": rooms[int(room_idx)]["room"] if int(room_idx) < len(rooms) else "-",
            "Type": s.get("type", "l")
        })

    df = pd.DataFrame(rows)
    df = df.sort_values(["Batch", "Day", "Slot"]).reset_index(drop=True)

    meta = {"_diag": diagnostics}
    return df, meta