# ============================================================
#  FINAL SOLVER.PY - Multi-CSP Seeds + GA Refinement
#  Generates 5 different CSP solutions, refines each with GA
# ============================================================

from ortools.sat.python import cp_model
import pandas as pd
from datetime import datetime, timedelta
import random
from ga_optimizer import run_timetable_ga

random.seed(0)


# -------------------------- Utility --------------------------

def build_slot_time_map(start_time_str: str, slot_duration: float, slots_per_day: int):
    fmt = "%H:%M"
    start_dt = datetime.strptime(start_time_str, fmt)
    slot_map = {}
    for i in range(slots_per_day):
        slot_start = start_dt + timedelta(hours=i * slot_duration)
        slot_end = slot_start + timedelta(hours=slot_duration)
        slot_map[i] = (slot_start.strftime("%H:%M"), slot_end.strftime("%H:%M"))
    return slot_map


# --------------------- MAIN GENERATION -----------------------

def generate_timetable(
    courses_df,
    rooms_df,
    batch_df,
    working_days,
    slots_per_day,
    slot_duration,
    start_time_str,
    lunch_start_times,
    lunch_duration
):

    # ---------------------------------------------------------
    # Validate inputs
    # ---------------------------------------------------------
    if courses_df is None or rooms_df is None or batch_df is None:
        return pd.DataFrame(), {"error": "Missing input tables"}

    rooms = rooms_df.to_dict("records")
    batches = batch_df["batch"].tolist()
    sessions = []

    # ---------------------------------------------------------
    # Expand courses -> sessions
    # ---------------------------------------------------------
    for _, row in courses_df.iterrows():
        batch = row["batch"]
        subject = row["course_name"]
        faculties = [f.strip() for f in str(row.get("faculty", "")).split(",") if f.strip()]
        lec = int(row.get("lecture_credits", 0) or 0)
        prac = int(row.get("practical_credits", 0) or 0)
        domain = str(row.get("domain", "") or "").lower()

        for _ in range(lec):
            sessions.append({
                "subject": subject,
                "batch": batch,
                "faculties": faculties,
                "type": "l",
                "duration": 1,
                "domain": domain
            })
        if prac > 0:
            labs = prac // 2
            for _ in range(labs):
                sessions.append({
                    "subject": subject + " (Lab)",
                    "batch": batch,
                    "faculties": faculties,
                    "type": "p",
                    "duration": 2,
                    "domain": domain
                })
            if prac % 2 == 1:
                sessions.append({
                    "subject": subject + " (Lab1hr)",
                    "batch": batch,
                    "faculties": faculties,
                    "type": "p",
                    "duration": 1,
                    "domain": domain
                })

    if not sessions:
        return pd.DataFrame(), {"error": "No sessions to schedule"}

    # ---------------------------------------------------------
    # Build faculty master list
    # ---------------------------------------------------------
    all_faculty = sorted({f for s in sessions for f in s["faculties"]})
    fac_index = {f: i for i, f in enumerate(all_faculty)}

    # ---------------------------------------------------------
    # Build preferred lunch slot indices
    # ---------------------------------------------------------
    preferred_lunch_slots = []
    if lunch_start_times:
        try:
            start_hour = int(start_time_str.split(":")[0])
            for t in lunch_start_times:
                slot_idx = int((int(str(t).split(":")[0]) - start_hour) / slot_duration)
                if 0 <= slot_idx < slots_per_day:
                    preferred_lunch_slots.append(slot_idx)
        except:
            preferred_lunch_slots = []

    if not preferred_lunch_slots:
        preferred_lunch_slots = [slots_per_day // 2]

    # ---------------------------------------------------------
    # BUILD CSP MODEL: Sessions + Lunch
    # ---------------------------------------------------------
    model = cp_model.CpModel()
    ndays = len(working_days)
    horizon = ndays * slots_per_day
    n_sessions = len(sessions)

    start_vars = []
    room_vars = []
    fac_vars = []
    day_vars = []
    slot_vars = []

    for i, s in enumerate(sessions):
        dur = s["duration"]
        start = model.NewIntVar(0, horizon - dur, f"start_{i}")
        start_vars.append(start)

        day = model.NewIntVar(0, ndays - 1, f"day_{i}")
        slot = model.NewIntVar(0, slots_per_day - 1, f"slot_{i}")
        model.AddDivisionEquality(day, start, slots_per_day)
        model.Add(slot == start - day * slots_per_day)
        model.Add(slot + dur <= slots_per_day)

        day_vars.append(day)
        slot_vars.append(slot)

        s_type = s["type"]
        s_dom = s["domain"]
        valid_rooms = []
        for r_idx, r in enumerate(rooms):
            if r["type"].lower() != s_type.lower():
                continue
            if s_type == "p":
                if r["domain"] and s_dom and r["domain"].lower() != s_dom.lower():
                    continue
            valid_rooms.append(r_idx)
        if not valid_rooms:
            raise ValueError(f"No valid room for {s['subject']} ({s['batch']})")
        room = model.NewIntVarFromDomain(cp_model.Domain.FromValues(valid_rooms), f"room_{i}")
        room_vars.append(room)

        if all_faculty:
            fac_choices = [fac_index[f] for f in s["faculties"] if f in fac_index]
            if not fac_choices:
                fac_choices = list(range(len(all_faculty)))
            fac = model.NewIntVarFromDomain(cp_model.Domain.FromValues(fac_choices), f"fac_{i}")
        else:
            fac = model.NewIntVar(0, 0, f"fac_{i}")
        fac_vars.append(fac)

    # ---------------------------------------------------------
    # Pairwise non-overlap for rooms, faculty, batch
    # ---------------------------------------------------------
    for i in range(n_sessions):
        di = day_vars[i]
        si = slot_vars[i]
        dur_i = sessions[i]["duration"]

        for j in range(i + 1, n_sessions):
            dj = day_vars[j]
            sj = slot_vars[j]
            dur_j = sessions[j]["duration"]

            same_day = model.NewBoolVar(f"sd_{i}_{j}")
            model.Add(di == dj).OnlyEnforceIf(same_day)
            model.Add(di != dj).OnlyEnforceIf(same_day.Not())

            before = model.NewBoolVar(f"bef_{i}_{j}")
            after = model.NewBoolVar(f"aft_{i}_{j}")

            model.Add(si + dur_i <= sj).OnlyEnforceIf(before)
            model.Add(si + dur_i > sj).OnlyEnforceIf(before.Not())

            model.Add(sj + dur_j <= si).OnlyEnforceIf(after)
            model.Add(sj + dur_j > si).OnlyEnforceIf(after.Not())

            no_overlap = model.NewBoolVar(f"noov_{i}_{j}")
            model.AddBoolOr([before, after]).OnlyEnforceIf(no_overlap)

            same_room = model.NewBoolVar(f"rm_{i}_{j}")
            model.Add(room_vars[i] == room_vars[j]).OnlyEnforceIf(same_room)
            model.Add(room_vars[i] != room_vars[j]).OnlyEnforceIf(same_room.Not())
            model.AddBoolOr([same_day.Not(), same_room.Not(), no_overlap])

            same_fac = model.NewBoolVar(f"fac_{i}_{j}")
            model.Add(fac_vars[i] == fac_vars[j]).OnlyEnforceIf(same_fac)
            model.Add(fac_vars[i] != fac_vars[j]).OnlyEnforceIf(same_fac.Not())
            model.AddBoolOr([same_day.Not(), same_fac.Not(), no_overlap])

            if sessions[i]["batch"] == sessions[j]["batch"]:
                model.AddBoolOr([same_day.Not(), no_overlap])

    # ---------------------------------------------------------
    # Lunch variables per (batch, day)
    # ---------------------------------------------------------
    lunch_vars = {}
    for b in batches:
        for d in range(ndays):
            lunch_vars[(b, d)] = model.NewIntVar(0, slots_per_day - 1, f"lunch_{b}_{d}")

    # ---------------------------------------------------------
    # Lunch-session non-overlap
    # ---------------------------------------------------------
    for i, s in enumerate(sessions):
        b = s["batch"]
        dur = s["duration"]

        for d in range(ndays):
            is_d = model.NewBoolVar(f"is_{i}_d{d}")
            model.Add(day_vars[i] == d).OnlyEnforceIf(is_d)
            model.Add(day_vars[i] != d).OnlyEnforceIf(is_d.Not())

            L = lunch_vars[(b, d)]
            before = model.NewBoolVar(f"beforeL_{i}_{d}")
            after = model.NewBoolVar(f"afterL_{i}_{d}")

            model.Add(L + 1 <= slot_vars[i]).OnlyEnforceIf(before)
            model.Add(L + 1 > slot_vars[i]).OnlyEnforceIf(before.Not())

            model.Add(L >= slot_vars[i] + dur).OnlyEnforceIf(after)
            model.Add(L < slot_vars[i] + dur).OnlyEnforceIf(after.Not())

            model.AddBoolOr([before, after]).OnlyEnforceIf(is_d)

    # ---------------------------------------------------------
    # Soft slot limit: (teaching_subslots + 1) <= 6 with penalty
    # ---------------------------------------------------------
    objective_terms = []
    BIG_V = 3000

    for b in batches:
        for d in range(ndays):
            durations = []
            indicators = []

            for i, s in enumerate(sessions):
                if s["batch"] != b:
                    continue
                ind = model.NewBoolVar(f"ind_b{b}_d{d}_s{i}")
                model.Add(day_vars[i] == d).OnlyEnforceIf(ind)
                model.Add(day_vars[i] != d).OnlyEnforceIf(ind.Not())
                indicators.append(ind)
                durations.append(int(s["duration"]))

            if not indicators:
                continue

            max_possible = sum(durations)
            total_teach = model.NewIntVar(0, max_possible, f"teach_{b}_{d}")
            model.Add(total_teach == sum(d * ind for d, ind in zip(durations, indicators)))

            over = model.NewIntVar(0, max_possible + 1, f"over_b{b}_d{d}")
            model.Add(over >= total_teach - 5)
            objective_terms.append(over * BIG_V)

    # ---------------------------------------------------------
    # Lunch distance soft objective
    # ---------------------------------------------------------
    for (b, d), L in lunch_vars.items():
        dist_p_vars = []
        sel = []
        for p in preferred_lunch_slots:
            dp = model.NewIntVar(0, slots_per_day, f"dist_{b}_{d}_{p}")
            model.Add(dp >= L - p)
            model.Add(dp >= p - L)
            dist_p_vars.append(dp)
            c = model.NewBoolVar(f"sel_{b}_{d}_{p}")
            sel.append(c)

        model.Add(sum(sel) == 1)

        dist_var = model.NewIntVar(0, slots_per_day, f"dist_{b}_{d}")
        for dp, c in zip(dist_p_vars, sel):
            model.Add(dist_var == dp).OnlyEnforceIf(c)

        objective_terms.append(dist_var)

    model.Minimize(sum(objective_terms))

    # ---------------------------------------------------------
    # Solve CSP MULTIPLE TIMES with different seeds
    # ---------------------------------------------------------
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = 60
    solver.parameters.num_search_workers = 8

    print("\n===== GENERATING MULTIPLE CSP SEEDS =====")
    
    num_csp_runs = 7
    csp_solutions = []
    
    for csp_run in range(num_csp_runs):
        solver.parameters.random_seed = csp_run
        
        status = solver.Solve(model)
        
        print(f"CSP Run {csp_run + 1}/{num_csp_runs}: {solver.StatusName(status)}")
        
        if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            seed_sessions = []
            for i in range(n_sessions):
                start_val = solver.Value(start_vars[i])
                room_val = solver.Value(room_vars[i])
                fac_val = solver.Value(fac_vars[i]) if all_faculty else 0
                seed_sessions.append((start_val, room_val, fac_val))
            
            lunch_map = {(b, d): solver.Value(L) for (b, d), L in lunch_vars.items()}
            
            csp_solutions.append({
                'seed': seed_sessions,
                'lunch_map': lunch_map,
                'objective': solver.ObjectiveValue()
            })
            print(f"   Objective: {solver.ObjectiveValue():.2f}")
        else:
            print(f"   Failed to find solution")
    
    if not csp_solutions:
        return pd.DataFrame(), {"error": "CSP infeasible - no solutions found"}
    
    print(f"\nSuccessfully generated {len(csp_solutions)} CSP seed solutions")
    
    # ---------------------------------------------------------
    # Run GA with each CSP seed (one per run)
    # ---------------------------------------------------------
    print(f"\n{'='*70}")
    print(f"MULTI-CSP-SEED GA: {len(csp_solutions)} runs with different CSP seeds")
    print(f"{'='*70}\n")
    
    all_time_best_df = None
    all_time_best_f = float('inf')
    all_time_best_meta = None
    
    run_statistics = {
        'best_fitness_per_run': [],
        'csp_objective_per_run': [],
        'convergence_generation_per_run': []
    }
    
    for run_idx, csp_sol in enumerate(csp_solutions):
        print(f"\n{'─'*70}")
        print(f"🔄 GA RUN {run_idx + 1}/{len(csp_solutions)} (using CSP seed {run_idx + 1})")
        print(f"{'─'*70}")
        
        ga_df, ga_meta = run_timetable_ga(
            sessions=sessions,
            rooms=rooms,
            batches=batches,
            working_days=working_days,
            slots_per_day=slots_per_day,
            slot_duration=slot_duration,
            all_faculty=all_faculty,
            preferred_lunch_slots=preferred_lunch_slots,
            pop_size=120,
            generations=120,
            mutation_rate=0.1,
            seed_solution=csp_sol['seed'],
            csp_lunch_map=csp_sol['lunch_map']
        )
        
        if ga_meta['_diag']['best_history']:
            run_best_f = min(ga_meta['_diag']['best_history'])
            run_statistics['best_fitness_per_run'].append(run_best_f)
            run_statistics['csp_objective_per_run'].append(csp_sol['objective'])
            
            convergence_gen = 0
            threshold = run_best_f * 1.01
            for gen, f in enumerate(ga_meta['_diag']['best_history']):
                if f <= threshold:
                    convergence_gen = gen
                    break
            run_statistics['convergence_generation_per_run'].append(convergence_gen)
            
            print(f"\n📊 Run {run_idx + 1} Summary:")
            print(f"   CSP Objective: {csp_sol['objective']:.2f}")
            print(f"   GA Best Fitness: {run_best_f:.2f}")
            print(f"   Converged at Generation: {convergence_gen}")
            
            if run_best_f < all_time_best_f:
                all_time_best_f = run_best_f
                all_time_best_df = ga_df
                all_time_best_meta = ga_meta
                all_time_best_meta['best_lunch_map'] = csp_sol['lunch_map']
                print(f"   ⭐ NEW BEST SOLUTION!")
            else:
                improvement = ((all_time_best_f - run_best_f) / all_time_best_f * 100) if all_time_best_f > 0 else 0
                print(f"   Current best still better by {abs(improvement):.1f}%")
    
    # Final summary
    print(f"\n{'='*70}")
    print(f"📈 MULTI-CSP-SEED GA SUMMARY")
    print(f"{'='*70}")
    print(f"Best GA Fitness Found: {all_time_best_f:.2f}")
    print(f"Across {len(csp_solutions)} runs:")
    print(f"   Best:    {min(run_statistics['best_fitness_per_run']):.2f}")
    print(f"   Worst:   {max(run_statistics['best_fitness_per_run']):.2f}")
    print(f"   Average: {sum(run_statistics['best_fitness_per_run'])/len(run_statistics['best_fitness_per_run']):.2f}")
    
    if run_statistics['convergence_generation_per_run']:
        avg_convergence = sum(run_statistics['convergence_generation_per_run']) / len(run_statistics['convergence_generation_per_run'])
        print(f"\nAverage Convergence Generation: {avg_convergence:.0f}/150")
    
    print(f"{'='*70}\n")
    
    # ---------------------------------------------------------
    # Build final timetable
    # ---------------------------------------------------------
    if all_time_best_df.empty:
        best_csp = min(csp_solutions, key=lambda x: x['objective'])
        rows = []
        for i, (st, rm, fc) in enumerate(best_csp['seed']):
            d = st // slots_per_day
            sslot = st - d * slots_per_day
            s = sessions[i]
            rows.append({
                "Day": working_days[d],
                "Slot": sslot,
                "Duration": s["duration"],
                "Batch": s["batch"],
                "Subject": s["subject"],
                "Faculty": all_faculty[fc] if fc < len(all_faculty) else "-",
                "Room": rooms[rm]["room"],
                "Type": s["type"]
            })
        df = pd.DataFrame(rows)
        final_lunch_map = best_csp['lunch_map']
    else:
        df = all_time_best_df
        final_lunch_map = all_time_best_meta.get('best_lunch_map', {})

    # Insert lunch rows
    lunch_rows = []
    for (b, d), ls in final_lunch_map.items():
        lunch_rows.append({
            "Day": working_days[d],
            "Slot": ls,
            "Duration": 1,
            "Batch": b,
            "Subject": "🍴 Lunch Break",
            "Faculty": "-",
            "Room": "-",
            "Type": "lunch"
        })

    df = pd.concat([df, pd.DataFrame(lunch_rows)], ignore_index=True)

    slot_map = build_slot_time_map(start_time_str, slot_duration, slots_per_day)
    df["Time"] = df["Slot"].apply(lambda s: f"{slot_map[s][0]}–{slot_map[s][1]}")

    df = df.sort_values(["Batch", "Day", "Slot"]).reset_index(drop=True)
    
    return df, {
        "lunch_map": final_lunch_map, 
        "ga_diag": all_time_best_meta.get("_diag", {}) if all_time_best_meta else {},
        "run_stats": run_statistics,
        "num_csp_solutions": len(csp_solutions)
    }