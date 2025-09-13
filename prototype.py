import streamlit as st
import pandas as pd
import numpy as np
import sqlite3
import time
import json
from datetime import datetime
import matplotlib.pyplot as plt
from ortools.sat.python import cp_model

# ---------------------------
# Utility / Data Structures
# ---------------------------
st.set_page_config(page_title="RailOpt Prototype", layout="wide")

DB_PATH = "railopt_audit.db"

def init_db():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS audit (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts TEXT,
            engine TEXT,
            inputs TEXT,
            plan TEXT,
            kpis TEXT
        )
    """)
    conn.commit()
    conn.close()

init_db()

class Train:
    def __init__(self, train_id, speed_kmph, priority, arrival_min, length_m=200):
        self.train_id = str(train_id)
        self.speed_kmph = float(speed_kmph)
        self.priority = int(priority)
        self.arrival_min = int(arrival_min)
        self.length_m = int(length_m)
    def to_dict(self):
        return {"train_id": self.train_id, "speed_kmph": self.speed_kmph,
                "priority": self.priority, "arrival_min": self.arrival_min,
                "length_m": self.length_m}
    def __repr__(self):
        return f"{self.train_id}(P{self.priority}, spd={self.speed_kmph}, arr={self.arrival_min})"

# ---------------------------
# Synthetic Data / RTIS stubs
# ---------------------------
def generate_sample_trains():
    # sample trains along a section with varied priorities/speeds/arrivals
    sample = [
        Train("EXP101", 80, 3, 5),
        Train("LOC102", 60, 1, 3),
        Train("FRT103", 50, 1, 2),
        Train("EXP104", 90, 3, 8),
        Train("MTP105", 70, 2, 6)
    ]
    return sample

# Placeholder: in production, replace with API call to RTIS/COA
def fetch_rtis(section=None):
    # returns list of Train-like dicts
    # For prototype we return an empty list (or you can simulate)
    return []

def fetch_ntes(runsim=False):
    return []

# ---------------------------
# Digital Twin / Simulation
# ---------------------------
SECTION_LENGTH_KM = 50.0   # e.g., Nashik Road -> Manmad ~ ~distance for demo (tune as needed)
MIN_HEADWAY_MIN = 3        # minimal safe headway between trains on same block in minutes

def traversal_time_minutes(train: Train, length_km=SECTION_LENGTH_KM):
    # travel time = distance / speed; convert hours to minutes
    hours = length_km / max(train.speed_kmph, 1.0)
    return int(np.ceil(hours * 60))

# Simple simulator: given a plan (start times), simulate actual times, apply delays if incidents exist
def simulate_plan(plan, trains_dict, incidents=[]):
    # plan: dict train_id -> planned_start_min (entry time)
    # incidents: list of {"time":min, "impact":"block" or train_id, "delay_min":x}
    sim = []
    for tid, start in plan.items():
        t = trains_dict[tid]
        travel = traversal_time_minutes(t)
        planned_dep = start
        planned_arrival_exit = planned_dep + travel
        actual_dep = planned_dep
        actual_arrival_exit = planned_arrival_exit
        # apply incidents that affect this time window
        for inc in incidents:
            if inc.get("train_id") == tid:
                # direct train delay
                actual_dep += inc.get("delay_min", 0)
                actual_arrival_exit += inc.get("delay_min", 0)
            elif inc.get("impact") == "block":
                # if incident happens during train's traversal, add delay
                if inc["time"] >= planned_dep and inc["time"] <= planned_arrival_exit:
                    actual_dep += inc.get("delay_min", 0)
                    actual_arrival_exit += inc.get("delay_min", 0)
        sim.append({
            "train_id": tid,
            "planned_start": planned_dep,
            "planned_end": planned_arrival_exit,
            "actual_start": actual_dep,
            "actual_end": actual_arrival_exit,
            "delay": actual_arrival_exit - planned_arrival_exit
        })
    return sim

# KPI calc
def compute_kpis(simulation_records):
    if not simulation_records:
        return {"throughput_per_hour": 0, "avg_delay_min": 0, "max_delay_min": 0}
    durations = [rec["planned_end"] - rec["planned_start"] for rec in simulation_records]
    # throughput = count trains per hour over min-max window
    times = [rec["planned_start"] for rec in simulation_records] + [rec["planned_end"] for rec in simulation_records]
    window = max(times) - min(times) if times else 1
    throughput_per_hour = len(simulation_records) / (max(1, window) / 60.0)
    avg_delay = float(np.mean([rec["delay"] for rec in simulation_records]))
    max_delay = int(max([rec["delay"] for rec in simulation_records]))
    return {"throughput_per_hour": round(throughput_per_hour,2), "avg_delay_min": round(avg_delay,2), "max_delay_min": max_delay}

# ---------------------------
# Scheduling Engines
# ---------------------------

def heuristic_schedule(trains):
    """
    Simple heuristic:
    - Sort by priority desc, then arrival asc, then speed desc
    - Schedule sequentially with min headway enforced
    """
    sorted_trains = sorted(trains, key=lambda t: (-t.priority, t.arrival_min, -t.speed_kmph))
    plan = {}
    current_time = 0
    for t in sorted_trains:
        start = max(t.arrival_min, current_time)
        plan[t.train_id] = start
        travel = traversal_time_minutes(t)
        current_time = start + travel + MIN_HEADWAY_MIN
    return plan

def ortools_schedule(trains, allow_passing_loop=False):
    """
    CP-SAT model:
    - discrete time domain (minutes)
    - decision var: start_time for each train (int within a horizon)
    - constraints:
        - start_time >= arrival_time
        - separation (headway) between overlapping traversals if on same block
    - objective: minimize sum(weighted delay) where delay = actual_start - arrival_time (or completion lateness)
    For simplicity, horizon = max(arrival) + sum(travel) + buffer
    """
    model = cp_model.CpModel()
    trains_dict = {t.train_id: t for t in trains}
    travel_times = {t.train_id: traversal_time_minutes(t) for t in trains}
    arrivals = {t.train_id: t.arrival_min for t in trains}
    horizon = max(arrivals.values()) + sum(travel_times.values()) + 60
    starts = {t.train_id: model.NewIntVar(0, horizon, f"start_{t.train_id}") for t in trains}
    ends = {tid: model.NewIntVar(0, horizon, f"end_{tid}") for tid in starts}
    delays = {tid: model.NewIntVar(0, horizon, f"delay_{tid}") for tid in starts}

    for tid in starts:
        model.Add(starts[tid] >= arrivals[tid])
        model.Add(ends[tid] == starts[tid] + travel_times[tid])
        model.Add(delays[tid] == ends[tid] - (arrivals[tid] + travel_times[tid]))  # delay at exit

    # headway constraints: enforce non-overlap or allow passing if loop exists
    tids = list(starts.keys())
    for i in range(len(tids)):
        for j in range(i+1, len(tids)):
            a = tids[i]; b = tids[j]
            # either a before b with separation or b before a
            sep = MIN_HEADWAY_MIN
            model.AddBoolOr([
                model.NewBoolVar(f"ord_{a}_{b}")  # placeholder, will set with reified constraints
            ])
            # Implement pairwise disjunction using add <= with boolvars
            ab = model.NewBoolVar(f"{a}_before_{b}")
            ba = model.NewBoolVar(f"{b}_before_{a}")
            model.Add(ends[a] + sep <= starts[b]).OnlyEnforceIf(ab)
            model.Add(ends[b] + sep <= starts[a]).OnlyEnforceIf(ba)
            model.AddBoolOr([ab, ba])
            # If priorities differ, prefer ordering by priority (softly)
            # Can't easily express soft preference without complex objective; use weighted objective below.

    # Objective: weighted sum of delays (weights = priority weight: higher priority -> higher weight to reduce delay)
    obj_terms = []
    for t in trains:
        weight = 5 - t.priority  # higher priority = smaller number? Let's invert: priority 3 -> weight 1
        # want to minimize delays, but give more importance to high priority -> use weight = (4 - priority)
        w = max(1, 4 - t.priority)
        obj_terms.append(w * delays[t.train_id])
    model.Minimize(sum(obj_terms))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = 10  # keep it fast for demo
    solver.parameters.num_search_workers = 8
    res = solver.Solve(model)

    plan = {}
    if res in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        for tid in starts:
            plan[tid] = int(solver.Value(starts[tid]))
    else:
        # fallback to heuristic
        plan = heuristic_schedule(trains)
    return plan

# ---------------------------
# Audit logging
# ---------------------------
def log_audit(engine, inputs, plan, kpis):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    ts = datetime.utcnow().isoformat()
    cur.execute("INSERT INTO audit (ts, engine, inputs, plan, kpis) VALUES (?, ?, ?, ?, ?)",
                (ts, engine, json.dumps(inputs), json.dumps(plan), json.dumps(kpis)))
    conn.commit()
    conn.close()

def read_audit(limit=50):
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query("SELECT * FROM audit ORDER BY id DESC LIMIT ?", conn, params=(limit,))
    conn.close()
    return df

# ---------------------------
# Streamlit UI
# ---------------------------
st.title("RailOpt — Decision Support Prototype (Section-level)")

col1, col2 = st.columns([1,2])

with col1:
    st.header("Input / Data")
    mode = st.radio("Data Mode", ["Manual", "Sample", "Simulated RTIS"])
    trains = []
    if "session_trains" not in st.session_state:
        st.session_state.session_trains = []
    if mode == "Manual":
        with st.form("add_train_form"):
            tid = st.text_input("Train ID", value=f"T{int(time.time())%1000}")
            spd = st.number_input("Speed (kmph)", value=70, min_value=10, max_value=200)
            pr = st.selectbox("Priority", [1,2,3], index=1)
            arr = st.number_input("Arrival time (min)", value=0, min_value=0, max_value=1440)
            add = st.form_submit_button("Add Train")
            if add:
                tr = Train(tid, spd, pr, arr)
                st.session_state.session_trains.append(tr)
    elif mode == "Sample":
        if st.button("Load Sample Trains"):
            st.session_state.session_trains = generate_sample_trains()
    else:
        st.info("RTIS/NTES integration is a stub in this prototype. Use Sample or Manual mode for demo.")
        if st.button("Load Simulated RTIS feed (demo)"):
            # create synthetic RTIS-like trains
            base = generate_sample_trains()
            # slightly randomize
            for t in base:
                t.arrival_min += np.random.randint(-2,5)
            st.session_state.session_trains = base

    if st.button("Clear Trains"):
        st.session_state.session_trains = []
    st.write("### Incoming trains")
    if st.session_state.session_trains:
        df = pd.DataFrame([t.to_dict() for t in st.session_state.session_trains])
        st.table(df)
    else:
        st.write("No trains loaded.")

with col2:
    st.header("Control & Simulation")
    engine = st.selectbox("Scheduler Engine", ["Heuristic (fast)", "OR-Tools CP-SAT (opt)"])
    allow_passing_loop = st.checkbox("Allow Passing Loop (crossing possible)", value=True)
    if st.button("Optimize Schedule"):
        trains_list = st.session_state.session_trains.copy()
        if not trains_list:
            st.warning("Add trains first.")
        else:
            if engine.startswith("Heuristic"):
                plan = heuristic_schedule(trains_list)
            else:
                plan = ortools_schedule(trains_list, allow_passing_loop=allow_passing_loop)
            # simulate naive planned execution
            trains_dict = {t.train_id: t for t in trains_list}
            sim = simulate_plan(plan, trains_dict, incidents=[])
            kpis = compute_kpis(sim)
            # log audit
            inputs = [t.to_dict() for t in trains_list]
            log_audit(engine, inputs, plan, kpis)
            st.success("Optimized. Review schedule & KPIs below.")
            st.session_state.last_plan = plan
            st.session_state.last_sim = sim
            st.session_state.last_kpis = kpis

    if "last_plan" in st.session_state:
        st.subheader("Optimized Schedule (Planned Start Times)")
        plan_df = pd.DataFrame([{"Train":tid, "PlannedStart":st.session_state.last_plan[tid]} for tid in st.session_state.last_plan])
        st.table(plan_df.sort_values("PlannedStart"))
        st.subheader("KPIs")
        st.write(st.session_state.last_kpis)

    # Incident injection for re-optimization demo
    st.header("Disruption / What-if")
    inc_type = st.selectbox("Incident Type", ["None", "Delay single train", "Block incident (affects trains)"])
    if inc_type == "Delay single train":
        tid = st.selectbox("Select Train", [t.train_id for t in st.session_state.session_trains]) if st.session_state.session_trains else None
        delay_min = st.number_input("Delay minutes", value=5)
        if st.button("Apply Delay & Re-optimize"):
            if not tid:
                st.warning("No trains")
            else:
                # apply as incident and replan via chosen engine
                trains_list = st.session_state.session_trains
                incident = {"train_id": tid, "delay_min": int(delay_min)}
                # naive handling: push arrival time forward then re-run optimizer
                for t in trains_list:
                    if t.train_id == tid:
                        t.arrival_min += int(delay_min)
                if engine.startswith("Heuristic"):
                    plan = heuristic_schedule(trains_list)
                else:
                    plan = ortools_schedule(trains_list, allow_passing_loop=allow_passing_loop)
                sim = simulate_plan(plan, {t.train_id:t for t in trains_list}, incidents=[incident])
                kpis = compute_kpis(sim)
                log_audit(engine + " (reopt)", [t.to_dict() for t in trains_list], plan, kpis)
                st.session_state.last_plan = plan
                st.session_state.last_sim = sim
                st.session_state.last_kpis = kpis
                st.success("Re-optimized with incident applied.")
    elif inc_type == "Block incident (affects trains)":
        tdelay = st.number_input("Block delay minutes", value=10)
        ttime = st.number_input("Incident time (min)", value=10)
        if st.button("Apply Block & Re-optimize"):
            trains_list = st.session_state.session_trains
            incident = {"impact":"block", "time": int(ttime), "delay_min": int(tdelay)}
            # naive replan: add nothing to arrivals but simulate incident and re-run optimizer (optimizers aware only via constraints)
            # In real system, you might restrict availability windows; here we just simulate delay in sim.
            if engine.startswith("Heuristic"):
                plan = heuristic_schedule(trains_list)
            else:
                plan = ortools_schedule(trains_list, allow_passing_loop=allow_passing_loop)
            sim = simulate_plan(plan, {t.train_id:t for t in trains_list}, incidents=[incident])
            kpis = compute_kpis(sim)
            log_audit(engine + " (reopt_block)", [t.to_dict() for t in trains_list], plan, kpis)
            st.session_state.last_plan = plan
            st.session_state.last_sim = sim
            st.session_state.last_kpis = kpis
            st.success("Re-optimized with block incident simulated.")

# ---------------------------
# Visualization & Audit
# ---------------------------
st.markdown("---")
colA, colB = st.columns([2,1])

with colA:
    st.header("Visualization: Gantt / Timeline")
    if "last_plan" in st.session_state:
        plan = st.session_state.last_plan
        sim = st.session_state.last_sim
        # Draw Gantt chart
        fig, ax = plt.subplots(figsize=(10, 3 + len(plan)*0.3))
        tasks = sorted(plan.items(), key=lambda x: plan[x[0]])
        y = 0
        for tid, start in tasks:
            t_train = next((t for t in st.session_state.session_trains if t.train_id == tid), None)
            if t_train is None:
                continue
            trav = traversal_time_minutes(t_train)
            ax.broken_barh([(start, trav)], (y, 0.8), facecolors=("tab:blue"))
            ax.text(start + trav/2, y+0.4, tid, ha="center", va="center", color="white", fontsize=9)
            y += 1
        ax.set_xlabel("Time (minutes)")
        ax.set_yticks([])
        st.pyplot(fig)
    else:
        st.info("Optimize to see Gantt timeline here.")

with colB:
    st.header("Audit & KPIs")
    if "last_kpis" in st.session_state:
        st.metric("Throughput (trains/hr)", st.session_state.last_kpis["throughput_per_hour"])
        st.metric("Avg Delay (min)", st.session_state.last_kpis["avg_delay_min"])
        st.metric("Max Delay (min)", st.session_state.last_kpis["max_delay_min"])
    if st.button("View Audit Log (last 50)"):
        df = read_audit(50)
        st.dataframe(df)
        csv = df.to_csv(index=False)
        st.download_button("Download Log CSV", csv, file_name="railopt_audit_log.csv")


