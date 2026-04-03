---
name: rl
description: >
  Use this skill for any task involving the Epistemic Reward Shaping RL project.
  Triggers: editing epistemic_rl.ipynb, touching train_loop, PPOStudent, TeacherAgent,
  GridWorld, update_ppo, compute_gae, train_loop, logs.json, episodes.json, ONNX export,
  MDP formalization, convergence tracking, generalization evaluation, or frontend.html.
  Also triggers on: "student A", "student B", "teacher", "reward map", "epistemic state",
  "curriculum", "task sampling", "REINFORCE teacher", "per-task delta".
---

# Epistemic Reward Shaping — Project Skill

## What This Project Is

A dual-agent RL system in a single Jupyter notebook (`epistemic_rl.ipynb`).
Two PPO students (A and B) train on 10 custom gridworlds.
A Teacher network reads Student B's epistemic state and outputs an 8×8 spatial
reward map that augments Student B's reward signal.
After training, both agents are zero-shot evaluated on 3 unseen test environments.
The core claim: teacher-guided shaping produces better generalization than raw reward alone.

---

## Hard Constraints (Never Violate)

1. All training code lives in `epistemic_rl.ipynb`. No separate `.py` files.
2. No external RL libraries. No `stable-baselines3`, `ray`, `gym` wrappers.
3. Student A and Student B have **completely separate** networks, optimizers, and memory buffers.
4. Both conditions use **pure random** task selection: `np.random.randint(0, 10)`.
   - FORBIDDEN: progressive curriculum (`min(9, int(step/steps * N))`).
   - Progressive scheduling makes both conditions identical for the first half of training,
     masking the teacher's effect. This was the root cause of identical convergence (A=2581, B=2582).
5. PPO entropy coefficient `c_e` must be `0.01`. Setting it to `0` kills exploration silently.
6. `update_ppo()` must return `(avg_entropy, avg_td_error)`. Never return `None` or `(0, 0)`.
7. Teacher REINFORCE reward = **per-task delta**, not global task-9 success rate.
8. Grad clipping on teacher: `torch.nn.utils.clip_grad_norm_(teacher.parameters(), 0.5)`.
9. Both student models must be exported as `.onnx` files (opset 11) for the frontend.
10. The notebook must contain a Markdown MDP formalization cell (Cell 3 in canonical order).

---

## CONFIG (canonical — do not change without reason)

```python
CONFIG = {
    "seed"                 : 42,
    "n_tasks"              : 10,
    "episodes_per_step"    : 20,
    "curriculum_steps"     : 200,
    "progress_window"      : 5,
    "lr_student"           : 3e-4,
    "lr_teacher"           : 1e-3,
    "teacher_lambda"       : 0.7,       # 0.3 was too weak — produced no measurable gap
    "gamma"                : 0.99,
    "ppo_clip"             : 0.2,
    "ppo_epochs"           : 4,
    "ppo_batch_size"       : 64,
    "max_steps_per_ep"     : 100,
    "convergence_threshold": 0.80,
    "convergence_window"   : 10
}
```

---

## Student Agent (PPOStudent)

**Input:** 192-dimensional flattened one-hot vector from an 8×8×3 grid.
- Channel 0 = agent position (1 where agent is)
- Channel 1 = goal position (1 where goal is)
- Channel 2 = obstacle/wall mask (1 = blocked, 0 = free)
- All grids smaller than 8×8 are centered and padded with obstacle values.

**Architecture:**
```
Linear(192, 128) → ReLU → Linear(128, 64) → ReLU
├── Actor head:  Linear(64, 4)   → logits {up, down, left, right}
└── Critic head: Linear(64, 1)   → scalar value V(s)
```

**PPO Loss (complete — never approximate):**
```
L = L_CLIP + 0.5 * L_value - 0.01 * L_entropy
```
where:
- `L_CLIP = E[min(r_t * A_t, clip(r_t, 1-0.2, 1+0.2) * A_t)]`
- `r_t = pi_theta(a|s) / pi_theta_old(a|s)`
- `A_t` = GAE with lambda=0.95
- `L_value = 0.5 * E[(V(s) - R_t)^2]`
- `L_entropy = E[H(pi(·|s))]` — the `-0.01 *` makes this a bonus, not a penalty

**`update_ppo()` return signature:**
```python
return avg_entropy, avg_td_error   # both floats, averaged across all PPO minibatches
```
avg_td_error = mean(|R_t - V(s_t).detach()|) across all minibatches.

---

## Teacher Agent (TeacherAgent)

**Epistemic state input (67D):**
```
[policy_entropy (1D), mean_td_error (1D), success_delta (1D), state_coverage (64D)]
```
- `policy_entropy`: mean H(π) over last training batch
- `mean_td_error`: mean |r + γV(s') - V(s)| over last training batch — returned by update_ppo()
- `success_delta`: rolling_success_now - rolling_success_{K steps ago}, from per-task tracker
- `state_coverage`: env.get_visitation_counts() → (8,8) → normalized → flattened to 64D

**Architecture:**
```
Linear(67, 64) → ReLU → Linear(64, 64) → ReLU → Linear(64, 64) → Tanh → reshape (8,8)
```

**Map sampling:**
```python
def generate_map(self, epistemic_state):
    mu = self.forward(epistemic_state).squeeze(0)  # (8,8), bounded [-1,1] by Tanh
    dist = Normal(mu, self.sigma)                   # sigma = 0.1, fixed
    M = dist.sample()
    log_prob = dist.log_prob(M).sum()               # joint log-prob over all 64 cells
    M_clipped = torch.clamp(M, -1.0, 1.0)
    return M_clipped, log_prob
```

**REINFORCE update (exact code — copy this):**
```python
# Per-task delta (causal signal, not global success rate)
recent_sr  = np.mean(list(per_task_success[task_idx]))
baseline_sr = prev_task_success_snapshot[task_idx]   # snapshotted at START of this step
R_T = float(np.clip(recent_sr - baseline_sr, -1.0, 1.0))

teacher_loss = -R_T * teacher_log_prob
teacher_opt.zero_grad()
teacher_loss.backward()
torch.nn.utils.clip_grad_norm_(teacher.parameters(), max_norm=0.5)
teacher_opt.step()
```

---

## GridWorld

Custom numpy environment. No Gym dependency required.

**Reward structure:**
```
+1.0  → reached goal (done=True)
-0.5  → hit wall or obstacle (agent stays in place)
-0.01 → every step (time penalty)
```

**Training tasks (0–9):**
```
0-2: 4×4, 0 obstacles
3-5: 6×6, 0 obstacles
6-7: 8×8, 3 random obstacles
8-9: 8×8, 6 random obstacles
```

**Test tasks (10–12, never seen during training):**
```
10: 6×6 L-shaped corridor, agent=(0,0), goal=(5,5)
    Wall pattern: only col=0 and row=5 are free
11: 8×8 maze, bottleneck at column=4 (row=4 is the only gap), agent=(1,1), goal=(6,6)
12: 10×10 open field, agent=(0,0), goal=(9,9)
    Uses ego-centric crop for state (8×8 window centered on agent)
```

**get_state() always returns shape (192,).** For grids ≤8×8: center-pad into 8×8 canvas.
For 10×10: ego-centric crop with compass overlay for goal projection.

**get_visitation_counts():** Returns normalized (8,8) float32 array.
Maps task's coordinate space into the 8×8 padded canvas coordinate system.

**agent_padded_pos property:** Returns (row, col) in the 8×8 canvas frame.
Used by train_loop to index into M[row, col] for the reward bonus.

---

## Training Loop Structure

```python
def train_loop(condition, config):
    # Initialize
    student = PPOStudent()
    student_opt = Adam(student.parameters(), lr=config["lr_student"])
    memory = PPOMemory()
    teacher, teacher_opt = None, None
    if condition == "teacher_guided":
        teacher = TeacherAgent()
        teacher_opt = Adam(teacher.parameters(), lr=config["lr_teacher"])

    per_task_success = {i: deque(maxlen=20) for i in range(10)}
    prev_task_success_snapshot = {i: 0.0 for i in range(10)}
    success_rates = []          # task-9 eval success rates, one per curriculum step
    last_entropy = 0.0
    last_td_error = 0.0
    global_visitations = np.zeros((8, 8), dtype=np.float32)
    total_episodes = 0
    convergence_episode = -1

    for step in range(config["curriculum_steps"]):

        # 1. Teacher generates map (teacher_guided only)
        M, teacher_log_prob = None, None
        if condition == "teacher_guided":
            # build 67D epistemic state
            if len(success_rates) >= config["progress_window"]:
                past_delta = success_rates[-1] - success_rates[-config["progress_window"]]
            else:
                past_delta = 0.0
            s = global_visitations.sum()
            state_cov = global_visitations / s if s > 0 else global_visitations
            ep_state = build_epistemic_state(last_entropy, last_td_error, past_delta, state_cov)
            M, teacher_log_prob = teacher.generate_map(ep_state)

        # 2. Snapshot per-task success before rollout (for teacher reward computation)
        for i in range(10):
            prev_task_success_snapshot[i] = (
                float(np.mean(list(per_task_success[i]))) if per_task_success[i] else 0.0
            )
        global_visitations.fill(0)

        # 3. Rollout: 20 episodes on randomly sampled tasks
        for ep in range(config["episodes_per_step"]):
            task_idx = np.random.randint(0, 10)      # pure random — no progressive limit
            env = GridWorld(task_idx)
            state = env.reset()
            done = False
            e_frames, e_rewards, e_bonuses = [], [], []

            while not done:
                e_frames.append(list(env.agent_pos))
                action, log_prob, entropy_val, value = student.get_action_and_value(state)
                next_state, r_env, done, _ = env.step(action)

                t_bonus = 0.0
                if condition == "teacher_guided" and M is not None:
                    pr, pc = env.agent_padded_pos
                    t_bonus = config["teacher_lambda"] * M[pr, pc].item()

                r_total = r_env + t_bonus
                memory.store(state, action, log_prob.item(), value.item(), r_total, done)
                e_rewards.append(float(r_env))
                e_bonuses.append(float(t_bonus))

                # Update visitation map
                pr, pc = env.agent_padded_pos
                global_visitations[pr, pc] += 1

                state = next_state

            total_episodes += 1
            per_task_success[task_idx].append(1 if r_env == 1.0 else 0)

            # Export up to 3 episodes per task
            key = f"task_{task_idx}"
            ep_record = {"frames": e_frames, "rewards": e_rewards, "done": done}
            if condition == "teacher_guided":
                ep_record["teacher_bonus"] = e_bonuses
            if len(export_episodes[key]) < 3:
                export_episodes[key].append(ep_record)

        # 4. PPO update — returns epistemic signals for teacher
        with torch.no_grad():
            st = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
            _, next_val = student.get_action_and_value(st)
            next_value = next_val.item()
        last_entropy, last_td_error = update_ppo(student, student_opt, memory, next_value, config)
        memory.clear()

        # 5. Evaluate task-9 success rate (10 episodes, separate from training)
        task9_successes = 0
        for _ in range(10):
            env9 = GridWorld(9)
            s9 = env9.reset()
            d9 = False
            while not d9:
                with torch.no_grad():
                    a9, _, _, _ = student.get_action_and_value(s9)
                s9, r9, d9, _ = env9.step(a9.item())
                if r9 == 1.0:
                    task9_successes += 1
        task9_sr = task9_successes / 10.0
        success_rates.append(task9_sr)

        # 6. Convergence detection (first crossing only)
        if (convergence_episode == -1
                and len(success_rates) >= config["convergence_window"]
                and np.mean(success_rates[-config["convergence_window"]:]) >= config["convergence_threshold"]):
            convergence_episode = total_episodes

        # 7. Teacher REINFORCE update
        if condition == "teacher_guided" and teacher_log_prob is not None:
            recent_sr   = float(np.mean(list(per_task_success[task_idx]))) if per_task_success[task_idx] else 0.0
            baseline_sr = prev_task_success_snapshot[task_idx]
            R_T = float(np.clip(recent_sr - baseline_sr, -1.0, 1.0))

            teacher_loss = -R_T * teacher_log_prob
            teacher_opt.zero_grad()
            teacher_loss.backward()
            torch.nn.utils.clip_grad_norm_(teacher.parameters(), 0.5)
            teacher_opt.step()

        # 8. Logging
        if condition == "teacher_guided":
            teacher_signals["entropy"].append(last_entropy)
            teacher_signals["td_error"].append(last_td_error)
            past_delta = success_rates[-1] - success_rates[-config["progress_window"]] \
                         if len(success_rates) >= config["progress_window"] else 0.0
            teacher_signals["success_delta"].append(past_delta)

        if (step + 1) % 50 == 0:
            print(f"[{condition}] Step {step+1}/{config['curriculum_steps']} | "
                  f"Task9 SR: {task9_sr:.2%} | "
                  f"Entropy: {last_entropy:.3f} | "
                  f"TD_err: {last_td_error:.3f} | "
                  f"Episodes: {total_episodes}")

    return student, success_rates, convergence_episode
```

---

## Data Structures to Initialize Before train_loop()

```python
logs_out = {
    "baseline_random": {
        "success_rate_task9": [],
        "convergence_episode": -1
    },
    "teacher_guided": {
        "success_rate_task9": [],
        "convergence_episode": -1,
        "teacher_signals": {"entropy": [], "td_error": [], "success_delta": []}
    },
    "generalization": {
        "student_a": {},
        "student_b": {}
    }
}

# Separate episode export dicts — tasks 0-12 (includes test tasks for generalization eval)
exp_a = {f"task_{i}": [] for i in range(13)}
exp_b = {f"task_{i}": [] for i in range(13)}
```

The `export_episodes` dict inside `train_loop()` is local. After each condition finishes,
merge it into `exp_a` or `exp_b` appropriately.

---

## Generalization Evaluation

```python
def evaluate_agent(agent, task_id, episodes=50, max_steps=300, temperature=1.35):
    env = GridWorld(task_id)
    env.max_steps = max_steps       # expanded budget for unseen layouts
    successes = 0
    export_trials = []

    for ep in range(episodes):
        state = env.reset()
        done = False
        e_frames, e_rewards = [], []

        while not done:
            e_frames.append(list(env.agent_pos))
            with torch.no_grad():
                state_t = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
                logits, _ = agent(state_t)
                probs = F.softmax(logits / temperature, dim=-1)
                action = Categorical(probs=probs).sample().item()
            state, reward, done, _ = env.step(action)
            e_rewards.append(float(reward))
            if reward == 1.0:
                successes += 1

        e_frames.append(list(env.agent_pos))
        if ep < 5:
            export_trials.append({"frames": e_frames, "rewards": e_rewards, "done": done})

    return successes / float(episodes), export_trials
```

Test tasks: `[10, 11, 12]`. Map to JSON keys as `test_0`, `test_1`, `test_2`.

---

## JSON Export (exact keys — frontend is strict)

```python
# Populate logs_out after both conditions and generalization eval complete:
logs_out["baseline_random"]["success_rate_task9"] = sr_a_list
logs_out["baseline_random"]["convergence_episode"] = conv_a

logs_out["teacher_guided"]["success_rate_task9"] = sr_b_list
logs_out["teacher_guided"]["convergence_episode"] = conv_b
logs_out["teacher_guided"]["teacher_signals"] = teacher_signals_dict  # {entropy, td_error, success_delta}

logs_out["generalization"]["student_a"] = {"test_0": float, "test_1": float, "test_2": float}
logs_out["generalization"]["student_b"] = {"test_0": float, "test_1": float, "test_2": float}

with open("logs.json", "w") as f:
    json.dump(logs_out, f)

with open("episodes.json", "w") as f:
    json.dump({"student_a": exp_a, "student_b": exp_b}, f)
```

Student B episode records must include `"teacher_bonus": [float, ...]`.
Student A episode records must NOT include `"teacher_bonus"`.

---

## ONNX Export (required for frontend.html)

```python
dummy_input = torch.zeros(1, 192, dtype=torch.float32)

torch.onnx.export(student_a, dummy_input, "student_a.onnx",
    input_names=["input"], output_names=["logits", "value"],
    dynamic_axes={"input": {0: "batch_size"}}, opset_version=11)

torch.onnx.export(student_b, dummy_input, "student_b.onnx",
    input_names=["input"], output_names=["logits", "value"],
    dynamic_axes={"input": {0: "batch_size"}}, opset_version=11)
```

`opset_version=11` is required. ONNX Runtime Web on the frontend uses `session.outputNames[0]`
(logits) and ignores `outputNames[1]` (value). Both are exported for completeness.

---

## Canonical Cell Order

| Cell | Type | Content |
|------|------|---------|
| 0 | Code | Imports, CONFIG, set_seed() |
| 1 | Code | GridWorld class |
| 2 | Code | run_sanity_checks() |
| 3 | **Markdown** | **MDP Formalization** (IMP for grading) |
| 4 | Code | PPOMemory, PPOStudent |
| 5 | Code | TeacherAgent, build_epistemic_state() |
| 6 | Code | compute_gae(), update_ppo() |
| 7 | Code | train_loop() + run both conditions |
| 8 | Code | Plots (learning curves, teacher signals, generalization bars) |
| 9 | Code | Generalization evaluation + JSON export |
| 10 | Code | ONNX export |
| 11 | **Markdown** | **Analysis cell** |
| 12 | Code | Final results summary print block |

---

## MDP Formalization Cell Content (Cell 3)

Must be a Markdown cell containing:

**Student MDP tuple (S, A, T, R, γ):**
- S ∈ ℝ¹⁹²: flattened 8×8×3 one-hot grid (ch0=agent, ch1=goal, ch2=wall)
- A = {0,1,2,3}: up, down, left, right
- T(s,a)→s': deterministic, agent stays on collision
- R_env: +1.0 goal, -0.5 collision, -0.01 step
- R_total (Student B): R_env + λ·M[r,c]
- γ=0.99, H=100
- PPO objective with GAE and clipped surrogate

**Teacher Meta-MDP (S_T, A_T, R_T):**
- S_T ∈ ℝ⁶⁷: [entropy, td_error, success_delta, visitation_map_64D]
- A_T: 8×8 map M ~ N(μ_θ(s_T), σ²I)
- R_T: per-task Δ success rate (causal signal)
- Update: REINFORCE L_T = -R_T · log π(M|μ,σ)

**Reward Shaping Theorem:** Cite Ng et al. (1999). Explain why the teacher's map is
non-stationary (adapts to student's epistemic state) and why this violation of stationarity
is intentional — it is the mechanism that produces the curriculum benefit.

---

## Known Bugs in Original Notebook (Reference)

| Bug | Location | Effect | Fix |
|-----|----------|--------|-----|
| `loss = actor_loss + v_loss - 0` | Cell 5 | Entropy reg disabled; policy collapses early | Change to `- 0.01 * entropy_loss` |
| Progressive task limit on both conditions | Cell 6 | Both students see identical curriculum | Use `np.random.randint(0, 10)` for both |
| Teacher REINFORCE update missing | Cell 6 | Teacher weights never update; shaping is random | Add full REINFORCE block (see above) |
| `logs_out`, `exp_a`, `exp_b` never initialized | Cell 6 | NameError on export | Initialize before calling train_loop() |
| Per-task success tracking missing | Cell 6 | Teacher reward signal is global, not causal | Add per_task_success deques |
| Teacher uses global task-9 delta as reward | Cell 6 | Teacher can't attribute which task caused improvement | Switch to per-task delta |
| No task-9 eval loop after each curriculum step | Cell 6 | Convergence detection broken | Add 10-episode task-9 eval per step |
| Duplicate eval cells (Cell 8 and Cell 9) | Cells 8–9 | Confusion, undefined vars | Delete Cell 8, keep Cell 9 |
| ONNX export missing entirely | — | Frontend cannot load models | Add Cell 10 with onnx export |
| `teacher_lambda = 0.3` | Cell 0 | Gap too small to measure (A=2581, B=2582) | Change to `0.7` |