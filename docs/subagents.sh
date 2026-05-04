codex exec \
  -m gpt-5.5 \
  --yolo \
  -c 'model_reasoning_effort="xhigh"' \
  "$(cat <<'PROMPT'
You are working on the empirical extensions plan in:

docs/section3_empirical_extensions_plan.md

Goal:
Implement the plan carefully, but do not treat it as one monolithic task. I want equal attention to every empirical extension and I do not want later steps to receive less effort because the context is filled by earlier work.

Important subagent constraint:
When spawning subagents, use full-history forked agents only if you omit agent_type, model, and reasoning_effort. The subagents must inherit the parent model and reasoning effort. Do not set model, agent_type, or reasoning_effort in any SpawnAgent call.

Workflow:

1. First, spawn one inherited full-history subagent per main point in the plan:
   - Agent A: Point 5, observed alpha distribution
   - Agent B: Point 1, event-level theory vs realized profit
   - Agent C: Point 3, net profit after gas only
   - Agent D: Point 2A, tick-crossing diagnostics only
   - Agent E: Point 4, slippage calldata coverage/subsample analysis

2. These subagents must be read-only. They must inspect the repository, relevant CSV schemas, existing scripts, and theory functions, but must not modify files.

3. Each subagent must return:
   - exact input files used;
   - required columns and whether they exist;
   - proposed output files;
   - implementation risks;
   - validation checks;
   - minimal code structure;
   - whether the point is ready to implement now.

4. Wait for all subagents. Then synthesize their reports into a dependency-aware implementation order.

5. After synthesis, implement sequentially, one point at a time, in this order unless the subagent reports prove a different order is necessary:
   1. Point 5: observed alpha distribution
   2. Point 1: event-level theory vs realized profit
   3. Point 3: gas-only net profit
   4. Point 2A: tick-crossing diagnostics
   5. Point 4: slippage coverage/subsample
   6. Point 2B: full tick-aware replay only if diagnostics justify it

6. For each implemented point:
   - create one script or a small number of focused functions;
   - write one event-level CSV in mev_out/;
   - do not create paper figures until the output has passed validation;
   - run the script;
   - inspect summary statistics;
   - check units and signs;
   - report generated files and unresolved assumptions;
   - stop before moving to the next point.

7. Never mix:
   - gross AMM profit;
   - net profit after gas;
   - net profit after bribe;
   - theoretical ceilings;
   - event-level predictions.

8. Do not implement bribe estimation in v1.
9. Do not use mev_out/slippage.csv as empirical evidence because it is empty.
10. Do not do full tick-aware replay unless Point 2A shows that tick crossing materially explains residuals.

Before editing code, begin with the read-only subagent phase.
PROMPT
)"
