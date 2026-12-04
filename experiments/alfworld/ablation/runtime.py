"""Run an ALFWorld episode with the fixed single-run ablation protocol."""
import contextlib
import csv
import importlib.util
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

from clear_ablation_core import CONFIGS, ClearController, ObservableState, digest

HERE = Path(__file__).resolve().parent
INPUTS = HERE / "inputs"
PROTOCOL = json.loads((INPUTS / "protocol.json").read_text())
SETTINGS = PROTOCOL["request_settings"]
MODEL = SETTINGS["model"]
SNAPSHOT = PROTOCOL["expected_snapshot"]
PAPER = PROTOCOL["paper_configurations"]


def load_agent(group):
    os.environ.update(ACTOR_MODEL=MODEL, EVALUATOR_MODEL=MODEL, ACT_VOTES="1")
    os.environ.pop("LLM_TEMPERATURE", None)
    # The L111 and L011 policy sources in the frozen inputs were identical.
    name = "L011" if group == "L111" else group if group in PAPER else "common"
    path = HERE / "agents" / (name + ".py")
    spec = importlib.util.spec_from_file_location("alfworld_policy_" + name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    temp.replace(path)


def append_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(value, ensure_ascii=False, default=str) + "\n")
        f.flush()


def read_jsonl(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()] if Path(path).exists() else []


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v for k, v in row.items()})


class InfrastructureError(RuntimeError):
    pass


class BudgetExceeded(RuntimeError):
    pass


class Meter:
    def __init__(self, path, identity, budget=None, calls=None, framing=None):
        import httpx, tiktoken
        from openai import OpenAI
        self.client = OpenAI(base_url=os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1",
            api_key=os.environ["OPENAI_API_KEY"], max_retries=0,
            timeout=httpx.Timeout(180, connect=30, read=180))
        self.encoding = tiktoken.get_encoding("o200k_base")
        self.path, self.identity = Path(path), identity
        self.budget, self.call_limit, self.framing = budget, calls, framing
        self.records, self.spent = [], 0

    def can_request_minimum(self):
        return (self.call_limit is None or len(self.records) < self.call_limit) and (
            self.budget is None or self.budget-self.spent >= SETTINGS["max_completion_tokens"]+512)

    def __call__(self, prompt, model=None, purpose="base_policy"):
        # Ignore legacy default arguments captured at import: all stages use GPT.
        encoded_input = len(self.encoding.encode(prompt))
        expected_input = encoded_input + self.framing if self.framing is not None else None
        reservation = (expected_input or encoded_input+64) + SETTINGS["max_completion_tokens"]
        if self.call_limit is not None and len(self.records) >= self.call_limit:
            raise BudgetExceeded("request limit")
        if self.budget is not None and self.spent+reservation > self.budget:
            raise BudgetExceeded("token reservation limit")
        record = {**self.identity, "request_index": len(self.records)+1,
                  "purpose": purpose, "requested_model": MODEL, "request_settings_hash": digest(SETTINGS),
                  "prompt_hash": digest(prompt), "encoded_input_tokens": encoded_input,
                  "reserved_tokens": reservation, "remaining_budget_before": None if self.budget is None else self.budget-self.spent,
                  "started_at": time.time(), "ok": False, "input_tokens": None,
                  "output_tokens": None, "total_tokens": None}
        start = time.monotonic()
        write_json(str(self.path)+".state.json",{"state":"in_flight","request":record})
        try:
            parts, usage, models, response_id = [], None, set(), None
            with self.client.chat.completions.create(messages=[{"role": "user", "content": prompt}], **SETTINGS) as stream:
                for chunk in stream:
                    if chunk.model:
                        models.add(chunk.model)
                    if chunk.id:
                        response_id = chunk.id
                    if chunk.choices and chunk.choices[0].delta.content:
                        parts.append(chunk.choices[0].delta.content)
                    if chunk.usage:
                        usage = chunk.usage
            raw = "".join(parts)
            record.update(response_id=response_id, response_models=sorted(models), response=raw)
            if usage:
                record.update(input_tokens=usage.prompt_tokens, output_tokens=usage.completion_tokens,
                              total_tokens=usage.total_tokens, usage=usage.model_dump())
                self.spent += usage.total_tokens
            if not models or not models <= {MODEL, SNAPSHOT}:
                raise InfrastructureError("unexpected response model")
            if usage is None or any(v is None for v in (usage.prompt_tokens, usage.completion_tokens, usage.total_tokens)):
                raise InfrastructureError("missing usage: formal budget comparison stopped")
            if expected_input is not None and usage.prompt_tokens != expected_input:
                raise InfrastructureError("provider input count no longer matches validated tokenizer framing")
            if usage.completion_tokens > SETTINGS["max_completion_tokens"] or usage.total_tokens != usage.prompt_tokens+usage.completion_tokens:
                raise InfrastructureError("output bound or usage arithmetic not honored")
            record["ok"] = True
            # Empty/invalid model outputs are behavior failures, not infrastructure
            # retry opportunities. The base agent or candidate parser sees the text.
            return raw.strip()
        except InfrastructureError as exc:
            record.update(error_type="InfrastructureError",error=str(exc))
            raise
        except Exception as exc:
            record.update(error_type=type(exc).__name__, status_code=getattr(exc, "status_code", None))
            raise InfrastructureError("GPT request failed: " + type(exc).__name__) from exc
        finally:
            record["elapsed_seconds"] = time.monotonic()-start
            record["remaining_budget_after"] = None if self.budget is None else self.budget-self.spent
            self.records.append(record)
            append_json(self.path, record)
            write_json(str(self.path)+".state.json",{"state":"settled","request_index":record["request_index"]})

    def close(self):
        self.client.close()


class MeasuredEnv:
    def __init__(self, env, state, event_path, identity):
        self.env, self.state, self.event_path, self.identity = env, state, event_path, identity
        self.physical_steps = self.think_steps = self.total_interactions = 0
        self.steps, self.score, self.success, self.done = [], 0.0, False, False

    def step(self, commands):
        action = commands[0]
        physical = not action.lower().strip().startswith("think:")
        if physical and self.physical_steps >= 60:
            raise BudgetExceeded("physical action limit")
        if self.total_interactions >= 120:
            raise BudgetExceeded("total interaction limit")
        self.total_interactions += 1
        if physical:
            self.physical_steps += 1
        else:
            self.think_steps += 1
        observations, scores, dones, info = self.env.step(commands)
        self.score, self.success, self.done = float(scores[0]), bool(info["won"][0]), bool(dones[0])
        row = {"action": action, "observation": observations[0], "physical": physical,
               "physical_step": self.physical_steps, "interaction": self.total_interactions,
               "score": self.score, "success": self.success, "done": self.done}
        self.steps.append(row)
        if physical:
            visible = self.state.update(action, observations[0], info.get("admissible_commands", [[]])[0], self.physical_steps)
            append_json(self.event_path, {**self.identity, "type": "state", **visible})
        return observations, scores, dones, info


def make_environment(agent, item, seed):
    import yaml
    from alfworld.agents.environment.alfred_tw_env import AlfredTWEnv
    config = yaml.safe_load(Path(agent.CONFIG_PATH).read_text())
    config["general"]["random_seed"] = seed
    config["dagger"]["training"]["max_nb_steps_per_episode"] = 120
    config["rl"]["training"]["max_nb_steps_per_episode"] = 120
    with contextlib.redirect_stdout(sys.stderr):
        builder = AlfredTWEnv(config, train_eval="eval_out_of_distribution")
        builder.game_files, builder.num_games = [item["gamefile"]], 1
        env = builder.init_env(batch_size=1)
    observations, info = env.reset()
    if info["extra.gamefile"][0] != item["gamefile"]:
        env.close()
        raise InfrastructureError("task identity mismatch")
    return env, observations[0], info


def fewshot_prompt(kind):
    shots = json.loads((INPUTS / "fewshot.json").read_text())["examples"][kind]
    text = ["Interact with a household to solve a task.", "Here are three fixed successful training demonstrations."]
    for i, row in enumerate(shots, 1):
        text.extend([f"Example {i}:", "Your task is to: " + row["goal"]])
        for step in row["trajectory"]:
            text.extend(["> " + step["action"], step["observation"]])
    return "\n".join(text) + "\nHere is the task.\n"


def compact(rows):
    excluded = {"state_history", "steps", "initial_observation", "record", "archive", "initial_info_admissible"}
    return [{k: v for k, v in row.items() if k not in excluded} for row in rows]


def episode(out_string, item, group, run_id, phase="formal", budget=None, calls=None, framing=None):
    out = Path(out_string)
    path = out / phase / group / f"run_{run_id}" / "tasks" / f"{item['index']:03d}"
    result_path = path / "result.json"
    if result_path.exists():
        return json.loads(result_path.read_text())
    path.mkdir(parents=True, exist_ok=True)
    identity = {"experiment_id": out.name, "config_id": group, "task_id": item["task_id"],
                "run_id": run_id, "phase": phase, "environment_seed": 1400+run_id,
                "model_seed": None, "model_seed_reason": "unsupported by frozen GPT request settings"}
    agent = load_agent(group)
    memory = agent.MemoryDB(str(INPUTS / "train_memory.jsonl"))
    attempts = []
    for attempt in (1, 2):
        prefix = path / f"attempt_{attempt}"
        api_artifact = Path(str(prefix)+".requests.jsonl")
        event_artifact = Path(str(prefix)+".events.jsonl")
        if not Path(str(prefix)+".json").exists() and (api_artifact.exists() or event_artifact.exists() or Path(str(api_artifact) + ".state.json").exists()):
            partial_api, partial_events = read_jsonl(api_artifact), read_jsonl(event_artifact)
            known = all(r.get("total_tokens") is not None for r in partial_api)
            partial = {**identity,"attempt":attempt,"infra_error":"interrupted process; original artifacts retained",
                       "termination":"infrastructure_interruption","api_calls":len(partial_api),
                       "total_tokens":None,
                       "reported_tokens_before_interruption":sum(r["total_tokens"] for r in partial_api) if known else None,
                       "missing_usage_reason":"in-flight request at interruption cannot be settled retrospectively",
                       "elapsed_seconds":sum(r.get("elapsed_seconds",0) for r in partial_api),
                       "last_recorded_physical_step":max((r.get("step",0) for r in partial_events),default=0)}
            write_json(str(prefix)+".json",partial)
        if Path(str(prefix) + ".json").exists():
            old = json.loads(Path(str(prefix) + ".json").read_text())
            if old.get("infra_error"):
                attempts.append(old)
                if any(reason in old["infra_error"] for reason in INTEGRITY_ERRORS):
                    raise InfrastructureError(old["infra_error"])
                continue
            # A completed attempt may have been persisted just before interruption.
            attempts.append(old)
            settle_result(result_path, old, attempts)
            return old
        env, initial, info = make_environment(agent, item, 1400+run_id)
        ob = "\n".join(initial.split("\n\n")[1:])
        goal, kind = agent.parse_task_desc(ob), agent.parse_kind_from_info(info)
        state = ObservableState(goal, agent.parse_target_object_type(goal), agent.parse_target_receptacle(goal), kind)
        state.update("", initial, info.get("admissible_commands", [[]])[0], step=0)
        event_path, api_path = Path(str(prefix)+".events.jsonl"), Path(str(prefix)+".requests.jsonl")
        measured = MeasuredEnv(env, state, event_path, identity)
        meter = Meter(api_path, {**identity, "attempt": attempt}, budget, calls, framing)
        agent.llm = meter
        modern = group in CONFIGS
        controller = ClearController(group, state, meter, memory, lambda e: append_json(event_path, {**identity, **e})) if modern else SimpleNamespace(enabled=group == "BASE", prompt=lambda: "", seed_evidence=lambda *a: None, observe=lambda **kw: None)
        flags = PAPER.get(group, (True, True, True))
        start, record, termination, infra = time.monotonic(), {}, None, None
        try:
            with Path(str(prefix)+".log").open("w", encoding="utf-8", buffering=1) as log, contextlib.redirect_stdout(log):
                _, _, _, record = agent.alfworld_run.__wrapped__(
                    env=measured, prompt=fewshot_prompt(kind), memory_db=memory, mode="eval",
                    to_print=True, ob=ob, info=info, max_physical_steps=60, memory_on_demand=True,
                    no_memory=not flags[1], disable_reflection=False,
                    no_hard_rules=group in PAPER, _recovery=controller,
                    semantic_recovery=flags[0], comparative_recovery=flags[1], feedback_recovery=flags[2])
            termination = "success" if measured.success else record.get("termination", "policy_or_environment_limit")
        except BudgetExceeded as exc:
            termination = "budget_censored:" + str(exc)
        except InfrastructureError as exc:
            infra, termination = str(exc), "infrastructure_error"
        except Exception as exc:
            infra, termination = "runner:"+type(exc).__name__+":"+str(exc)[:250], "infrastructure_error"
        finally:
            if modern:
                controller.finish(termination)
            meter.close()
            env.close()
        complete_usage = all(r["total_tokens"] is not None for r in meter.records)
        row = {**identity, "index": item["index"], "kind": kind, "instruction": goal,
               "attempt": attempt, "success": measured.success, "score": measured.score,
               "physical_steps": measured.physical_steps, "think_steps": measured.think_steps,
               "total_interactions": measured.total_interactions, "api_calls": len(meter.records),
               "input_tokens": sum(r["input_tokens"] for r in meter.records) if complete_usage else None,
               "output_tokens": sum(r["output_tokens"] for r in meter.records) if complete_usage else None,
               "total_tokens": meter.spent if complete_usage else None,
               "missing_usage_calls": sum(r["total_tokens"] is None for r in meter.records),
               "elapsed_seconds": time.monotonic()-start, "termination": termination, "infra_error": infra,
               "recovery_attempts": controller.attempts if modern else record.get("reflection_count"),
               "archive": controller.archive if modern else None,
               "initial_observation": initial, "initial_info_admissible": info.get("admissible_commands", [[]])[0],
               "state_history": state.history, "steps": measured.steps, "record": record}
        write_json(str(prefix)+".json", row)
        attempts.append(row)
        if infra is None:
            settle_result(result_path, row, attempts)
            return row
        if any(reason in infra for reason in INTEGRITY_ERRORS):
            raise InfrastructureError(infra)
    raise InfrastructureError("episode remains missing after one infrastructure rerun: " + str(attempts[-1]["infra_error"]))

INTEGRITY_ERRORS = ("missing usage", "tokenizer", "output bound", "unexpected response model")


def settle_result(path, row, attempts):
    complete = all(r["total_tokens"] is not None for r in attempts)
    row.update(infrastructure_attempts=len(attempts) - 1,
               all_attempt_api_calls=sum(r["api_calls"] for r in attempts),
               all_attempt_tokens=sum(r["total_tokens"] for r in attempts) if complete else None,
               all_attempt_elapsed_seconds=sum(r["elapsed_seconds"] for r in attempts))
    write_json(path, compact([row])[0])
