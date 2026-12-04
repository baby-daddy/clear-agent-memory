"""Spider CLEAR episode with run-scoped memory and a strict turn cap."""
import time
from datetime import datetime, timezone

import react_prompt as baseline
from policy import MeasuredPolicy, usage_totals
from results import write_json
from sql_answer_flow import ACTION_GUIDANCE, SQLAnswerFlow, initial_answer_prompt, observe_answer_loss
from sql_memory import (
    MEMORY_POLICY_VERSION, SQLLossEvaluator, build_system_prompt,
    format_initial_memory, format_recovery_memory, learn_episode,
)
from tools.spider_sqlite_env import SpiderSQLiteEnv

LOSS_THRESHOLD = 0.75


class FullPolicy(MeasuredPolicy):
    query = ''

    def _payload(self, prompt, turn, token_key):
        payload = super()._payload(prompt, turn, token_key)
        payload['messages'][0]['content'] = build_system_prompt(self.query) + ACTION_GUIDANCE
        return payload


def run_episode(task_id, order, run_dir, memory_db, policy, data_path, sqlite_root, max_turns, demonstrations, *, learn_memory=False):
    episode_dir = run_dir / 'episodes'
    episode_dir.mkdir(parents=True, exist_ok=True)
    env = SpiderSQLiteEnv(data_path=data_path,
                         sqlite_root=sqlite_root, work_root=run_dir / 'db_work')
    started = time.perf_counter()
    started_utc = datetime.now(timezone.utc).isoformat()
    history, trajectory = [], []
    reward, error = None, None
    info = {}
    done = False
    flow = None
    loss_evaluator = SQLLossEvaluator()
    reflected_stalls = set()
    monitor = None
    initial_memories = []
    try:
        env.reset(task_id)
        policy.query = env.query
        prompt = initial_answer_prompt(env.query, demonstrations)
        initial_memories = memory_db.retrieve(env.query, env.current_db, top_k=2)
        prompt += format_initial_memory(initial_memories)
        flow = SQLAnswerFlow(env, max_turns=max_turns)
        monitor = flow.monitor
        for turn in range(1, max_turns + 1):
            forced, automatic_reason = flow.forced_action(turn)
            response = (f'Thought {turn}: Finalize the selected answer.\nAction {turn}: {forced.render()}'
                        if forced else policy.next(prompt + flow.feedback_prompt(turn), turn))
            step = flow.step(response, turn, automatic_reason=automatic_reason)
            action, observation = step['action'], step['observation']
            step_reward, done, valid = step['reward'], step['done'], step['valid_action']
            info, issues = step['info'], step['validation_issues']
            forced_submit = step['forced_submit']
            schema_update, c_event = step['schema_update'], step['C_event']
            thought = response.strip().splitlines()[0] if response.strip() else f'Thought {turn}:'
            ob = baseline.truncate_observation(observation)
            shown = action if action == 'submit' else f"{step['action_kind']}[{action}]"
            prompt += f'{thought}\nAction {turn}: {shown}\nObservation {turn}: {ob}\n'
            if schema_update:
                prompt += monitor.prompt_update()
            trajectory.append((action, str(ob)))
            trajectory = trajectory[-4:]
            loss, reasons = observe_answer_loss(loss_evaluator, step, turn=turn, max_turns=max_turns)
            stall_signature = tuple(item[0].strip().lower() for item in trajectory[-2:])
            triggered = not done and turn < max_turns and loss > LOSS_THRESHOLD and stall_signature not in reflected_stalls
            memories = []
            if triggered:
                memories = memory_db.retrieve(env.query, env.current_db, top_k=2)
                prompt += format_recovery_memory(memories, trajectory, reasons)
                reflected_stalls.add(stall_signature)
            history.append({'turn': turn, 'response': response, 'action': action,
                            'observation': ob, 'valid_action': valid, 'reward': step_reward,
                            'forced_submit': forced_submit, 'validation_issues': issues,
                            'schema_update': bool(schema_update),
                            **{key: step[key] for key in ('action_kind', 'requested_action_kind', 'forced_answer',
                                                         'automatic_reason', 'candidate_updated', 'executed')},
                            'loss': loss, 'loss_reasons': reasons,
                            'A_triggered': triggered, 'C_event': c_event, 'result_columns': info.get('result_columns'),
                            'stall_signature': list(stall_signature),
                            'memory_injected': triggered, 'retrieved_memories': [
                                {k: m.get(k) for k in ('database', 'task_id', 'query', 'successful_sql')} for m in memories]})
            if done:
                reward = float(step_reward)
                if info.get('gold_error'):
                    raise RuntimeError('Gold evaluation failed: ' + info['gold_error'])
                break
        if not done:
            # Keep C's blocked-at-budget outcome inside the same strict
            # cap (no extra environment action after the last turn).
            assert history[-1]['forced_submit'] and history[-1]['validation_issues']
            reward = 0.0
        assert reward is not None and len(history) <= max_turns
    except Exception as exc:
        error, reward = str(exc), None
    finally:
        env.close()
    result = {'sample_order': order, 'task_id': task_id, 'query': env.query, 'db': env.current_db,
              'hardness': env.records[task_id].get('hardness'), 'model': policy.model,
              'status': 'completed' if error is None else 'error', 'error': error,
              'reward': reward, 'success': None if reward is None else int(abs(reward - 1) < 1e-8),
              'turns': len(history), 'elapsed_seconds': time.perf_counter() - started,
              'started_utc': started_utc, 'finished_utc': datetime.now(timezone.utc).isoformat(),
              **usage_totals(getattr(policy, 'calls', [])), 'scoring': info,
              'turn_history': history, 'final_sql': flow.candidate_sql if flow else '',
              'answer_flow': flow.report() if flow else None,
              'terminal_status': 'submitted' if done else 'budget_exhausted_submit_blocked',
              'memory_policy_version': MEMORY_POLICY_VERSION,
              'initial_memories': [{k: m.get(k) for k in ('database', 'task_id', 'query', 'successful_sql')}
                                   for m in initial_memories],
              'initial_memory_injected': bool(initial_memories),
              'memory_injections': int(bool(initial_memories)) + sum(h['memory_injected'] for h in history),
              'retrieved_memory_count': len(initial_memories) + sum(len(h['retrieved_memories']) for h in history),
              'C_verification': monitor.verification_report() if monitor else None,
              'verified_corrections': monitor.verification_report()['verified_corrections'] if monitor else 0,
              'submit_blocks': sum(bool(h['validation_issues']) for h in history)}
    record_path = episode_dir / f'{task_id:04d}.json'
    if learn_memory:
        result['memory_learning'] = learn_episode(memory_db, result, source=record_path.name)
    write_json(record_path, result)
    return result
