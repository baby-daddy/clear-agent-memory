"""Measured Spider ReAct episode with a strict turn cap."""
from datetime import datetime, timezone
import time

import react_prompt as baseline
from policy import usage_totals
from sqlite_sql.env import ACTION_EXEC
from tools.spider_sqlite_env import SpiderSQLiteEnv
from results import write_json

def run_episode(task_id, order, run_dir, policy, data_path, sqlite_root, max_turns, demonstrations):
    episode_dir = run_dir / 'episodes'
    episode_dir.mkdir(parents=True, exist_ok=True)
    env = SpiderSQLiteEnv(data_path=data_path,
                         sqlite_root=sqlite_root, work_root=run_dir / 'db_work')
    started = time.perf_counter()
    started_utc = datetime.now(timezone.utc).isoformat()
    history = []
    reward = None
    info = {}
    error = None
    try:
        env.reset(task_id)
        prompt = baseline.initial_prompt(env.query, demonstrations)
        for turn in range(1, max_turns + 1):
            # submit is an environment turn in the original baseline. Reserve
            # the final allowed turn for its existing automatic submission.
            forced_submit = turn == max_turns
            if forced_submit:
                thought_action = f'Thought {turn}: Turn budget reached.\nAction {turn}: submit'
            else:
                thought_action = policy.next(prompt, turn)
            action, is_code = baseline.parse_react_action(thought_action)
            thought = thought_action.strip().splitlines()[0] if thought_action.strip() else f'Thought {turn}:'
            if not is_code:
                observation, step_reward, done, valid = 'Error executing query: Your last `execute` action did not contain SQL code', 0.0, False, False
                info = {ACTION_EXEC: False}
            else:
                observation, step_reward, done, info = env.step(action)
                valid = bool(info.get(ACTION_EXEC, True))
            ob = baseline.truncate_observation(observation)
            shown = action if action == 'submit' else f'execute[{action}]'
            prompt += f'{thought}\nAction {turn}: {shown}\nObservation {turn}: {ob}\n'
            history.append({'turn': turn, 'response': thought_action, 'action': action,
                            'observation': ob, 'valid_action': valid, 'reward': step_reward,
                            'forced_submit': forced_submit})
            if done:
                reward = float(step_reward)
                if info.get('gold_error'):
                    raise RuntimeError('Gold evaluation failed: ' + info['gold_error'])
                break
        assert reward is not None and len(history) <= max_turns
    except Exception as exc:
        error = str(exc)
        reward = None
    finally:
        env.close()
    elapsed = time.perf_counter() - started
    result = {'sample_order': order, 'task_id': task_id, 'query': env.query, 'db': env.current_db,
              'hardness': env.records[task_id].get('hardness'), 'model': policy.model,
              'status': 'completed' if error is None else 'error', 'error': error,
              'reward': reward, 'success': None if reward is None else int(abs(reward - 1) < 1e-8),
              'turns': len(history), 'elapsed_seconds': elapsed, 'started_utc': started_utc,
              'finished_utc': datetime.now(timezone.utc).isoformat(),
              **usage_totals(getattr(policy, 'calls', [])), 'scoring': info,
              'turn_history': history,
              'final_sql': next((h['action'] for h in reversed(history) if h['action'] != 'submit'), '')}
    write_json(episode_dir / f'{task_id:04d}.json', result)
    return result
