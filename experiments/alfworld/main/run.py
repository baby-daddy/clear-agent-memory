#!/usr/bin/env python3
"""ALFWorld planning, action selection, memory retrieval and recovery."""
from __future__ import annotations

import os
import re
import sys
import json
import time
import argparse
import collections
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


from pathlib import Path

ALFWORLD_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ALFWORLD_ROOT))

from lcr_recovery import (
    RecoveryController, add_recovery_arguments, configure_recovery,
    get_recovery_config, file_hash, digest,
)



# ==================== 1. 基础配置：双端点（云端大模型 + 本地小模型） ====================

ACTOR_MODEL = os.getenv("ACTOR_MODEL") or os.getenv("OPENAI_MODEL") or "gpt-5-mini"
EVALUATOR_MODEL = os.getenv("EVALUATOR_MODEL") or ACTOR_MODEL

OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1"
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# 本地 Ollama（Evaluator 小模型）：默认 localhost:11434，OpenAI 兼容端点 /v1
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
# 若 EVALUATOR_MODEL 以该前缀开头（如 "ollama:qwen2.5:3b"），强制走本地 Ollama；
# 否则若 EVALUATOR_MODEL 恰好等于某个本地模型名（通过 OLLAMA_EVALUATOR_MODELS 逗号列表声明），也走本地。
OLLAMA_EVALUATOR_MODELS = {
    m.strip() for m in os.getenv("OLLAMA_EVALUATOR_MODELS", "qwen2.5:3b,qwen2.5:1.5b,qwen3:4b").split(",") if m.strip()
}

CONFIG_PATH = os.getenv("ALFWORLD_CONFIG", str(ALFWORLD_ROOT / "assets/base_config.yaml"))

# 可选温度控制（默认不传，保持原行为；设 LLM_TEMPERATURE=0.2 等启用低温度评测）
LLM_TEMPERATURE: Optional[float] = None
_temp_env = os.getenv("LLM_TEMPERATURE", "").strip()
if _temp_env:
    try:
        LLM_TEMPERATURE = float(_temp_env)
    except ValueError:
        LLM_TEMPERATURE = None

# v8: Act 阶段多数投票次数（默认 1 关闭；设 ACT_VOTES=3 启用自洽性采样，
# 压制 temperature 采样带来的边界任务翻转）
ACT_VOTES = 1
try:
    ACT_VOTES = max(1, int(os.getenv("ACT_VOTES", "1")))
except ValueError:
    ACT_VOTES = 1

# v8: 某些代理/模型（如 gpt-5-mini）可能拒收 temperature 参数；
# 首次失败后置 True，后续调用不再携带该参数（避免每次双重延迟）。
TEMP_PARAM_UNSUPPORTED = False

client_remote: Optional[OpenAI] = None
client_local: Optional[OpenAI] = None

# 全局统计：API 调用次数 / Token 使用量（按 episode 快照差值计算每任务用量）
API_CALL_COUNT = 0
TOTAL_TOKENS = 0


def init_client() -> None:
    from openai import OpenAI
    global client_remote, client_local
    if client_remote is None:
        if not OPENAI_API_KEY:
            raise RuntimeError(
                "Missing OPENAI_API_KEY. 请先设置：\n"
                "  Set OPENAI_API_KEY in the process environment.\n"
            )
        client_remote = OpenAI(
            base_url=OPENAI_BASE_URL,
            api_key=OPENAI_API_KEY,
        )
    if client_local is None:
        client_local = OpenAI(
            base_url=OLLAMA_BASE_URL,
            api_key="ollama",  # 本地端点不需要真实 key
        )


def is_local_model(model: str) -> bool:
    """判断该模型是否走本地 Ollama。"""
    if not model:
        return False
    if model.startswith("ollama:"):
        return True
    return model in OLLAMA_EVALUATOR_MODELS


def llm(prompt: str, model: str = ACTOR_MODEL) -> str:
    """
    参考你的可运行代码：简单调用，不强行传 max_tokens / temperature。
    这样可以避免部分 OpenAI-compatible 代理接口因为参数不兼容而空输出。
    同时统计 API 调用次数与 token 用量（全局计数器）。

    双端点路由：
    - model 命中 is_local_model()（如 qwen2.5:3b）→ 走本地 Ollama（不计 API 调用次数/tokens）
    - 否则 → 走云端 OpenAI-compatible endpoint（计入 API 调用次数/tokens）
    """
    global API_CALL_COUNT, TOTAL_TOKENS, TEMP_PARAM_UNSUPPORTED
    init_client()
    try:
        messages = [{"role": "user", "content": prompt}]
        local = is_local_model(model)
        client = client_local if local else client_remote
        kwargs: Dict[str, Any] = {"model": model, "messages": messages, "stream": False}
        if LLM_TEMPERATURE is not None and not TEMP_PARAM_UNSUPPORTED:
            kwargs["temperature"] = LLM_TEMPERATURE
        try:
            API_CALL_COUNT += 1
            response = client.chat.completions.create(**kwargs)
        except Exception as e_param:
            # v8: 代理可能不接受 temperature（gpt-5-mini 常见）——去掉参数重试一次，
            # 并永久降级（后续调用直接不带 temperature），避免每步双重延迟。
            if "temperature" in kwargs:
                print(f"[v8] ⚠️ 端点拒收 temperature 参数（{type(e_param).__name__}），降级为默认采样")
                TEMP_PARAM_UNSUPPORTED = True
                kwargs.pop("temperature")
                API_CALL_COUNT += 1
                response = client.chat.completions.create(**kwargs)
            else:
                raise
        try:
            usage = getattr(response, "usage", None)
            if usage is not None:
                TOTAL_TOKENS += int(getattr(usage, "total_tokens", 0) or 0)
        except Exception:
            pass
        content = response.choices[0].message.content or ""
        return content.strip()
    except Exception as e:
        print(f"Model request failed ({model}): {type(e).__name__}")
        return ""


# ==================== 2. ALFWorld 环境与工具函数 ====================

TASK_PREFIXES = {
    "pick_and_place": "put",
    "pick_clean_then_place": "clean",
    "pick_heat_then_place": "heat",
    "pick_cool_then_place": "cool",
    "look_at_obj": "examine",
    "pick_two_obj": "puttwo",
}


def make_env(split: str, batch_size: int = 1, max_episode_steps: Optional[int] = None) -> Any:
    import yaml
    from alfworld.agents.environment.alfred_tw_env import AlfredTWEnv

    with open(CONFIG_PATH, "r", encoding="utf-8") as reader:
        config = yaml.safe_load(reader)
    if get_recovery_config().mode != "legacy":
        config.setdefault("general", {})["random_seed"] = get_recovery_config().environment_seed

    if max_episode_steps is not None:
        # 专家 env 专用：agent 的 think/act 交替不会打到 50 步上限（agent 由
        # max_physical_steps 提前终止），但专家 rollout 是纯物理步、需要更大
        # 预算完成搜索密集型任务（对齐 config 的 expert_timeout_steps=150）。
        config["dagger"]["training"]["max_nb_steps_per_episode"] = max_episode_steps

    env = AlfredTWEnv(config, train_eval=split)
    env = env.init_env(batch_size=batch_size)
    return env


def process_ob(ob: str) -> str:
    if ob.startswith("You arrive at loc "):
        ob = ob[ob.find(". ") + 2:]
    return ob


def get_admissible(info: Dict[str, Any], allow_examine: bool = False) -> List[str]:
    """
    默认和你的参考代码一样过滤 examine，减少无意义 examine。
    但 look_at_obj 任务必须允许 examine，所以传 allow_examine=True。
    """
    if isinstance(info, dict):
        if (
            "admissible_commands" in info
            and isinstance(info["admissible_commands"], list)
            and len(info["admissible_commands"]) > 0
        ):
            ac = info["admissible_commands"][0]
            if isinstance(ac, list):
                if allow_examine:
                    return [a for a in ac if isinstance(a, str)]
                return [
                    a for a in ac
                    if not (isinstance(a, str) and a.lower().startswith("examine "))
                ]
    return []


def parse_task_desc(ob: str) -> str:
    if "Your task is to: " in ob:
        return ob.split("Your task is to: ", 1)[1].split("\n", 1)[0].strip()
    return ob.split("\n", 1)[0].strip()


def parse_target_object_type(task_desc: str) -> str:
    """从任务描述提取目标物体类型（cup/mug/pillow/...）。

    ALFWorld 任务描述固定句式:
      "heat some mug and put it in coffeemachine"   -> mug
      "put a hot cup in shelf"                      -> cup
      "look at pillow under the desklamp"           -> pillow
      "put two cellphones in cabinet"               -> cellphone
    """
    if not task_desc:
        return ""
    m = re.search(
        r"\b(?:some|two|an?|the|at)\s+(?:(?:hot|cold|cool|clean)\s+)?([a-z]+)",
        task_desc.lower(),
    )
    t = m.group(1) if m else ""
    # 复数还原：按 ALFWorld 真实物体类型集合验证（cellphones->cellphone, potatoes->potato, pens->pen）
    ALFWORLD_OBJECTS = {
        "alarmclock", "apple", "book", "bowl", "bread", "cd", "cellphone",
        "cloth", "creditcard", "cup", "desklamp", "dishsponge", "egg",
        "floorlamp", "fork", "glass", "keychain", "knife", "ladle", "laptop",
        "lettuce", "mug", "newspaper", "pan", "pencil", "pen", "pillow",
        "plate", "potato", "remotecontrol", "shelflamp", "soapbar", "spoon",
        "statue", "tomato", "vase", "watch",
    }
    if t in ALFWORLD_OBJECTS:
        return t
    # 尝试去掉 s / es 后匹配
    for cand in (t[:-1] if t.endswith("s") else "", t[:-2] if t.endswith("es") else ""):
        if cand in ALFWORLD_OBJECTS:
            return cand
    return t


# ALFWorld 容器/位置类型集合（用于结构化 receptacle 字段提取与检索加权）
ALFWORLD_RECEPTACLES = {
    "cabinet", "countertop", "coffeemachine", "coffeetable", "drawer", "dresser",
    "fridge", "garbagecan", "microwave", "sinkbasin", "stoveburner", "toaster",
    "shelf", "diningtable", "sidetable", "desk", "bed", "armchair", "sofa",
    "toilet", "bathtubbasin", "safe", "laundryhamper", "handtowelholder",
    "towelholder", "cart", "desklamp", "floorlamp", "ottoman", "tvstand",
    "bookshelf", "sink",
}

# E1/E2: receptacle 语义集合。
# 只有这些容器需要/允许 open/close；其余表面型位置到达后即可直接观察内容。
OPENABLE_RECEPTACLES = {
    "cabinet", "drawer", "fridge", "microwave", "safe",
}

SURFACE_RECEPTACLES = ALFWORLD_RECEPTACLES - OPENABLE_RECEPTACLES

# 供 regex 动态拼接（word 边界 + 集合名匹配，避免 desk 误匹配 desklamp）
_ALFWORLD_RECEPTACLE_RX = "|".join(re.escape(r) for r in sorted(ALFWORLD_RECEPTACLES, key=len, reverse=True))


def parse_target_receptacle(task_desc: str) -> str:
    """从任务描述提取目标容器/位置类型（P0 结构化 schema）。

    ALFWorld 任务句式:
      "heat some mug and put it in coffeemachine"  -> coffeemachine
      "put some pillow on armchair"                -> armchair
      "put two cellphones in cabinet"              -> cabinet
      "look at pillow under the desklamp"          -> desklamp
    """
    if not task_desc:
        return ""
    t = task_desc.lower()
    # 先匹配 in/on/into/onto（put 类任务的目标容器）
    m = re.search(r"\b(?:in|on|into|onto)\s+(?:the\s+)?([a-z]+)", t)
    if m and m.group(1) in ALFWORLD_RECEPTACLES:
        return m.group(1)
    # look_at 类：under/with the desklamp（灯是任务目标位置）
    m = re.search(r"\b(?:under|with)\s+(?:the\s+)?([a-z]+)", t)
    if m and m.group(1) in ALFWORLD_RECEPTACLES:
        return m.group(1)
    return ""


def parse_kind_from_info(info: Dict[str, Any]) -> str:
    try:
        gamefile = info["extra.gamefile"][0]
        name = "/".join(gamefile.split("/")[-3:-1])
    except Exception:
        return "unknown"

    for kind in TASK_PREFIXES:
        if name.startswith(kind):
            return kind
    return "unknown"


def parse_name_from_info(info: Dict[str, Any]) -> str:
    try:
        return "/".join(info["extra.gamefile"][0].split("/")[-3:-1])
    except Exception:
        return "unknown"


# ==================== 3. 简单 MemoryDB ====================

def safe_json_loads(line: str) -> Optional[Dict[str, Any]]:
    try:
        return json.loads(line)
    except Exception:
        return None


class MemoryDB:
    def __init__(self, path: str):
        self.path = path
        self.items: List[Dict[str, Any]] = []
        self.load()

    def load(self) -> None:
        self.items = []
        if not os.path.exists(self.path):
            return

        with open(self.path, "r", encoding="utf-8") as f:
            for line in f:
                item = safe_json_loads(line.strip())
                if item and item.get("success", 0) == 1:
                    self.items.append(item)

    def append(self, item: Dict[str, Any]) -> None:
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
        self.items.append(item)

    @staticmethod
    def tokenize(text: str) -> set:
        text = (text or "").lower()
        text = re.sub(r"[^a-z0-9_ ]+", " ", text)
        return {t for t in text.split() if len(t) >= 3}

    def retrieve(self, goal: str, kind: str, top_k: int = 2, same_kind_only: bool = False) -> List[Dict[str, Any]]:
        if not self.items:
            return []

        # 默认允许跨 kind 检索（规划 hint 泛化）；对比反思场景传 same_kind_only=True，
        # 避免 heat 任务检索到 clean 任务的"成功轨迹"作为对比基准（有毒记忆源）。
        pool = [it for it in self.items if it.get("kind") == kind] if same_kind_only else self.items
        if not pool:
            return []

        q_tokens = self.tokenize(goal)
        # P0: 结构化检索键——从查询目标提取 object/receptacle 类型，参与层级加权。
        # 旧条目无这些字段时自动跳过（向后兼容）。
        q_object = parse_target_object_type(goal)
        q_receptacle = parse_target_receptacle(goal)
        scored = []

        for item in pool:
            score = 0.0

            # P0 层级匹配权重（报告版）：
            #   L1 kind+object+recep = 18（精确命中）
            #   L2 kind+object       = 13（物体相同，规则 90% 可套用）
            #   L3 kind+recep        =  8
            #   L4 kind only         =  3（降级兜底，不再 +10 霸榜）
            #   L5 跨 kind 同 object  = 10+Jaccard（可击败同 kind 无关记忆）
            # 旧公式 kind 二元 +10 使所有同类记忆平起平坐、真实区分只靠 goal 停用词
            # 重合（"heat egg" vs "heat mug" 的重合是 heat/some/and/put/it/in）。
            if item.get("kind") == kind:
                score += 3.0

            if q_object and item.get("object") == q_object:
                score += 10.0
            if q_receptacle and item.get("receptacle") == q_receptacle:
                score += 5.0

            item_tokens = self.tokenize(item.get("goal", ""))
            overlap = len(q_tokens & item_tokens)
            union = max(1, len(q_tokens | item_tokens))
            score += 8.0 * overlap / union

            score += float(item.get("quality", 0.0)) * 2.0
            score -= 0.03 * float(item.get("steps", 0))

            scored.append((score, item))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [item for score, item in scored[:top_k] if score > 0]

    def __len__(self) -> int:
        return len(self.items)


def format_memory_for_prompt(memories: List[Dict[str, Any]]) -> str:
    """
    Memory 注入（P0 改造）：
    - 新 schema 条目（含 rule 字段）：渲染确定性约束行——形态对齐 prompt 手写硬规则，
      是实测最有效的注入方式（自由文本 insight 无法改变 LLM 行为）。
    - 旧条目：保留原格式（Goal/Insight/Plan/Key steps），向后兼容。
    """
    if not memories:
        return ""

    chunks = []
    for i, m in enumerate(memories, 1):
        rule_text = rule_to_text(m.get("rule") or {})
        if rule_text:
            chunks.append(f"Memory {i} (kind={m.get('kind', '')}):\n{rule_text}")
            continue

        # 旧 schema 兼容路径
        plan = m.get("subtasks") or m.get("plan") or []
        if isinstance(plan, list):
            plan_text = " -> ".join(plan[:6])
        else:
            plan_text = str(plan)

        traj = m.get("trajectory", [])
        traj_lines = []
        for step in traj[:4]:
            if isinstance(step, dict):
                a = step.get("action", "")
                o = step.get("observation", "")
            else:
                a, o = step if len(step) >= 2 else ("", "")
            traj_lines.append(f"Act: {a} | Obs: {o}")

        chunks.append(
            f"Memory {i}: Goal: {m.get('goal', '')}\n"
            f"Insight: {m.get('insight', '')}\n"
            f"Plan: {plan_text}\n"
            f"Key steps:\n" + "\n".join(traj_lines)
        )

    return "\n\n".join(chunks)


def summarize_success_insight(goal: str, kind: str, subtasks: List[str], trajectory: List[Dict[str, str]]) -> str:
    traj_str = "\n".join([f"Act: {x['action']} | Obs: {x['observation']}" for x in trajectory[:20]])
    prompt = (
        f"Task: {goal}\n"
        f"Task type: {kind}\n"
        f"Subtasks: {subtasks}\n"
        f"Successful trajectory:\n{traj_str}\n\n"
        f"Summarize ONE simple transferable rule for future ALFWorld tasks.\n"
        f"Start exactly with 'I MUST'. One sentence only."
    )
    out = llm(prompt, model=ACTOR_MODEL).strip()
    if not out:
        return "I MUST follow the required action order and use only admissible actions."
    if not out.startswith("I MUST"):
        out = "I MUST " + out
    return out.split("\n")[0].strip()


def compute_quality(success: int, steps: int, invalid_count: int, reflection_count: int) -> float:
    if not success:
        return 0.0
    q = 1.0
    q -= min(0.4, steps / 120.0 * 0.25)
    q -= min(0.3, invalid_count * 0.05)
    q -= min(0.2, reflection_count * 0.03)
    return max(0.0, round(q, 4))


# ==================== 3.5 P0: 专家轨迹补全 + 结构化规则（细胞级记忆） ====================

def clean_trajectory(traj: List[Dict[str, str]]) -> List[Dict[str, str]]:
    """轨迹清洗：去掉连续重复动作与无效动作，压缩成最小有效序列。

    - 连续重复（如连续 heat / examine）→ 只保留首个
    - 无效动作（Nothing happens / You can't ...）→ 跳过
    专家轨迹含搜索噪声（shelf 1→5→2 乱逛），agent 轨迹含死循环残留，
    清洗后注入 LLM 的才是"有效动作序列"。
    """
    if not traj:
        return traj
    cleaned = []
    last_action = None
    for step in traj:
        if isinstance(step, dict):
            action = (step.get("action") or "").strip()
            obs = (step.get("observation") or "")
        else:
            action = (step[0] if len(step) >= 1 else "").strip()
            obs = step[1] if len(step) >= 2 else ""
        obs_l = obs.lower()
        if any(x in obs_l for x in ["nothing happens", "you can't", "you cannot", "not possible"]):
            continue
        if action and action == last_action:
            continue
        cleaned.append(step)
        last_action = action
    return cleaned


def expert_rollout(env: Any, info: Dict[str, Any], max_steps: int = 50) -> Tuple[List[Dict[str, str]], int]:
    """专家轨迹补全：在已 reset 的 env 上，用 handcoded expert 的 expert_plan 逐步执行。

    前提（已实测验证）：
    - train split 的 env 自带 AlfredExpert wrapper，reset 后 info["extra.expert_plan"] 可用
    - 初始 expert_plan = [["look"]]（batch 维度嵌套），每次 step 后自动更新为专家下一步
    - 该 env 已 reset 到目标 game 的初始状态（由调用方保证同步）

    返回 (轨迹, won)。轨迹只含物理动作（专家不 think），可直接作为 exemplar 入库。
    """
    traj: List[Dict[str, str]] = []
    won = 0
    last_action = None
    repeat_count = 0
    for _ in range(max_steps):
        plan = info.get("extra.expert_plan") or []
        action = plan[0][0] if plan and plan[0] else "look"
        try:
            observation, reward, done, info = env.step([action])
        except Exception as e:
            # handcoded expert 偶发 Timeout / IndexError（历史日志已证明）
            print(f"[Expert] ⚠️ 专家 rollout 环境异常: {str(e)[:150]}")
            break
        obs = process_ob(observation[0])
        won = int(info["won"][0]) if info.get("won") else 0
        done_flag = bool(done[0]) if done else False
        traj.append({"action": action, "observation": obs})
        if won or done_flag:
            break
        # 卡死检测：专家连续重复同一动作（实测某 pick_two game 上专家反复 'look'）
        if action == last_action:
            repeat_count += 1
        else:
            repeat_count = 0
            last_action = action
        if repeat_count >= 10:
            print(f"[Expert] ⚠️ 专家连续重复 '{action}' {repeat_count} 次，判定卡死，停止 rollout")
            break
    return traj, won


def extract_rule(goal: str, kind: str, traj: List[Dict[str, str]]) -> Dict[str, Any]:
    """槽位模板提炼：从成功轨迹提取结构化可迁移规则（P0 结构化 schema 核心）。

    与旧版 summarize_success_insight 的差异：
    - 旧版让 LLM 自由总结 → 90% 是"先拿、再处理、最后放"的流程套话，无增量信息
    - 本版强制填写四个槽位（TOOL/PRECONDITION/FORBIDDEN/ORDER），
      产出的是类似 prompt 手写硬规则的确定性约束（代码里最有效的形态）。

    防幻觉设计（实测教训）：
    - LLM 曾把 cool 任务的 TOOL 提炼成 sinkbasin（实际 fridge），
      还脑补出 "turn on microwave" 这种 ALFWorld 根本不存在的动作。
    - 因此 ORDER/TOOL 的生成被约束在轨迹真实出现过的动词/器具集合内，
      解析后还做一层硬过滤，宁缺毋滥（过滤后为空则走无规则兜底）。
    """
    traj_str = "\n".join([f"Act: {x['action']} | Obs: {x['observation']}" for x in traj[:20]])

    # 从轨迹提取真实出现的动词与器具（防脑补）
    seen_verbs = set()
    seen_devices = set()
    for x in traj[:20]:
        a = (x.get("action") or "").lower()
        parts = a.split()
        if parts:
            if parts[0] == "go" and len(parts) >= 2 and parts[1] == "to":
                seen_verbs.add("go to")
            else:
                seen_verbs.add(parts[0])
        for dev in ("microwave", "fridge", "sinkbasin", "stoveburner", "desklamp",
                    "toaster", "coffeemachine", "cabinet", "drawer", "shelf",
                    "countertop", "diningtable", "sidetable", "garbagecan"):
            if dev in a:
                seen_devices.add(dev)
    verbs_str = ", ".join(sorted(seen_verbs))
    devices_str = ", ".join(sorted(seen_devices)) or "NONE"

    prompt = (
        f"Task: {goal}\n"
        f"Task type: {kind}\n\n"
        f"Successful trajectory:\n{traj_str}\n\n"
        f"Extract a transferable rule for future ALFWorld tasks of this type.\n"
        f"Answer with EXACTLY these four lines, nothing else:\n"
        f"TOOL: <one appliance from this list that was actually used in the trajectory: {devices_str}, or NONE>\n"
        f"PRECONDITION: <what must be opened or done BEFORE placing the object into its target container, or NONE>\n"
        f"FORBIDDEN: <actions that must NEVER be done in this task type, comma-separated, or NONE>\n"
        f"ORDER: <key action order as verb phrases joined by ' -> ', WITHOUT instance numbers. "
        f"Each verb phrase MUST start with one of these verbs actually used in the trajectory: {verbs_str}>"
    )
    out = llm(prompt, model=ACTOR_MODEL).strip()
    rule: Dict[str, Any] = {"tool": "", "precondition": "", "forbidden": [], "sequence": []}
    for line in out.split("\n"):
        line = line.strip()
        low = line.lower()
        if low.startswith("tool:"):
            v = line.split(":", 1)[1].strip()
            rule["tool"] = "" if v.upper() == "NONE" else v
        elif low.startswith("precondition:"):
            v = line.split(":", 1)[1].strip()
            rule["precondition"] = "" if v.upper() == "NONE" else v
        elif low.startswith("forbidden:"):
            v = line.split(":", 1)[1].strip()
            rule["forbidden"] = [x.strip() for x in v.split(",") if x.strip() and x.strip().upper() != "NONE"]
        elif low.startswith("order:"):
            v = line.split(":", 1)[1].strip()
            rule["sequence"] = [x.strip() for x in v.split("->") if x.strip()]

    # 解析后硬过滤：ORDER 片段首动词必须在轨迹真实动词集合中
    def _verb_ok(seg: str) -> bool:
        p = seg.lower().split()
        if not p:
            return False
        if p[0] == "go":
            return "go to" in seen_verbs
        return p[0] in seen_verbs

    rule["sequence"] = [s for s in rule["sequence"] if _verb_ok(s)]

    # TOOL 硬过滤：不在轨迹真实器具集合中 → 清空（宁缺毋滥）
    if rule["tool"] and rule["tool"].lower() not in {d for d in seen_devices}:
        rule["tool"] = ""
    return rule


# ---- 方案 C：生成式 / 反事实式提炼（不框死 prompt，正面回应"对着答案给过程"的质疑） ----

def _traj_verbs(traj: List[Dict[str, str]]) -> set:
    """提取轨迹中真实出现的动作动词集合。"""
    verbs = set()
    for x in traj:
        a = (x.get("action") or "").lower() if isinstance(x, dict) else str(x[0]).lower()
        parts = a.split()
        if parts:
            if parts[0] == "go" and len(parts) >= 2 and parts[1] == "to":
                verbs.add("go to")
            else:
                verbs.add(parts[0])
    return verbs


def validate_rule(goal: str, kind: str, rule_text: str, traj: List[Dict[str, str]]) -> bool:
    """独立评判器：代码级硬检查 + LLM 语义判别（评判在事后，生成不被框死）。

    三条底线：
    1. 不含实例号（防泄漏硬约束，如 "take pencil 3" 不合格）
    2. 动作必须出现在轨迹中（防幻觉，traj 为空时跳过）
    3. 必须提供任务描述之外的增量信息（LLM 语义判别，"先拿再放"类复述不合格）
    """
    if not rule_text:
        return False
    low = rule_text.lower()

    # 硬检查 1: 实例号
    if re.search(r"\b[a-z]+\s+\d+\b", low):
        return False

    # 硬检查 2: 轨迹未出现的动作动词
    seen_verbs = _traj_verbs(traj)
    if seen_verbs:
        for verb in ("open", "close", "clean", "heat", "cool", "examine",
                     "use", "take", "put", "move", "look", "inventory"):
            if verb in low and verb not in seen_verbs:
                return False

    # 语义检查 3: 增量信息（LLM 判别）
    prompt = (
        f"Task: {goal}\n"
        f"Rule: {rule_text}\n\n"
        f"Does this rule provide useful strategy information that is NOT directly stated "
        f"in the task description? Answer YES or NO only."
    )
    judge = llm(prompt, model=EVALUATOR_MODEL).strip().upper()
    return judge.startswith("YES")


def extract_rule_freeform(goal: str, kind: str, traj: List[Dict[str, str]]) -> str:
    """生成式规则提炼（方案A）：自由生成 + 独立评判，不框槽位。

    与旧版 extract_rule（槽位模板）的本质区别：
    - 旧版强制填写 TOOL/PRECONDITION/FORBIDDEN/ORDER → 接近"从答案机械转录"
    - 本版只给三条底线要求，LLM 自由组织语言 → 规则是"生成"的而非"填空"的
    评判不合格 → 返回空串（调用方丢弃）。
    """
    traj_str = "\n".join([f"Act: {x['action']} | Obs: {x['observation']}" for x in traj[:20]])
    prompt = (
        f"Task: {goal}\n"
        f"Task type: {kind}\n\n"
        f"Successful trajectory:\n{traj_str}\n\n"
        f"Write ONE rule (one or two sentences) that would help an agent solve a DIFFERENT task "
        f"of the same type in a DIFFERENT household. Requirements:\n"
        f"- do NOT mention object instance numbers or specific locations from this trajectory\n"
        f"- do NOT restate the task itself: state what you learned that is NOT obvious from the task description alone\n"
        f"- only mention actions that actually appeared in the trajectory\n"
        f"Output the rule only, nothing else."
    )
    out = llm(prompt, model=ACTOR_MODEL).strip()
    if not validate_rule(goal, kind, out, traj):
        return ""
    return out


def extract_rule_counterfactual(goal: str, kind: str, fail_traj: List[Tuple[str, str]]) -> str:
    """反事实规则提炼（方案B）：从失败轨迹前瞻生成规则，完全不看成功答案。

    这是最干净的经验学习形态：LLM 看到的是"任务 + 失败的尝试"，
    产出的规则是前瞻性的（下次该怎么做），不存在任何"从答案反推"的空间。
    """
    if not fail_traj:
        return ""
    fail_str = "\n".join([f"Failed Act: {a} | Obs: {o}" for a, o in fail_traj])
    prompt = (
        f"Task: {goal}\n"
        f"Task type: {kind}\n\n"
        f"An agent attempted this task in a household and FAILED. Its recent trajectory:\n{fail_str}\n\n"
        f"Write ONE rule (one or two sentences) the agent should follow NEXT TIME to succeed. "
        f"The rule must transfer to a different household:\n"
        f"- do NOT mention object instance numbers or specific locations from the trajectory\n"
        f"- state a general strategy, not the exact answer\n"
        f"Output the rule only, nothing else."
    )
    out = llm(prompt, model=ACTOR_MODEL).strip()
    # 反事实规则没有成功轨迹参照：traj 传空跳过动作一致性检查（仍检查实例号与增量信息）
    if not validate_rule(goal, kind, out, []):
        return ""
    return out


def rule_to_insight(rule: Dict[str, Any]) -> str:
    """把结构化规则渲染为一行 insight（兼容旧 insight 字段）。"""
    parts = []
    if rule.get("sequence"):
        parts.append("follow the order: " + " -> ".join(rule["sequence"]))
    if rule.get("tool"):
        parts.append(f"use the {rule['tool']} for the state change")
    if rule.get("precondition"):
        parts.append(rule["precondition"])
    if rule.get("forbidden"):
        parts.append("never do: " + ", ".join(rule["forbidden"]))
    if not parts:
        return "I MUST follow the required action order and use only admissible actions."
    return "I MUST " + "; ".join(parts)


def rule_to_text(rule: Dict[str, Any]) -> str:
    """把规则渲染成注入 prompt 用的文本。

    两种形态（方案 C 的两类库）：
    - freeform（生成式/反事实式）：渲染为一行 "Learned rule: ..."
    - 槽位版（转录式）：确定性约束行
      Correct action order: ...
      Use the X for the state change.
      BEFORE placing the object: ...
      FORBIDDEN actions: ...
    """
    if not rule:
        return ""
    lines = []
    if rule.get("freeform"):
        lines.append(f"Learned rule: {rule['freeform']}")
        return "\n".join(lines)
    if rule.get("sequence"):
        lines.append(f"Correct action order: {' -> '.join(rule['sequence'])}")
    if rule.get("tool"):
        lines.append(f"Use the {rule['tool']} for the state change.")
    if rule.get("precondition"):
        lines.append(f"BEFORE placing the object: {rule['precondition']}")
    if rule.get("forbidden"):
        lines.append(f"FORBIDDEN actions: {', '.join(rule['forbidden'])}")
    return "\n".join(lines)


def build_memory_item(
    goal: str,
    kind: str,
    subtasks: List[str],
    traj: List[Dict[str, str]],
    steps: int,
    invalid_count: int,
    reflection_count: int,
    source: str,
    task_name: str,
    split: str,
) -> Dict[str, Any]:
    """统一构造 P0 结构化 schema 记忆条目（agent 与 expert 来源共用）。

    新字段：
    - object/receptacle: 结构化检索键（从 goal 正则提取，供层级检索加权）
    - rule: 槽位模板提炼的结构化规则（TOOL/PRECONDITION/FORBIDDEN/ORDER）
    - source: 'agent'（agent 自己成功）或 'expert'（专家补全失败任务）
    旧字段（subtasks/insight/trajectory/quality 等）全部保留，向后兼容。
    """
    cleaned = clean_trajectory(traj)
    rule = extract_rule(goal, kind, cleaned)
    insight = rule_to_insight(rule)
    quality = compute_quality(
        success=1,
        steps=steps,
        invalid_count=invalid_count,
        reflection_count=reflection_count,
    )
    return {
        "goal": goal,
        "kind": kind,
        "object": parse_target_object_type(goal),
        "receptacle": parse_target_receptacle(goal),
        "subtasks": subtasks,
        "insight": insight,
        "rule": rule,
        "trajectory": cleaned,
        "success": 1,
        "steps": steps,
        "quality": quality,
        "source": source,
        "source_split": split,
        "task_name": task_name,
    }


# ==================== 3.7 E1: 轻量世界状态机 + 自动推进（auto-skip） ====================
# 设计目的（报告 E1 / P0-1）：
#   真实环境状态是权威；LLM 计划只是建议。
#
# 与旧实现相比，这里特别补上两个关键点：
#   1) 不只检查“当前子任务是否满足”，还允许向前扫描已经提前完成的里程碑
#      （take / heat / cool / clean / put / move / use），从而跳过它们前面的 stale
#      search / go / close / examine 步骤；
#   2) 状态推进必须在物理动作之后、loss/反思之前执行，避免“动作其实有进展，
#      但先被 loop loss 判成失败”的次序错误。


@dataclass
class WorldState:
    """由 Observation 确定性维护的轻量世界状态。"""
    location: str = ""
    holding: Optional[Tuple[str, Optional[int]]] = None
    taken_from: Dict[Tuple[str, Optional[int]], str] = field(default_factory=dict)

    arrived: set = field(default_factory=set)
    opened: set = field(default_factory=set)
    closed: set = field(default_factory=set)
    inspected: set = field(default_factory=set)

    object_locations: Dict[Tuple[str, Optional[int]], str] = field(default_factory=dict)
    transformed: Dict[Tuple[str, Optional[int]], set] = field(default_factory=dict)

    placed: set = field(default_factory=set)
    consumed_placements: set = field(default_factory=set)

    lamp_on: bool = False

    @staticmethod
    def _fmt_obj_key(key: Tuple[str, Optional[int]]) -> str:
        typ, inst = key
        return f"{typ}:{inst if inst is not None else '*'}"

    def signature(self) -> str:
        """用于“是否真实有进展”的稳定签名；完全可字符串化。"""
        transformed_sig = ",".join(
            f"{self._fmt_obj_key(k)}={'/'.join(sorted(v))}"
            for k, v in sorted(
                self.transformed.items(),
                key=lambda kv: (kv[0][0], -1 if kv[0][1] is None else kv[0][1]),
            )
        )
        placed_sig = ",".join(
            f"{self._fmt_obj_key(k)}@{self.object_locations.get(k, '')}"
            for k in sorted(
                self.placed,
                key=lambda x: (x[0], -1 if x[1] is None else x[1]),
            )
        )
        return "|".join([
            f"loc:{self.location}",
            "hold:" + (self._fmt_obj_key(self.holding) if self.holding else "-"),
            "opened:" + ",".join(sorted(self.opened)),
            "closed:" + ",".join(sorted(self.closed)),
            "inspected:" + ",".join(sorted(self.inspected)),
            "transformed:" + transformed_sig,
            "placed:" + placed_sig,
            "lamp:" + ("1" if self.lamp_on else "0"),
        ])

    def semantic_signature(self) -> str:
        """任务语义进展签名：故意排除 location/arrived，避免纯导航被误判为进展。"""
        transformed_sig = ",".join(
            f"{self._fmt_obj_key(k)}={'/'.join(sorted(v))}"
            for k, v in sorted(
                self.transformed.items(),
                key=lambda kv: (kv[0][0], -1 if kv[0][1] is None else kv[0][1]),
            )
        )
        placed_sig = ",".join(
            f"{self._fmt_obj_key(k)}@{self.object_locations.get(k, '')}"
            for k in sorted(
                self.placed,
                key=lambda x: (x[0], -1 if x[1] is None else x[1]),
            )
        )
        return "|".join([
            "hold:" + (self._fmt_obj_key(self.holding) if self.holding else "-"),
            "opened:" + ",".join(sorted(self.opened)),
            "closed:" + ",".join(sorted(self.closed)),
            "inspected:" + ",".join(sorted(self.inspected)),
            "transformed:" + transformed_sig,
            "placed:" + placed_sig,
            "lamp:" + ("1" if self.lamp_on else "0"),
        ])

    def holding_satisfied(self, ttype: str = "", inst: Optional[int] = None) -> bool:
        if not self.holding:
            return False
        if ttype and self.holding[0] != ttype:
            return False
        if inst is not None and self.holding[1] != inst:
            return False
        return True

    def has_transformed(
        self,
        ttype: str,
        state_name: str,
        inst: Optional[int] = None,
    ) -> bool:
        if not ttype or not state_name:
            return False

        if inst is not None and state_name in self.transformed.get((ttype, inst), set()):
            return True
        if state_name in self.transformed.get((ttype, None), set()):
            return True

        for (obj_type, _obj_inst), states in self.transformed.items():
            if obj_type == ttype and state_name in states:
                return True
        return False

    def target_holding_state(self, need: str) -> bool:
        if not self.holding:
            return False
        return self.has_transformed(self.holding[0], need, self.holding[1])

    def is_receptacle_inspected(self, rec_type: str, rec_inst: str) -> bool:
        return f"{rec_type} {rec_inst}" in self.inspected

    def is_receptacle_opened(self, rec_type: str, rec_inst: str) -> bool:
        return f"{rec_type} {rec_inst}" in self.opened

    def is_receptacle_closed(self, rec_type: str, rec_inst: str) -> bool:
        return f"{rec_type} {rec_inst}" in self.closed

    def has_consumable_placement(
        self,
        goal_obj: str,
        goal_rt: str,
        consumed: set,
    ) -> bool:
        for inst in self.placed:
            ttype, _ = inst
            if goal_obj and ttype != goal_obj:
                continue
            if inst in consumed:
                continue

            loc = self.object_locations.get(inst, "")
            loc_type = loc.split()[0] if loc else ""
            if not goal_rt or loc_type == goal_rt:
                return True
        return False


def update_world_state(st: WorldState, action: str, obs: str) -> None:
    """从 ALFWorld Observation 确定性更新世界状态。"""
    obs_l = (obs or "").lower()

    m = re.search(r"you arrive at (?:the )?([a-z]+)(?: (\d+))?", obs_l)
    if m:
        st.location = f"{m.group(1)} {m.group(2)}" if m.group(2) else m.group(1)

    m = re.search(r"you (open|close) (?:the )?([a-z]+)(?: (\d+))?", obs_l)
    if m:
        verb, typ, inst = m.group(1), m.group(2), m.group(3)
        key = f"{typ} {inst}" if inst else typ
        if verb == "open":
            st.opened.add(key)
            st.closed.discard(key)
            st.inspected.add(key)
        else:
            st.closed.add(key)
            st.opened.discard(key)

    m = re.search(
        r"you pick up (?:the )?([a-z]+)(?: (\d+))?"
        r"(?: from (?:the )?([a-z]+)(?: (\d+))?)?",
        obs_l,
    )
    if m:
        typ = m.group(1)
        inst = int(m.group(2)) if m.group(2) else None
        key = (typ, inst)
        st.holding = key

        src_loc = (
            f"{m.group(3)} {m.group(4)}"
            if m.group(3) and m.group(4)
            else (m.group(3) if m.group(3) else "")
        )
        if src_loc:
            st.taken_from[key] = src_loc

        st.placed.discard(key)
        st.consumed_placements.discard(key)
        st.object_locations.pop(key, None)

    m = re.search(
        r"you (?:put|move) (?:the )?([a-z]+)(?: (\d+))?"
        r" (?:in|on|to|into|onto) (?:the )?([a-z]+)(?: (\d+))?",
        obs_l,
    )
    if m:
        typ = m.group(1)
        inst = int(m.group(2)) if m.group(2) else None
        key = (typ, inst)
        tgt = f"{m.group(3)} {m.group(4)}" if m.group(4) else m.group(3)

        st.placed.add(key)
        st.object_locations[key] = tgt

        if st.holding is not None and st.holding[0] == typ:
            if inst is None or st.holding[1] == inst:
                st.holding = None

    if re.search(r"you turn on (?:the )?desklamp(?: \d+)?", obs_l):
        st.lamp_on = True

    m = re.search(r"you (heat|cool|clean) (?:the )?([a-z]+)(?: (\d+))?", obs_l)
    if m:
        verb = m.group(1)
        typ = m.group(2)
        inst = int(m.group(3)) if m.group(3) else None
        key = (typ, inst)
        st.transformed.setdefault(key, set()).add(verb)
        st.transformed.setdefault((typ, None), set()).add(verb)

    m = re.search(r"you arrive at (?:the )?([a-z]+)(?: (\d+))?", obs_l)
    if m:
        key = f"{m.group(1)} {m.group(2)}" if m.group(2) else m.group(1)
        st.arrived.add(key)
        if m.group(1) in SURFACE_RECEPTACLES:
            st.inspected.add(key)

    m = re.search(r"(?:on|in) (?:the )?([a-z]+)(?: (\d+))?, you see", obs_l)
    if m:
        typ = m.group(1)
        key = f"{typ} {m.group(2)}" if m.group(2) else typ
        st.inspected.add(key)
        # ALFWorld 有时直接暴露 openable 容器内容而不单独返回“You open ...”。
        # 内容已经可见时，语义上等价于可访问/open，避免 open 子任务永久卡死。
        if typ in OPENABLE_RECEPTACLES:
            st.opened.add(key)
            st.closed.discard(key)


def _subtask_parse_sub(subtask: str) -> Tuple[str, Optional[str], Optional[str]]:
    """解析子任务为 (verb, object_or_receptacle_type, extra)。"""
    s = re.sub(r"\s+", " ", (subtask or "").strip().lower())
    if not s:
        return ("", None, None)

    toks = s.split()
    if toks[0] == "go" and len(toks) >= 3 and toks[1] == "to":
        pos = 2
        if pos < len(toks) and toks[pos] == "the":
            pos += 1
        obj = toks[pos] if pos < len(toks) else None
        inst = toks[pos + 1] if pos + 1 < len(toks) and toks[pos + 1].isdigit() else None
        return ("go", obj, inst)

    if toks[0] in (
        "take", "open", "close", "examine", "use",
        "heat", "cool", "clean", "move", "put",
    ):
        verb = toks[0]
        obj = toks[1] if len(toks) > 1 else None

        if verb in ("put", "move"):
            m = re.search(
                r"(?:in|on|to|into|onto)\s+(?:the\s+)?([a-z]+)(?:\s+(\d+))?",
                s,
            )
            return (verb, obj, m.group(1) if m else None)

        inst = toks[2] if len(toks) > 2 and toks[2].isdigit() else None
        return (verb, obj, inst)

    return (toks[0], toks[1] if len(toks) > 1 else None, None)


def subtask_is_satisfied(
    subtask: str,
    st: WorldState,
    goal_rt: str = "",
    goal_obj: str = "",
    consumed: Optional[set] = None,
) -> bool:
    verb, obj, extra = _subtask_parse_sub(subtask)
    if not verb:
        return False

    if verb == "go":
        if not obj or not st.location:
            return False
        cur = st.location.split()
        if cur[0] != obj:
            return False
        return extra is None or (len(cur) > 1 and cur[1] == extra)

    if verb == "take":
        inst = int(extra) if extra and extra.isdigit() else None
        return st.holding_satisfied(obj or goal_obj, inst)

    if verb in ("heat", "cool", "clean"):
        return st.has_transformed(obj or goal_obj, verb)

    if verb == "open":
        if not obj:
            return False
        if extra is None:
            return any(
                k == obj or k.startswith(obj + " ")
                for k in (st.opened | st.inspected)
            )
        return st.is_receptacle_opened(obj, extra) or st.is_receptacle_inspected(obj, extra)

    if verb == "close":
        if not obj:
            return False
        if extra is None:
            return any(k == obj or k.startswith(obj + " ") for k in st.closed)
        return st.is_receptacle_closed(obj, extra)

    if verb in ("put", "move"):
        return st.has_consumable_placement(
            obj or goal_obj or "",
            extra or goal_rt or "",
            consumed or set(),
        )

    if verb == "examine":
        if not obj:
            return False
        if extra is None:
            return any(k == obj or k.startswith(obj + " ") for k in st.inspected)
        return st.is_receptacle_inspected(obj, extra)

    if verb == "use":
        return bool(st.lamp_on and (obj in (None, "desklamp")))

    return False


def _consume_one_placement(
    st: WorldState,
    goal_obj: str,
    goal_rt: str,
) -> bool:
    for inst in sorted(
        st.placed,
        key=lambda x: (x[0], -1 if x[1] is None else x[1]),
    ):
        ttype, _ = inst
        if goal_obj and ttype != goal_obj:
            continue
        if inst in st.consumed_placements:
            continue

        loc = st.object_locations.get(inst, "")
        loc_type = loc.split()[0] if loc else ""
        if not goal_rt or loc_type == goal_rt:
            st.consumed_placements.add(inst)
            return True
    return False


def advance_satisfied_subtasks(
    subtasks: List[str],
    idx: int,
    st: WorldState,
    goal_rt: str = "",
    goal_obj: str = "",
) -> int:
    """E1 auto-skip：当前满足则顺推；后方里程碑提前完成则跨越 stale plan 前缀。"""
    while idx < len(subtasks):
        current = subtasks[idx]
        verb, obj, extra = _subtask_parse_sub(current)

        if verb in ("put", "move"):
            if st.has_consumable_placement(
                obj or goal_obj or "",
                extra or goal_rt or "",
                st.consumed_placements,
            ):
                _consume_one_placement(st, obj or goal_obj or "", extra or goal_rt or "")
                idx += 1
                continue
        elif subtask_is_satisfied(
            current,
            st,
            goal_rt=goal_rt,
            goal_obj=goal_obj,
            consumed=st.consumed_placements,
        ):
            idx += 1
            continue

        jump_to: Optional[int] = None
        jump_consumes_placement = False

        for j in range(idx + 1, len(subtasks)):
            jverb, jobj, jextra = _subtask_parse_sub(subtasks[j])

            if jverb == "take":
                inst = int(jextra) if jextra and jextra.isdigit() else None
                if st.holding_satisfied(jobj or goal_obj, inst):
                    jump_to = j
                    break

            elif jverb in ("heat", "cool", "clean"):
                target = jobj or goal_obj or ""
                if st.holding_satisfied(target) and st.has_transformed(target, jverb):
                    jump_to = j
                    break

            elif jverb in ("put", "move"):
                target_obj = jobj or goal_obj or ""
                target_rt = jextra or goal_rt or ""
                if st.has_consumable_placement(
                    target_obj,
                    target_rt,
                    st.consumed_placements,
                ):
                    jump_to = j
                    jump_consumes_placement = True
                    break

            elif jverb == "use":
                if st.lamp_on and st.holding_satisfied(goal_obj):
                    jump_to = j
                    break

        if jump_to is None:
            break

        if jump_consumes_placement:
            _jverb, jobj, jextra = _subtask_parse_sub(subtasks[jump_to])
            _consume_one_placement(
                st,
                jobj or goal_obj or "",
                jextra or goal_rt or "",
            )

        idx = jump_to + 1

    return idx


def goal_satisfied(st: WorldState, task_desc: str, kind: str = "") -> bool:
    """严格世界状态目标判定，用于与 env.won 交叉检查。"""
    if not task_desc:
        return False

    ttype = parse_target_object_type(task_desc)
    rt = parse_target_receptacle(task_desc)

    if kind == "look_at_obj":
        return bool(ttype and st.holding_satisfied(ttype) and st.lamp_on)

    placed_target: List[Tuple[str, Optional[int]]] = []
    for key in st.placed:
        if ttype and key[0] != ttype:
            continue
        loc = st.object_locations.get(key, "")
        if rt and loc and loc.split()[0] == rt:
            placed_target.append(key)

    if kind == "pick_two_obj":
        return len(set(placed_target)) >= 2

    if not placed_target:
        return False

    required_transform = {
        "pick_clean_then_place": "clean",
        "pick_heat_then_place": "heat",
        "pick_cool_then_place": "cool",
    }.get(kind, "")

    if required_transform:
        return any(
            st.has_transformed(ttype, required_transform, inst)
            for (_typ, inst) in placed_target
        )

    return True

# ==================== 4. 参考代码风格认知模块 ====================

class HeuristicLossEvaluator:
    def __init__(self, alpha: float = 0.3, beta: float = 0.5):
        self.alpha = alpha
        self.beta = beta
        self.recent_actions = collections.deque(maxlen=8)
        self._alt_history = collections.deque(maxlen=8)
        # 连续循环步数：反思不清零，用于触发"强制换策略"
        self.consecutive_loop_steps = 0

    def calculate_loss(self, total_subtasks: int, current_idx: int, action: str) -> Tuple[float, float]:
        if action and not action.startswith("think:"):
            self.recent_actions.append(action)
            self._alt_history.append(action)

        l_progress = (total_subtasks - current_idx) / max(1, total_subtasks)

        l_loop = 0.0
        if len(self.recent_actions) >= 4:
            # 只统计最近 4 个动作：走出循环后残留的旧动作不会继续误报
            window = list(self.recent_actions)[-4:]
            action_counts = collections.Counter(window)
            max_freq = action_counts.most_common(1)[0][1]
            if max_freq >= 3:
                l_loop = 1.0
            elif self._is_alternating_loop():
                # open/close 或 take/put 交替循环：单看频率抓不到（每个只出现2次）
                l_loop = 1.0

        if l_loop == 1.0:
            self.consecutive_loop_steps += 1
        # l_loop==0 时不变：consecutive_loop_steps 只增不减（子任务完成/重规划时清零）。
        # 之前做衰减导致 go 往返(看起来是"进展")掩盖了循环，永远到不了强制重规划阈值。

        return self.alpha * l_progress + self.beta * l_loop, l_loop

    def _is_alternating_loop(self) -> bool:
        """检测 open X/close X 或 take X/put X 等成对动作的交替重复。"""
        acts = list(self._alt_history)
        if len(acts) < 4:
            return False

        def norm(a: str) -> Tuple[str, str]:
            parts = a.split()
            if len(parts) >= 3 and parts[-1].isdigit():
                return parts[0], " ".join(parts[1:-1])
            if parts:
                return parts[0], " ".join(parts[1:])
            return "", ""

        pairs = [norm(a) for a in acts[-4:]]
        v0, v1 = pairs[0][0], pairs[1][0]
        o0, o1 = pairs[0][1], pairs[1][1]
        alt_set = {("open", "close"), ("close", "open"),
                   ("take", "put"), ("put", "take"),
                   ("go", "go")}
        if (v0, v1) not in alt_set:
            return False
        # 交替出现且操作同一对象: v0,v1,v0,v1
        return (pairs[2][0] == v0 and pairs[3][0] == v1
                and pairs[2][1] == o0 and pairs[3][1] == o1)

    def reset_loop_memory(self) -> None:
        # 只清动作缓冲；consecutive_loop_steps 保留，供强制换策略判断
        self.recent_actions.clear()
        self._alt_history.clear()


# 记忆→规则固化（kind_rules.json 由 mine_kind_rules.py 从 181 条经验规则挖掘生成）
KIND_RULES: Dict[str, List[str]] = {}
_kind_rules_path = ALFWORLD_ROOT / "assets/kind_rules.json"
if os.path.exists(_kind_rules_path):
    try:
        with open(_kind_rules_path, encoding="utf-8") as _krf:
            KIND_RULES = json.load(_krf)
    except Exception:
        KIND_RULES = {}


def generate_subtasks(task_desc: str, memory_text: str = "", no_hard_rules: bool = False,
                      kind: str = "") -> List[str]:
    """
    全局规划器：融合新老 prompt 优点。
    - 新 prompt 风格：更自然的引导，减少生硬约束导致的理解偏差
    - 保留老版关键硬规则：go to 只用于家具、先开容器、逐行单动词
    - 记忆注入：episode 开始时检索的成功记忆作为 hints（仅参考，不改格式）
    - no_hard_rules（硬规则消融）：去掉七条 Guidelines + 三个 Examples，
      只保留任务描述与输出格式——量化手写领域知识的净贡献，
      并作为"记忆能否替代硬规则"（路线 B）的裸基线。
    """
    memory_part = ""
    if memory_text:
        memory_part = (
            f"\n\nRelevant successful memories for reference:\n{memory_text}\n"
            f"Use them only as hints. Still output the same bullet-list format.\n"
        )

    if no_hard_rules:
        prompt = (
            f"You are solving an ALFWorld task in a text-based household environment.\n"
            f"Task: {task_desc}\n"
            f"{memory_part}\n"
            f"Break the task down into atomic steps.\n"
            f"Output format: start each line with '- '.\n"
        )
        res = llm(prompt, model=ACTOR_MODEL)
        subtasks = [line.replace("-", "").strip() for line in res.split("\n") if line.strip().startswith("-")]
        return subtasks or [task_desc]

    prompt = (
        f"You are solving an ALFWorld task in a text-based household environment.\n"
        f"Task: {task_desc}\n"
        f"{memory_part}\n"
        f"Break the task down into atomic steps.\n\n"
        f"Guidelines:\n"
        f"1. Each subtask should be ONE simple action, ONE verb per line. Never use 'and'.\n"
        f"2. Use only these verbs: go to, take, put, open, close, clean, heat, cool, examine, use.\n"
        f"3. 'go to' is ONLY for locations/furniture (e.g., go to countertop, go to drawer, go to cabinet). "
        f"NEVER 'go to' a small object (e.g., 'go to vase' is ILLEGAL). If you need an object, write 'take [object]' and the robot will explore to find it.\n"
        f"4. Open containers BEFORE putting items inside: if you want to 'put' an item in/on a drawer, cabinet, safe, or fridge, you MUST add an 'open [receptacle]' subtask before the 'put'.\n"
        f"   IMPORTANT: this open-before-put rule does NOT apply to heating/cooling. To heat an item you do NOT put it inside the microwave. "
        f"Just hold the item, go to the microwave, and issue 'heat [item] with microwave' directly (the microwave stays closed). "
        f"Same for cooling: hold the item, go to the fridge, and issue 'cool [item] with fridge' directly. "
        f"Do NOT add 'open microwave' / 'move into microwave' / 'close microwave' subtasks for heat tasks.\n"
        f"5. Handle ONE item at a time.\n"
        f"6. For 'look at [obj] under the desklamp' tasks: take the object, then go to the desklamp's location, then 'use desklamp' to turn it on while holding the object. "
        f"Do NOT use 'examine [obj]' to complete this task - 'examine' is only for inspecting containers.\n"
        f"7. CRITICAL: take EXACTLY the object type named in the task. ALFWorld distinguishes object types strictly - a 'cup' is NOT a 'mug', a 'mug' is NOT a 'cup', and likewise for other types. "
        f"If the task says 'take a cup', you MUST find and take a cup (never substitute a mug or any other object). "
        f"If the first container you check doesn't have the right type, keep searching other locations.\n\n"
        f"Output format: start each line with '- '.\n"
        f"Example (clean task):\n"
        f"- go to countertop\n"
        f"- take mug\n"
        f"- go to sinkbasin\n"
        f"- clean mug\n"
        f"- go to coffeemachine\n"
        f"- open coffeemachine\n"
        f"- put mug in coffeemachine\n"
        f"Example (heat task - do NOT open/close microwave):\n"
        f"- go to countertop\n"
        f"- take egg\n"
        f"- go to microwave\n"
        f"- heat egg with microwave\n"
        f"- go to diningtable\n"
        f"- put egg in diningtable\n"
        f"Example (look at object under desklamp):\n"
        f"- go to bed\n"
        f"- take pillow\n"
        f"- go to desk\n"
        f"- use desklamp\n"
    )

    # 记忆→规则固化（②）：按任务类型注入从经验库挖掘的专项规则。
    # 与通用 Guidelines 互补：针对该类任务的高频失败模式（Safe 容器、逐个拿放等）。
    if kind and KIND_RULES.get(kind):
        kind_rules_text = "\n".join(f"{i}. {r}" for i, r in enumerate(KIND_RULES[kind], 1))
        prompt += (
            f"\nType-specific strategy rules for this task type (learned from past experience):\n"
            f"{kind_rules_text}\n"
        )

    res = llm(prompt, model=ACTOR_MODEL)
    subtasks = [line.replace("-", "").strip() for line in res.split("\n") if line.strip().startswith("-")]
    return subtasks or [task_desc]


def ground_subtasks(subtasks: List[str], ob: str) -> List[str]:
    """
    v10+: phantom subtask 接地清洗。

    根因: generate_subtasks 只吃 task_desc 字符串，开局时环境实例号还没落地，
    会生成 "go to countertop"（无实例号）这类 phantom。ALFWorld 的 go 必须带
    实例号，phantom 让 think/act 一路追错目标（v7 失败局 >50% 主因）。

    改法: 用初始观察里的容器实例清单，把 "go to <容器>（缺实例号）" 补上最小
    实例号。环境里没有该容器类型时原样保留（交给后续守卫兜底）。
    """
    if not subtasks:
        return subtasks
    _after_see = ob.lower().split("you see", 1)
    receptacles = re.findall(r"([a-z]+ \d+)", _after_see[1]) if len(_after_see) > 1 else []
    by_type: Dict[str, List[str]] = {}
    for r in receptacles:
        t = r.split()[0]
        by_type.setdefault(t, []).append(r)

    grounded: List[str] = []
    for st in subtasks:
        words = st.split()
        if len(words) >= 2 and words[0] == "go" and words[1] == "to":
            rest = words[2:]
            if rest and rest[0] == "the":
                rest = rest[1:]
            if rest:
                t = rest[0]
                has_instance = len(rest) >= 2 and rest[1].isdigit()
                if t in ALFWORLD_RECEPTACLES and t in by_type and not has_instance:
                    st = f"go to {by_type[t][0]}"
        grounded.append(st)
    return grounded


def ground_and_validate_subtasks(
    subtasks: List[str],
    room_receptacles: List[str],
    kind: str,
    state: Optional[WorldState] = None,
    task_desc: str = "",
) -> List[str]:
    """E2: 统一 grounding + validation + required-phase completeness repair。

    planner 可以决定 TAKE 前的搜索路径；核心任务里程碑由 task schema 保证完整。
    """
    goal_obj = parse_target_object_type(task_desc)
    goal_rt = parse_target_receptacle(task_desc)

    by_type: Dict[str, List[str]] = {}
    instances: set = set()
    for r in room_receptacles:
        rr = re.sub(r"\s+", " ", (r or "").strip().lower())
        m = re.fullmatch(r"([a-z]+)\s+(\d+)", rr)
        if not m:
            continue
        typ = m.group(1)
        if typ not in ALFWORLD_RECEPTACLES:
            continue
        by_type.setdefault(typ, []).append(rr)
        instances.add(rr)

    for typ in by_type:
        by_type[typ].sort(
            key=lambda x: int(x.split()[1])
            if len(x.split()) > 1 and x.split()[1].isdigit()
            else 10**9
        )

    have_room_index = bool(by_type)

    def type_exists(typ: str) -> bool:
        if not typ:
            return False
        if have_room_index:
            return typ in by_type
        return typ in ALFWORLD_RECEPTACLES

    def grounded_instance(typ: str, requested: Optional[str]) -> Optional[str]:
        if not type_exists(typ):
            return None
        if not have_room_index:
            return requested
        if requested and f"{typ} {requested}" in instances:
            return requested
        first = by_type.get(typ, [])
        return first[0].split()[1] if first else None

    def go_step(typ: str) -> Optional[str]:
        if not typ or not type_exists(typ):
            return None
        inst = grounded_instance(typ, None)
        return f"go to {typ}" + (f" {inst}" if inst else "")

    def open_step(typ: str) -> Optional[str]:
        if typ not in OPENABLE_RECEPTACLES or not type_exists(typ):
            return None
        inst = grounded_instance(typ, None)
        return f"open {typ}" + (f" {inst}" if inst else "")

    expected_transform = {
        "pick_heat_then_place": ("heat", "microwave"),
        "pick_cool_then_place": ("cool", "fridge"),
        "pick_clean_then_place": ("clean", "sinkbasin"),
    }.get(kind)

    valid: List[str] = []
    for raw_st in (subtasks or []):
        s = re.sub(r"\s+", " ", (raw_st or "").strip().lower())
        if not s:
            continue
        verb, obj, extra = _subtask_parse_sub(s)

        if verb not in {
            "go", "take", "put", "move", "open", "close",
            "clean", "heat", "cool", "examine", "use",
        }:
            continue

        if verb == "go":
            if not obj or obj not in ALFWORLD_RECEPTACLES or not type_exists(obj):
                continue
            inst = grounded_instance(obj, extra)
            if have_room_index and inst is None:
                continue
            valid.append(f"go to {obj}" + (f" {inst}" if inst else ""))
            continue

        if verb in ("open", "close"):
            if not obj or obj not in OPENABLE_RECEPTACLES or not type_exists(obj):
                continue
            inst = grounded_instance(obj, extra)
            if have_room_index and inst is None:
                continue
            # TAKE 前用于搜索目标物的 fridge/microwave open 不能被误删。
            valid.append(f"{verb} {obj}" + (f" {inst}" if inst else ""))
            continue

        if verb == "examine":
            if kind != "look_at_obj":
                continue
            if not obj or obj not in ALFWORLD_RECEPTACLES or not type_exists(obj):
                continue
            inst = grounded_instance(obj, extra)
            valid.append(f"examine {obj}" + (f" {inst}" if inst else ""))
            continue

        if verb == "use":
            if kind != "look_at_obj" or obj != "desklamp":
                continue
            # desklamp 是桌面物体，通常不会出现在初始 room_receptacles。
            valid.append("use desklamp")
            continue

        if verb == "take":
            if not obj or (goal_obj and obj != goal_obj):
                continue
            valid.append(f"take {obj}" + (f" {extra}" if extra and str(extra).isdigit() else ""))
            continue

        if verb in ("heat", "cool", "clean"):
            if not obj or (goal_obj and obj != goal_obj) or expected_transform is None:
                continue
            expected_verb, expected_tool = expected_transform
            if verb != expected_verb or not type_exists(expected_tool):
                continue
            valid.append(f"{verb} {obj} with {expected_tool}")
            continue

        if verb in ("put", "move"):
            if not obj or (goal_obj and obj != goal_obj):
                continue
            target_rt = extra or goal_rt
            if not target_rt or (goal_rt and target_rt != goal_rt):
                continue
            if target_rt not in ALFWORLD_RECEPTACLES or not type_exists(target_rt):
                continue
            valid.append(f"{verb} {obj} in {target_rt}")

    deduped: List[str] = []
    for st in valid:
        if not deduped or st != deduped[-1]:
            deduped.append(st)

    if not goal_obj:
        return deduped

    # 保留第一个核心里程碑之前的搜索前缀；close 没有搜索信息增益，避免 open/close 循环。
    first_core = len(deduped)
    for idx, st in enumerate(deduped):
        v, _o, _x = _subtask_parse_sub(st)
        if v in {"take", "heat", "cool", "clean", "put", "move", "use"}:
            first_core = idx
            break

    search_prefix: List[str] = []
    for st in deduped[:first_core]:
        v, _o, _x = _subtask_parse_sub(st)
        if v in {"go", "open", "examine"}:
            search_prefix.append(st)

    def append_unique(seq: List[str], item: Optional[str]) -> None:
        if item and (not seq or seq[-1] != item):
            seq.append(item)

    repaired = list(search_prefix)

    if kind == "look_at_obj":
        append_unique(repaired, f"take {goal_obj}")
        for st in deduped[first_core:]:
            v, _o, _x = _subtask_parse_sub(st)
            if v == "go":
                append_unique(repaired, st)
        append_unique(repaired, "use desklamp")
        return repaired

    def append_place_cycle(seq: List[str]) -> None:
        if goal_rt:
            append_unique(seq, go_step(goal_rt))
            if goal_rt in OPENABLE_RECEPTACLES:
                append_unique(seq, open_step(goal_rt))
            append_unique(seq, f"put {goal_obj} in {goal_rt}")

    if kind == "pick_two_obj":
        for _ in range(2):
            append_unique(repaired, f"take {goal_obj}")
            append_place_cycle(repaired)
        return repaired

    append_unique(repaired, f"take {goal_obj}")

    if expected_transform is not None:
        transform_verb, tool = expected_transform
        append_unique(repaired, go_step(tool))
        append_unique(repaired, f"{transform_verb} {goal_obj} with {tool}")

    append_place_cycle(repaired)
    return repaired

def check_subtask_done(subtask: str, action: str, obs: str) -> bool:
    """
    进度检查器：参考你的严格判定 prompt。
    默认也使用大模型，因为当前版本不用小模型。
    """
    prompt = (
        f"Evaluate STRICTLY if the Subtask is fully completed based ONLY on the Action and Observation.\n\n"
        f"Subtask: {subtask}\n"
        f"Action: {action}\n"
        f"Observation: {obs}\n\n"
        f"Step 1 (Verb Match): Does the Action verb match the core action required by the Subtask?\n"
        f"Step 2 (Target Match): Does the Action or Observation mention the target object/place, or a reasonable alias used by the environment?\n"
        f"Step 3 (Success State):\n"
        f"  - If Subtask is 'take...', the Observation MUST explicitly say 'You pick up...'\n"
        f"  - If Subtask is 'go to...', the Observation MUST say 'You arrive at...'\n"
        f"  - If Subtask is 'open...', the Observation MUST say 'You open...'\n"
        f"  - If Subtask is 'put...', the Observation MUST say 'You put...' or 'You move...'\n\n"
        f"Write your thought process answering Step 1, Step 2, and Step 3. If ANY step fails, the answer is NO.\n"
        f"Then, on a new line, output EXACTLY: 'FINAL ANSWER: YES' or 'FINAL ANSWER: NO'."
    )

    result = llm(prompt, model=EVALUATOR_MODEL).upper()
    return "FINAL ANSWER: YES" in result


def micro_reflect(subtask: str, traj: List[Tuple[str, str]]) -> str:
    """
    局部反思器：参考你的 prompt。
    """
    traj_str = "\n".join([f"Act: {a} | Obs: {o}" for a, o in traj])
    prompt = (
        f"Subtask: {subtask}\n"
        f"You failed or got stuck in a text-based environment. Recent trajectory:\n{traj_str}\n\n"
        f"CRITICAL RULES FOR THIS ENVIRONMENT:\n"
        f"1. Do NOT invent complex physical movements (e.g., tilting, rotating, adjusting angles).\n"
        f"2. You can ONLY use simple text commands like 'go to', 'take', 'put', 'toggle', 'open', 'close', 'examine'.\n"
        f"3. If 'go to' results in 'Nothing happens.', it means you are ALREADY there.\n\n"
        f"Formulate a 1-sentence STRICT rule starting with 'I MUST' to correct the behavior. Keep it very simple and actionable."
    )
    out = llm(prompt, model=ACTOR_MODEL).strip()
    return out or "I MUST avoid repeating the same failed actions and try a different admissible action."



def comparative_reflect(
    subtask: str,
    recent_traj: List[Tuple[str, str]],
    memories: List[Dict[str, Any]],
) -> str:
    """
    失败时对比反思：
    - 只有 loss 过高/loop 时才调用；
    - 临时检索成功轨迹；
    - 对比当前失败轨迹和成功轨迹；
    - 输出一条可注入 Reflection Memory 的 I MUST 规则。
    """
    if not memories:
        return micro_reflect(subtask, recent_traj)

    fail_text = "\n".join([f"Failed Act: {a} | Obs: {o}" for a, o in recent_traj])

    success_chunks = []
    for idx, m in enumerate(memories[:2], 1):
        success_chunks.append(f"Successful Memory {idx}:")
        success_chunks.append(f"Goal: {m.get('goal', '')}")
        success_chunks.append(f"Kind: {m.get('kind', '')}")
        success_chunks.append(f"Insight: {m.get('insight', '')}")

        traj = m.get("trajectory", [])
        for step in traj[:8]:
            if isinstance(step, dict):
                st = step.get("subtask", "")
                a = step.get("action", "")
                o = step.get("observation", "")
            else:
                st = ""
                try:
                    a, o = step[0], step[1]
                except Exception:
                    a, o = "", ""
            success_chunks.append(f"Success Subtask: {st} | Act: {a} | Obs: {o}")

    success_text = "\n".join(success_chunks)

    prompt = (
        f"Current failed subtask: {subtask}\n\n"
        f"Recent failed trajectory:\n{fail_text}\n\n"
        f"Relevant successful trajectories:\n{success_text}\n\n"
        f"Compare the failed trajectory with the successful trajectories.\n"
        f"Identify the key behavioral difference that can help recover now.\n\n"
        f"Rules:\n"
        f"1. Use only simple ALFWorld commands such as go to, open, close, take, put, clean, heat, cool, examine.\n"
        f"2. Do not invent actions that are not admissible.\n"
        f"3. Do not rewrite the whole plan. Give only one local correction rule.\n"
        f"4. The rule must be immediately useful for the current subtask.\n\n"
        f"Output exactly ONE sentence starting with 'I MUST'. Do not output anything else."
    )

    out = llm(prompt, model=ACTOR_MODEL).strip()
    if not out:
        return micro_reflect(subtask, recent_traj)
    if not out.startswith("I MUST"):
        out = "I MUST " + out
    return out.split("\n")[0].strip()


# v9: 搜索先验表（build_location_priors.py 从 train split 3553 个 game 的
# PDDL 初始状态统计的"物体类型→出生容器类型"频次分布）
LOCATION_PRIORS_PATH = ALFWORLD_ROOT / "assets/obj_location_priors.json"
_location_priors: Optional[Dict[str, Any]] = None


def load_location_priors() -> Dict[str, Any]:
    global _location_priors
    if _location_priors is None:
        try:
            with open(LOCATION_PRIORS_PATH, encoding="utf-8") as f:
                _location_priors = json.load(f)
        except Exception:
            _location_priors = {}
    return _location_priors


def ordered_search_candidates(
    target_type: str,
    room_receptacles: List[str],
    visited: set,
    top_n: int = 8,
) -> List[str]:
    """按先验频次降序返回本房间内、未访问过的容器实例（搜索候选序列）。"""
    if not target_type or not room_receptacles:
        return []
    counts = {it["receptacle"]: it["count"] for it in load_location_priors().get(target_type, [])}
    cands = [r for r in room_receptacles if r not in visited]
    cands.sort(key=lambda r: -counts.get(r.split()[0], 0))
    return cands[:top_n]


def match_admissible(raw: str, admissible: List[str]) -> Optional[str]:
    """从 LLM 原始输出中提取合法动作（与主循环的子串匹配规则一致），失败返回 None。"""
    if not admissible:
        return None
    clean_raw = raw.replace("[", "").replace("]", "").replace("'", "").replace('"', "").strip().lower()
    for valid_a in sorted(admissible, key=len, reverse=True):
        if valid_a.lower() in clean_raw:
            return valid_a
    return None


# v10: 惰性动作集合——think/act 一致性守卫只在这些动作上强制改写
LAZY_ACTIONS = {"look", "inventory"}
# v10: 动作解析时遇这些介词截断（take cup 3 from fridge 1 -> 只要求 [take, cup, 3]）
_STRIP_PREPS = {"from", "with", "in", "on"}
_NEG_WORDS = ("not", "don't", "never", "avoid")


def think_declared_action(think: str, admissible: List[str]) -> Optional[str]:
    """
    v10: 从 think 文本提取其明确声明的动作（须在 admissible 内，返回最具体者）。

    匹配规则:
      - "go to X N" 要求 4 个词全出现（含实例号，防止 think 说 shelf 5 时匹配
        "go to shelf 1"）；
      - take/put/heat/cool/clean 等遇介词(from/with/in/on)截断，只要求
        动词+对象+实例号（think 通常不说来源容器）；
      - 核心词必须按顺序出现且相邻词间距 <=10 字符——防止 think 里
        "countertop 2 ... bread 1" 的实例号 1 误配 "go to countertop 1"
        （v10 测试 ep1 实证过这种误配）；
      - 动词出现位置前 40 字符内出现否定词(not/don't/never/avoid)视为否定
        语境（防止 "Do NOT heat mug 2" 被误判为声明 heat）；
      - 多个动作都被声明时，取 think 中最早声明的那个（think 的第一句
        通常是"下一步"意图，后面的只是远期计划——"I'll go to countertop 2,
        then cool bread" 应匹配 go 而非 cool）。
    """
    tl = think.lower()
    best_pos = None
    best_a = None
    for a in admissible:
        words = a.split()
        if not words:
            continue
        if words[0] == "go":
            core = words[:4]
        else:
            core = []
            for w in words:
                if w in _STRIP_PREPS:
                    break
                core.append(w)
        if not core:
            continue
        # 动词可能多次出现（"cool ... (cool bread 1 ...)"），逐个出现位置尝试，
        # 取本候选最早能按序匹配上的位置
        start = 0
        while True:
            verb_pos = tl.find(core[0], start)
            if verb_pos < 0:
                break
            start = verb_pos + 1
            prefix = tl[max(0, verb_pos - 40):verb_pos]
            if any(n in prefix for n in _NEG_WORDS):
                continue
            pos = verb_pos
            ok = True
            for p in core:
                idx = tl.find(p, pos)
                if idx < 0 or idx - pos > 10:
                    ok = False
                    break
                pos = idx + len(p)
            if ok:
                if best_pos is None or verb_pos < best_pos:
                    best_pos = verb_pos
                    best_a = a
                break
    return best_a


def parse_put_receptacle(action: str) -> str:
    """
    提取 put/move 命令的目标容器类型:
      "put cd 1 in/on safe 1"  -> "safe"
      "move watch 1 to dresser 1" -> "dresser"
    末词不是编号时（异常格式）返回空串。
    """
    parts = action.split()
    if len(parts) >= 2 and parts[-1].isdigit():
        return parts[-2]
    return ""


# v8: 场景内通常只有一个实例的容器类型——目标放置到这些类型即可按"类型匹配"确认
# 完成；drawer/cabinet/countertop/shelf 等常有多实例，类型匹配不能代表放对了实例。
SINGLETON_RECEPTACLES = {
    "safe", "fridge", "microwave", "coffeemachine", "toaster", "garbagecan",
    "laundryhamper", "toilet", "toiletpaperholder", "handtowelholder",
    "towelholder", "sinkbasin", "bathtubbasin",
}


def take_guard(
    last_obs: str,
    admissible: List[str],
    goal_obj: str = "",
    blocked_instances: Optional[set] = None,
) -> Optional[str]:
    """目标可见时优先拿取；严格限制为任务目标类型，并跳过已完成放置的实例。"""
    obs_lower = (last_obs or "").lower()
    blocked_instances = blocked_instances or set()
    if not obs_lower:
        return None
    for a in admissible:
        parts = a.split()
        if len(parts) < 3 or parts[0] != "take" or not parts[2].isdigit():
            continue
        typ = parts[1]
        inst = int(parts[2])
        if goal_obj and typ != goal_obj:
            continue
        if (typ, inst) in blocked_instances:
            continue
        if f"{typ} {inst}" in obs_lower:
            return a
    return None


def _required_transform(kind: str) -> str:
    return {
        "pick_heat_then_place": "heat",
        "pick_cool_then_place": "cool",
        "pick_clean_then_place": "clean",
    }.get(kind, "")


def _action_state_compatible(
    action: str,
    world: WorldState,
    kind: str,
    task_desc: str,
    current_subtask: str,
    inspected: set,
    last_seen_at: str = "",
    pick_two_found_at: str = "",
) -> bool:
    if not action:
        return False
    goal_obj = parse_target_object_type(task_desc)
    goal_rt = parse_target_receptacle(task_desc)

    if action.startswith("take "):
        p = action.split()
        return len(p) >= 2 and (not goal_obj or p[1] == goal_obj) and world.holding is None

    if action.startswith(("put ", "move ")):
        if world.holding is None:
            return False
        put_rt = parse_put_receptacle(action)
        return bool(put_rt and (not goal_rt or put_rt == goal_rt))

    if action.startswith(("heat ", "cool ", "clean ")):
        verb = action.split()[0]
        need = _required_transform(kind)
        return bool(
            need and verb == need and world.holding_satisfied(goal_obj)
            and not world.has_transformed(goal_obj, need)
        )

    if action.startswith("use "):
        return (
            kind == "look_at_obj" and "desklamp" in action
            and world.holding_satisfied(goal_obj) and not world.lamp_on
        )

    if action.startswith("close "):
        loc_type = world.location.split()[0] if world.location else ""
        if world.holding_satisfied(goal_obj) and goal_rt and loc_type == goal_rt:
            return False

    if (
        action.startswith("go to ")
        and world.holding is None
        and current_subtask.startswith(("take", "find"))
    ):
        dest = " ".join(action.split()[2:4])
        if dest in inspected and dest not in (last_seen_at, pick_two_found_at):
            return False

    return True


def arbitrate_action(
    proposed: str,
    admissible: List[str],
    world: WorldState,
    kind: str,
    task_desc: str,
    current_subtask: str,
    room_receptacles: List[str],
    last_obs: str,
    last_think: str = "",
    prev_declared: Optional[str] = None,
    last_seen_at: str = "",
    pick_two_found_at: str = "",
    loop_steps: int = 0,
    recent_actions: Optional[List[str]] = None,
) -> Tuple[str, Optional[str], str]:
    """E1/E2 兼容动作仲裁：状态必需动作 > 目标约束 > 搜索状态 > LLM。"""
    if not admissible:
        return proposed or "look", None, "no-admissible"

    goal_obj = parse_target_object_type(task_desc)
    goal_rt = parse_target_receptacle(task_desc)
    inspected = world.inspected
    blocked_instances = {
        key for key in world.placed
        if (not goal_obj or key[0] == goal_obj)
    }

    if world.holding is None:
        tg = take_guard(
            last_obs, admissible, goal_obj=goal_obj,
            blocked_instances=blocked_instances
        )
        if tg:
            return tg, None, "visible-target"

    loc = world.location
    loc_type = loc.split()[0] if loc else ""

    if loc and loc_type in OPENABLE_RECEPTACLES and loc not in world.inspected:
        open_cmds = [
            a for a in admissible
            if a == f"open {loc}" or a.startswith(f"open {loc_type} ")
        ]
        searching = (
            world.holding is None
            and current_subtask.startswith(("take", "find", "open", "go"))
        )
        placing_here = world.holding_satisfied(goal_obj) and goal_rt == loc_type
        if open_cmds and (searching or placing_here):
            exact = [a for a in open_cmds if a == f"open {loc}"]
            return (exact[0] if exact else open_cmds[0]), None, "open-uninspected"

    if world.holding_satisfied(goal_obj):
        if kind == "look_at_obj" and not world.lamp_on:
            use_cmds = [a for a in admissible if a.startswith("use desklamp")]
            if use_cmds:
                return use_cmds[0], None, "use-lamp"

        need = _required_transform(kind)
        if need and not world.has_transformed(goal_obj, need, world.holding[1]):
            cmds = [a for a in admissible if a.startswith(f"{need} {goal_obj} ")]
            if cmds:
                return cmds[0], None, f"required-{need}"

        transform_ready = (
            (not need)
            or world.has_transformed(goal_obj, need, world.holding[1])
        )
        if transform_ready and goal_rt:
            place_cmds = [
                a for a in admissible
                if a.startswith(("put ", "move "))
                and parse_put_receptacle(a) == goal_rt
            ]
            if place_cmds:
                return place_cmds[0], None, "goal-placement"

    # 只拦“错误容器类型”；允许放回原来的同类型目标容器实例。
    if proposed.startswith(("put ", "move ")) and goal_rt:
        put_rt = parse_put_receptacle(proposed)
        if put_rt and put_rt != goal_rt:
            nav = [a for a in admissible if a.startswith(f"go to {goal_rt} ")]
            if nav:
                return nav[0], None, "block-wrong-placement"

    # inspected != arrived：只跳过真正检查过的搜索位置。
    if (
        proposed.startswith("go to ")
        and world.holding is None
        and current_subtask.startswith(("take", "find"))
    ):
        dest = " ".join(proposed.split()[2:4])
        if dest in inspected and dest not in (last_seen_at, pick_two_found_at):
            cands = ordered_search_candidates(goal_obj, room_receptacles, inspected)
            for cand in cands:
                cmd = f"go to {cand}"
                if cmd in admissible:
                    return cmd, None, "next-uninspected"

    # think/act 降为弱建议；只有状态机允许时才能覆盖。
    declared = think_declared_action(last_think, admissible) if last_think else None
    if declared and declared != proposed and declared not in LAZY_ACTIONS:
        if (
            _action_state_compatible(
                declared, world, kind, task_desc, current_subtask, inspected,
                last_seen_at=last_seen_at,
                pick_two_found_at=pick_two_found_at,
            )
            and (proposed in LAZY_ACTIONS or declared == prev_declared)
        ):
            proposed = declared

    recent_actions = recent_actions or []
    if loop_steps >= 3 and sum(1 for b in recent_actions if b == proposed) >= 2:
        alternatives = [
            a for a in admissible
            if a not in recent_actions
            and a not in LAZY_ACTIONS
            and _action_state_compatible(
                a, world, kind, task_desc, current_subtask, inspected,
                last_seen_at=last_seen_at,
                pick_two_found_at=pick_two_found_at,
            )
        ]
        if alternatives:
            return alternatives[0], declared, "loop-alternative"

    if (
        proposed in admissible
        and _action_state_compatible(
            proposed, world, kind, task_desc, current_subtask, inspected,
            last_seen_at=last_seen_at,
            pick_two_found_at=pick_two_found_at,
        )
    ):
        return proposed, declared, "accept"

    compatible = [
        a for a in admissible
        if a not in LAZY_ACTIONS
        and _action_state_compatible(
            a, world, kind, task_desc, current_subtask, inspected,
            last_seen_at=last_seen_at,
            pick_two_found_at=pick_two_found_at,
        )
    ]
    return (
        compatible[0] if compatible else admissible[0],
        declared,
        "compatible-fallback",
    )

def pick_action_from_admissible(context_prompt: str, admissible: List[str]) -> str:
    """
    动作兜底选择器：参考你的代码。
    当前版本不使用小模型，但仍保留 EVALUATOR_MODEL 参数，默认等于 ACTOR_MODEL。
    """
    if not admissible:
        return ""

    admissible_str = "; ".join(admissible[:60])
    prompt = (
        f"{context_prompt}\n"
        f"可执行动作: {admissible_str}\n"
        "请在第一行仅输出一个动作，必须严格从可执行动作中选择，原样输出，不要解释。"
    )
    out = llm(prompt, model=EVALUATOR_MODEL).strip()

    if out in admissible:
        return out

    raw = [x.strip() for x in out.split(",") if x.strip()]
    aset = set(admissible)
    for r in raw:
        if r in aset:
            return r

    return next((a for a in admissible if a not in LAZY_ACTIONS), admissible[0])


def build_think_grounding(kind: str, current_subtask: str, admissible: List[str],
                          task_desc: str, visited_containers: set) -> str:
    """
    v10+: think 阶段机制接地（把 act 阶段的硬提醒前移到采样之前）。

    折中 1 的核心: v10 一致性守卫把 act 焊成 think 的忠实翻译，砍掉了 v7 act
    阶段的监督纠正通道。补偿方式是把"机制知识 + 约束"在 think 采样之前注入，
    让 think 本身变准，而不是像 v7 那样采样后再拉回。

    边界: 这里只注入机制语义/类型约束/搜索状态/admissible 含义，不注入 act
    阶段的 "PRIORITY: execute X NOW" 这类直接命令，避免 think 退化成抄答案。
    """
    hints: List[str] = []

    # (a) 离散动作语义——对抗真实世界先验（v10 ep2/5/9 的根因: sinkbasin 冷水、
    #     放冰箱慢慢凉、pan 在烤箱里，全是真实物理直觉，在 ALFWorld 里全错）
    if kind == "pick_heat_then_place":
        hints.append(
            "ENV MECHANICS (heat): hold the item, go to the microwave, then issue "
            "'heat [item] with microwave' directly. You do NOT put the item inside "
            "the microwave; the ONLY way to heat is the explicit 'heat' command."
        )
    elif kind == "pick_cool_then_place":
        hints.append(
            "ENV MECHANICS (cool): hold the item, go to the fridge, then issue "
            "'cool [item] with fridge' directly. There is no 'put it in the fridge "
            "and it slowly cools'; sinkbasin water does NOT cool anything. Only the "
            "explicit 'cool' command cools."
        )
    elif kind == "pick_clean_then_place":
        hints.append(
            "ENV MECHANICS (clean): hold the item, go to the sinkbasin, then issue "
            "'clean [item] with sinkbasin' directly. Cleaning happens only via the "
            "explicit 'clean' command, never by placing the item somewhere."
        )

    # (b) TARGET OBJECT TYPE——think 阶段就强制类型约束（不再等 act 阶段才提醒）
    target_type = parse_target_object_type(task_desc)
    if target_type:
        hints.append(
            f"TARGET OBJECT TYPE: '{target_type}'. Only act on a '{target_type}', "
            f"never substitute a different type (a 'cup' is not a 'mug')."
        )

    # (c) SEARCH STATUS——已检查容器排除，防 cabinets 1..N 顺序搜索空转
    if visited_containers and current_subtask.startswith(("take", "find", "look")):
        hints.append(
            f"SEARCH STATUS: already checked: {', '.join(sorted(visited_containers))}. "
            f"These are EXCLUDED - plan to go to a container you have NOT checked yet."
        )

    # (d) admissible 机制含义——think 声明的动作必须可执行，否则会被 executor 覆盖
    if admissible:
        hints.append(
            "ADMISSIBLE: your planned next action MUST be one of the currently "
            "admissible commands (see Hint below). Plan an admissible action; if your "
            "plan is not admissible, the executor will override it."
        )

    return "\n".join(hints)


# ==================== 5. 简化版 ALFWorld run ====================


def _recovery_facts(world):
    # Atomic evidence avoids counting novel combinations of old facts as progress.
    facts = {"inspected:" + x for x in world.inspected}
    facts.update("located:" + world._fmt_obj_key(k) + "@" + str(v)
                 for k, v in world.object_locations.items())
    milestones = {"transformed:" + world._fmt_obj_key(k) + ":" + state
                  for k, states in world.transformed.items() for state in states}
    milestones.update("placed:" + world._fmt_obj_key(k) + "@" + world.object_locations.get(k, "")
                      for k in world.placed)
    # These are domain state milestones, not proof of satisfying the full goal.
    return facts, milestones


def _track_shared_recovery(function):
    import functools
    import inspect
    @functools.wraps(function)
    def wrapped(*args, **kwargs):
        bound = inspect.signature(function).bind(*args, **kwargs)
        bound.apply_defaults()
        params = bound.arguments
        info = params.get("info") or {}
        goal = parse_task_desc(params.get("ob", ""))
        recovery = RecoveryController("alfworld", parse_name_from_info(info), goal,
            params["memory_db"].items, metadata={
                "runner_hash": file_hash(__file__), "model": ACTOR_MODEL,
                "temperature": LLM_TEMPERATURE, "act_votes": ACT_VOTES,
                "max_physical_steps": params["max_physical_steps"],
                "no_hard_rules": params["no_hard_rules"],
                "kind_rules_hash": file_hash(_kind_rules_path),
                "location_priors_hash": file_hash(LOCATION_PRIORS_PATH),
                "config_hash": file_hash(CONFIG_PATH),
            })
        params["_recovery"] = recovery
        calls_before, tokens_before = API_CALL_COUNT, TOTAL_TOKENS
        try:
            result = function(**params)
            reward, physical, think, record = result
            summary = recovery.finish(bool(reward), reward,
                status=record.get("termination", "completed" if reward else "budget_or_plan_exhausted"),
                metadata={"api_requests": API_CALL_COUNT - calls_before,
                          "total_tokens": TOTAL_TOKENS - tokens_before,
                          "usage_available": True, "think_steps": think,
                          "legacy_reported_physical_steps": physical})
            record["recovery"] = summary
            return result
        except BaseException:
            recovery.finish(False, 0, status="exception")
            raise
    return wrapped


@_track_shared_recovery
def alfworld_run(
    env: Any,
    prompt: str,
    memory_db: MemoryDB,
    mode: str,
    to_print: bool = True,
    ob: str = "",
    info: Optional[Dict[str, Any]] = None,
    max_physical_steps: int = 60,
    no_memory: bool = False,
    disable_reflection: bool = False,
    memory_on_demand: bool = False,
    no_hard_rules: bool = False,
    _recovery=None,
) -> Tuple[int, int, int, Dict[str, Any]]:

    info = info or {}

    task_desc = parse_task_desc(ob)
    kind = parse_kind_from_info(info)

    # 记忆注入时机（筛选轮实测发现的边界条件）：
    # - 默认（开局注入）：planning 时检索注入 → 简单任务被干扰（前20: 55% vs nm 85%）
    # - --memory_on_demand（按需注入）：planning 不注入，只在失败/循环（loss 高）时
    #   检索注入对比记忆 → 简单任务零干扰 + 难任务卡住时有救援（后40: 77.5% vs nm 72.5%）
    # 这正是项目设计初衷："loss 过高时才检索相似成功 memory"。
    # --no_memory 消融：任何时机都不注入（彻底无记忆基线）。
    if (_recovery and _recovery.enabled) or no_memory or memory_on_demand:
        retrieved_memories = []
    else:
        retrieved_memories = memory_db.retrieve(task_desc, kind, top_k=2)
    memory_text = format_memory_for_prompt(retrieved_memories)

    # E1: 先建立权威世界状态；E2 validator 可用它做一致性检查。
    world = WorldState()
    update_world_state(world, "", ob)
    if _recovery.enabled:
        _recovery.seed_evidence(*_recovery_facts(world))
    goal_obj = parse_target_object_type(task_desc)
    goal_rt = parse_target_receptacle(task_desc)

    subtasks = generate_subtasks(
        task_desc,
        memory_text=memory_text,
        no_hard_rules=no_hard_rules,
        kind=kind,
    )
    subtasks = ground_subtasks(subtasks, ob)

    _init_see = ob.lower().split("you see", 1)
    _init_recs = re.findall(r"([a-z]+ \d+)", _init_see[1]) if len(_init_see) > 1 else []
    subtasks = ground_and_validate_subtasks(
        subtasks,
        _init_recs,
        kind,
        state=world,
        task_desc=task_desc,
    )
    current_subtask_idx = advance_satisfied_subtasks(
        subtasks,
        0,
        world,
        goal_rt=goal_rt,
        goal_obj=goal_obj,
    )

    micro_reflections: List[str] = []
    recent_traj: List[Tuple[str, str]] = []
    episode_traj: List[Dict[str, str]] = []

    htl_engine = HeuristicLossEvaluator()

    # 反思有效性跟踪：记录最近一次反思注入的步号，2-3 步内无进展则删除该反思
    reflection_inject_step = -1
    removed_reflection_count = 0
    replan_count = 0
    # 动作原语统计（验证修复效果）
    heat_cmd_count = 0
    use_lamp_count = 0

    init_prompt = prompt + ob + "\n>"
    history_prompt = ""

    if to_print:
        print(ob)
        if retrieved_memories:
            print(f"\n[Experiment Log] Retrieved memories: {len(retrieved_memories)}")
            for idx, m in enumerate(retrieved_memories, 1):
                print(f"  Memory {idx}: kind={m.get('kind')} steps={m.get('steps')} insight={m.get('insight')}")
        print("\n[Experiment Log] 📋 生成的小任务列表 (Subtasks):")
        for idx, st in enumerate(subtasks):
            print(f"  {idx + 1}. {st}")
        if current_subtask_idx < len(subtasks):
            print(f"[Experiment Log] 🎯 当前执行小任务 ({current_subtask_idx+1}/{len(subtasks)}): {subtasks[current_subtask_idx]}\n")
        elif subtasks:
            print("[E1] 初始世界状态已满足当前计划的全部子任务。")
        sys.stdout.flush()

    think_step = 0
    require_think = True
    # v10: 最近一条 think 文本（think/act 一致性守卫、循环强制换动作用）
    last_think = ""
    # v10: 上一次 Act 阶段从 think 解析出的声明动作（持久意图检测用）
    prev_declared: Optional[str] = None
    invalid_count = 0
    reflection_count = 0
    # pick_two 专用：已放置的 (类型, 实例号) 集合，禁止再次 take（否则会在同一实例上死循环）
    placed_instances: set = set()
    # v4 修复①: heat 状态跟踪——heat 成功后禁止重复 heat（死循环硬约束）
    heated_done = False
    # v8 对称补全: cool 状态跟踪——cool 成功后禁止重复 cool
    cooled_done = False
    # E1/Guard 适配：搜索排除集必须是“已真正检查”，不能把单纯 go to 当作 checked。
    # 保留旧变量名仅为兼容 prompt/helper；它直接引用 WorldState.inspected。
    visited_containers: set = world.inspected
    # v5 修复④: look_at 已拿到目标物体标志（拿到后禁用 examine 死循环）
    look_at_got_target = False
    # v7 修复①: 最近一条物理观察文本 + 当前所在位置（"看见即拿"守卫 / pick_two 先验用）
    last_obs = ob
    last_location = ""
    # v7 修复②: pick_two 第一次拿到目标物的位置（同类物体常放在一起，第二次优先回这里找）
    pick_two_found_at = ""
    # v8 修复②: 手持状态跟踪 (类型, 实例号)——取放振荡的治本基础。
    # 守卫只在"手中未持有目标物"时触发，杜绝"放下后又被强制拿回"的振荡放大。
    holding: Optional[Tuple[str, int]] = None
    taken_from: Dict[Tuple[str, int], str] = {}
    # v9: 初始观察里的全屋容器实例清单（搜索先验的候选池）+ 目标物最后目击位置
    _after_see = ob.lower().split("you see", 1)
    room_receptacles: List[str] = re.findall(r"([a-z]+ \d+)", _after_see[1]) if len(_after_see) > 1 else []
    last_seen_at = ""

    for i in range(1, 121):
        pre_action_semantic_sig = world.semantic_signature()
        # ---- E1: 动作前自动推进——世界状态已满足的子任务直接跳过 ----
        # 治"提前 take/cool 后指针停在旧搜索子任务"的死锁（v10 四个失败局主因）。
        new_idx = advance_satisfied_subtasks(
            subtasks, current_subtask_idx, world, goal_rt=goal_rt, goal_obj=goal_obj)
        if new_idx > current_subtask_idx:
            if to_print:
                for sk in subtasks[current_subtask_idx:new_idx]:
                    print(f"[E1] ⏩ 世界状态已满足，自动跳过子任务: {sk}")
                if new_idx < len(subtasks):
                    print(f"[Experiment Log] 🎯 当前执行小任务 ({new_idx+1}/{len(subtasks)}): {subtasks[new_idx]}")
                else:
                    print("[E1] ⏩ 当前计划已被世界状态全部满足。")
                sys.stdout.flush()
            current_subtask_idx = new_idx
            micro_reflections.clear()
            htl_engine.reset_loop_memory()
            htl_engine.consecutive_loop_steps = 0
            recent_traj.clear()

        if current_subtask_idx >= len(subtasks):
            won_now = 0
            try:
                won_now = int(info.get("won", [0])[0])
            except Exception:
                won_now = 0

            if won_now:
                return 1, i - 1 - think_step, think_step, {
                    "goal": task_desc,
                    "kind": kind,
                    "subtasks": subtasks,
                    "trajectory": episode_traj,
                    "success": 1,
                    "steps": i - 1 - think_step,
                    "invalid_count": invalid_count,
                    "reflection_count": reflection_count,
                    "removed_reflection_count": removed_reflection_count,
                    "replan_count": replan_count,
                    "heat_cmd_count": heat_cmd_count,
                    "use_lamp_count": use_lamp_count,
                    "retrieved_memory_count": len(retrieved_memories),
                }

            if replan_count < 3:
                replan_count += 1
                if to_print:
                    print("[E2] ⚠️ 计划已耗尽但环境尚未成功，基于当前 WorldState 重新规划。")
                subtasks = generate_subtasks(
                    task_desc,
                    memory_text=memory_text,
                    no_hard_rules=no_hard_rules,
                    kind=kind,
                )
                subtasks = ground_and_validate_subtasks(
                    subtasks,
                    room_receptacles,
                    kind,
                    state=world,
                    task_desc=task_desc,
                )
                current_subtask_idx = advance_satisfied_subtasks(
                    subtasks,
                    0,
                    world,
                    goal_rt=goal_rt,
                    goal_obj=goal_obj,
                )
                htl_engine = HeuristicLossEvaluator()
                micro_reflections.clear()
                recent_traj.clear()
                if current_subtask_idx < len(subtasks):
                    continue

            return 0, i - 1 - think_step, think_step, {
                "goal": task_desc,
                "kind": kind,
                "subtasks": subtasks,
                "trajectory": episode_traj,
                "success": 0,
                "steps": i - 1 - think_step,
                "invalid_count": invalid_count,
                "reflection_count": reflection_count,
                "removed_reflection_count": removed_reflection_count,
                "replan_count": replan_count,
                "heat_cmd_count": heat_cmd_count,
                "use_lamp_count": use_lamp_count,
                "retrieved_memory_count": len(retrieved_memories),
            }

        current_subtask = subtasks[current_subtask_idx]

        # E1: WorldState 是权威；旧守卫变量只保留为兼容视图。
        if world.holding is not None and world.holding[1] is not None:
            holding = (world.holding[0], int(world.holding[1]))
        elif world.holding is None:
            holding = None
        heated_done = world.has_transformed(goal_obj, "heat")
        cooled_done = world.has_transformed(goal_obj, "cool")
        look_at_got_target = world.holding_satisfied(goal_obj)

        allow_examine = kind == "look_at_obj"
        admissible = get_admissible(info, allow_examine=allow_examine)

        # 硬过滤：任务指定了目标物体类型时，从 admissible 中移除其他类型的 take 命令。
        # 这样 agent 物理上无法拿错类型（拿错 = 任务必失败，如 cup vs mug）。
        target_type = parse_target_object_type(task_desc)
        if target_type:
            filtered = []
            for a in admissible:
                if a.startswith("take "):
                    # take 命令格式: "take cup 1 from cabinet 2" -> 类型是第2个词（精确匹配，避免 pen 匹配 pencil）
                    parts = a.split()
                    obj_type = parts[1] if len(parts) >= 2 else ""
                    if obj_type == target_type:
                        filtered.append(a)
                    # 允许 go/open/close/examine/look 等搜索动作，只是不允许拿错类型
                    else:
                        continue
                else:
                    filtered.append(a)
            admissible = filtered

        # v8 修复②: 已放置实例禁止重取（原 pick_two 专用，扩展到所有类别）。
        # 目标容器放置成功的实例，再次 take 永远不产生进展，只会形成 take/put 振荡。
        # 物理上移除这些命令，逼 agent 去推进任务。
        if placed_instances:
            filtered2 = []
            for a in admissible:
                if a.startswith("take "):
                    parts = a.split()
                    if (
                        len(parts) >= 3
                        and parts[2].isdigit()
                        and (parts[1], int(parts[2])) in placed_instances
                    ):
                        continue
                filtered2.append(a)
            admissible = filtered2

        # ---- v4 修复②: heat 类任务物理移除 cool 命令 ----
        # EP33 教训: agent 在 "put X in fridge" 前误执行 "cool X with fridge"，
        # 把冷却当成放冰箱的前置步骤，物体状态变 cooled 导致任务失败。
        # heat 任务永远不需要 cool，直接从 admissible 移除，杜绝误用。
        if kind == "pick_heat_then_place" and admissible:
            before_cool = len(admissible)
            admissible = [a for a in admissible if not a.startswith("cool ")]
            if len(admissible) < before_cool and to_print:
                print(f"[v4] 🧊 heat 任务禁用 cool: 已移除 {before_cool - len(admissible)} 条 cool 命令")

        # ---- v4 修复② (v8 对称补全): cool 类任务物理移除 heat 命令 ----
        # 对称于"heat 任务禁 cool"：cool 任务永远不需要 heat，
        # 冷却完去开 microwave 只会烧步数（fullset v8 冒烟 ep1 实证）。
        if kind == "pick_cool_then_place" and admissible:
            before_heat = len(admissible)
            admissible = [a for a in admissible if not a.startswith("heat ")]
            if len(admissible) < before_heat and to_print:
                print(f"[v8] 🔥 cool 任务禁用 heat: 已移除 {before_heat - len(admissible)} 条 heat 命令")

        # ---- v4 修复①: heat 去重——上次 heat 已成功则从 admissible 移除所有 heat 命令 ----
        # 物体 heat 后一直在手里，重复 heat 不产生新进展，只会耗尽步数。
        if kind == "pick_heat_then_place" and heated_done and admissible:
            before_heat = len(admissible)
            admissible = [a for a in admissible if not a.startswith("heat ")]
            if len(admissible) < before_heat and to_print:
                print(f"[v4] 🔥 heat 已成功，去重: 已移除 {before_heat - len(admissible)} 条 heat 命令")

        # ---- v4 修复① (v8 对称补全): cool 去重——cool 成功后移除所有 cool 命令 ----
        if kind == "pick_cool_then_place" and cooled_done and admissible:
            before_cool = len(admissible)
            admissible = [a for a in admissible if not a.startswith("cool ")]
            if len(admissible) < before_cool and to_print:
                print(f"[v8] 🧊 cool 已成功，去重: 已移除 {before_cool - len(admissible)} 条 cool 命令")

        # ---- v5 修复④: look_at 任务拿到目标物体后物理移除 examine 命令 ----
        # EP60 教训: 拿到物体后仍反复 examine bed（死循环），永远不完成任务。
        # examine 只用于找物体；物体在手后禁用（只剩 go to desklamp / use desklamp 路径）。
        if kind == "look_at_obj" and look_at_got_target and admissible:
            before_ex = len(admissible)
            admissible = [a for a in admissible if not a.startswith("examine ")]
            if len(admissible) < before_ex and to_print:
                print(f"[v5] 🔦 look_at 已拿物体，禁用 examine: 移除 {before_ex - len(admissible)} 条")

        decision_prompt = init_prompt + history_prompt
        decision_prompt += f"\nCurrent Subtask ({current_subtask_idx+1}/{len(subtasks)}): {current_subtask}"

        if memory_text and mode == "eval":
            decision_prompt += f"\nRelevant Successful Memory:\n{memory_text}"

        if micro_reflections:
            decision_prompt += f"\nReflection Memory: {' '.join(micro_reflections)}"

        if require_think:
            decision_prompt += "\nNow you MUST output a thought to plan your next move. Start your output exactly with 'think:' and DO NOT output any physical action."
            think_grounding = build_think_grounding(kind, current_subtask, admissible, task_desc, visited_containers)
            if think_grounding:
                decision_prompt += "\n" + think_grounding
            if admissible:
                decision_prompt += "\nHint: Current available basic actions include: " + ", ".join(admissible[:20]) + "..."
        else:
            decision_prompt += "\n\n--- ACTION PHASE ---"
            decision_prompt += f"\nGoal: Execute a valid action to progress the current subtask: '{current_subtask}'."
            # 任务类型引导：look_at 必须 use 灯完成；heat 任务优先 heat 命令
            if kind == "look_at_obj":
                decision_prompt += (
                    "\nREMINDER: this is a look_at task. The task completes ONLY when you are "
                    "holding the target object next to the desklamp and execute 'use desklamp' "
                    "(turn the lamp on). 'examine' is only for inspecting containers, never completes this task."
                )
            if kind == "pick_heat_then_place" and admissible and not heated_done:
                heat_cmds = [a for a in admissible if a.startswith("heat ")]
                if heat_cmds:
                    decision_prompt += (
                        "\nPRIORITY: you are holding the item next to the microwave. "
                        "Execute the heat command NOW: " + heat_cmds[0]
                    )
            if kind == "pick_heat_then_place" and heated_done:
                decision_prompt += (
                    "\nREMINDER: the item is ALREADY heated and in your hand. "
                    "Do NOT heat it again - repeat heat actions waste steps. "
                    "Go to the target container and put/move it now. "
                    "NOTE: putting into a fridge does NOT require 'cool' first."
                )
            # ---- v5 修复①: 已检查容器提示（搜索阶段）----
            # 只读 WorldState.inspected 注入 prompt；单纯到达 closed 容器不算检查完成
            if visited_containers and current_subtask.startswith(("take", "find", "look")):
                visited_str = ", ".join(sorted(visited_containers))
                decision_prompt += (
                    f"\nSEARCH STATUS: you have ALREADY inspected: {visited_str}. "
                    f"The target object is NOT in those - do NOT go back to them. "
                    f"Move to a container you have NOT checked yet."
                )
            # ---- v7 修复②: pick_two 位置先验 ----
            # 第二次找同类物体时，优先回到第一次拿到物体的位置（同类物体常放在一起），
            # 而不是从头乱搜。fullset 里 pick_two 41% 的主因就是第二次搜索不带先验。
            if (
                kind == "pick_two_obj"
                and placed_instances
                and pick_two_found_at
                and current_subtask.startswith(("take", "find"))
            ):
                target_type2 = parse_target_object_type(task_desc) or "object"
                decision_prompt += (
                    f"\nPREVIOUS FIND: you found the first {target_type2} at {pick_two_found_at}. "
                    f"Objects of the same type are usually stored together - go to {pick_two_found_at} "
                    f"FIRST and take the second {target_type2} there, before searching anywhere else."
                )
            if admissible and any(a.startswith("take ") for a in admissible):
                # 物体类型提醒：任务指定什么类型就拿什么，绝不拿别的类型顶替
                target_type = parse_target_object_type(task_desc)
                if target_type:
                    take_ok = [a for a in admissible if a.startswith("take ") and target_type in a]
                    if take_ok:
                        decision_prompt += (
                            f"\nTARGET OBJECT TYPE: '{target_type}'. "
                            f"Take ONLY an object whose type matches '{target_type}'. "
                            f"Good candidates in AVAILABLE ACTIONS: {take_ok[0]}. "
                            f"Never take a different type (e.g. a mug when the task says cup, or a cup when it says mug)."
                        )
                    else:
                        cands = ordered_search_candidates(target_type, room_receptacles, visited_containers)
                        prior_types = [it["receptacle"] for it in load_location_priors().get(target_type, [])[:4]]
                        if cands:
                            decision_prompt += (
                                f"\nTARGET OBJECT TYPE: '{target_type}'. "
                                f"No '{target_type}' is currently takable - it is somewhere else. "
                                f"Do NOT take any other object type as a substitute. "
                                f"SEARCH PLAN (v9, learned from 3553 train games): '{target_type}' is most often "
                                f"found in {', '.join(prior_types) if prior_types else 'closed containers'}. "
                                f"UNCHECKED locations in THIS room, best-first: {', '.join(cands)}. "
                                f"Go to the FIRST unchecked location in this list, open it if closed, then MOVE ON - "
                                f"never re-check a container you already opened."
                            )
                        else:
                            decision_prompt += (
                                f"\nTARGET OBJECT TYPE: '{target_type}'. "
                                f"No '{target_type}' is currently takable and every known location has been "
                                f"checked. Re-examine likely containers carefully (open them and look). "
                                f"Do NOT take any other object type as a substitute."
                            )
                else:
                    decision_prompt += (
                        "\nREMINDER: take ONLY the object type named in the task "
                        "(e.g. task says 'cup' -> take a cup, NOT a mug; task says 'mug' -> take a mug, NOT a cup). "
                        "Substituting a different object type will fail the task."
                    )
            # ---- v10: 循环预警 ----
            # 循环计数>=2 时在 Act 阶段 prompt 显式警告，要求输出与最近动作
            # 不同的动作并与 think 一致。物理拦截见 act 解析后的 v10 守卫。
            if htl_engine.consecutive_loop_steps >= 2:
                recent_acts = " -> ".join(list(htl_engine.recent_actions)[-4:])
                decision_prompt += (
                    f"\nLOOP WARNING: your recent physical actions '{recent_acts}' repeated "
                    "without progress - you are stuck in a loop. Your NEXT action MUST be "
                    "DIFFERENT from these and MUST match your last thought exactly."
                )
            if admissible:
                actions_str = "\n".join([f"[{a}]" for a in admissible])
                decision_prompt += f"\n\nAVAILABLE ACTIONS:\n{actions_str}\n"
                decision_prompt += (
                    "\nYou MUST choose exactly ONE action from the AVAILABLE ACTIONS list above that best matches your last thought. "
                    "\nOutput ONLY the EXACT text inside the brackets [ ]. Do NOT output the brackets. Do NOT output 'Act:' or any punctuation."
                )

        # Rebuilt each decision; removed recovery never stays in history_prompt.
        decision_prompt += _recovery.prompt()
        raw_action = llm(decision_prompt, model=ACTOR_MODEL).strip()

        # ---- v8 修复①: Act 阶段多数投票（自洽性采样）----
        # temperature 默认 ~1.0 时边界任务每轮都是抛硬币（历史同配置三轮 76.7/80.0/83.3）。
        # 对 Act 阶段（本质是从 admissible 里选一个动作）采样 ACT_VOTES 次，取过半数
        # 的合法动作；无过半数时保留原始输出走正常解析。Think 阶段不投票（只影响叙述）。
        if not require_think and ACT_VOTES > 1 and admissible:
            cands = [match_admissible(raw_action, admissible)]
            for _ in range(ACT_VOTES - 1):
                cands.append(match_admissible(llm(decision_prompt, model=ACTOR_MODEL).strip(), admissible))
            valid = [c for c in cands if c]
            if valid:
                best, cnt = collections.Counter(valid).most_common(1)[0]
                if cnt * 2 > ACT_VOTES:
                    raw_action = best

        if require_think:
            action = raw_action
            if not action.lower().startswith("think:"):
                action = "think: " + action
            require_think = False
        else:
            action = None
            clean_raw = raw_action.replace("[", "").replace("]", "").replace("'", "").replace('"', "").strip().lower()

            if admissible:
                sorted_admissible = sorted(admissible, key=len, reverse=True)
                for valid_a in sorted_admissible:
                    if valid_a.lower() in clean_raw:
                        action = valid_a
                        break

                if action is None:
                    print(f"\n[Warning] 🚨 Action阶段大模型未输出合法动作: '{raw_action}'。强制兜底...")
                    action = pick_action_from_admissible(decision_prompt, admissible) if admissible else "look"
            else:
                action = clean_raw or "look"

            require_think = True

            # ---- v4 修复① 保险层: LLM 仍输出 heat 时强制拦截改写 ----
            # admissible 过滤 + PRIORITY 条件化之后理论上不会再出现，但 LLM 偶发输出
            # 非列表动作时会走兜底匹配，这里做最后一道物理拦截。
            if kind == "pick_heat_then_place" and heated_done and action.startswith("heat "):
                alt = [a for a in admissible if not a.startswith("heat ") and not a.startswith("cool ")]
                if alt:
                    pref = (
                        [a for a in alt if a.startswith("take ")]
                        or [a for a in alt if a.startswith("go to ")]
                        or [a for a in alt if a.startswith("put ") or a.startswith("move ")]
                        or alt
                    )
                    print(f"[v4] 🔥 拦截重复 heat '{action}' → 改写为 '{pref[0]}'")
                    action = pref[0]
                else:
                    print(f"[v4] 🔥 拦截重复 heat '{action}'（无替代动作，用 look）")
                    action = "look"

            # ---- E1/E2 兼容动作仲裁：替代旧 v7/v8/v9/v10 相互覆盖链 ----
            original_action = action
            action, declared, arbitration_reason = arbitrate_action(
                proposed=action,
                admissible=admissible,
                world=world,
                kind=kind,
                task_desc=task_desc,
                current_subtask=current_subtask,
                room_receptacles=room_receptacles,
                last_obs=last_obs,
                last_think=last_think,
                prev_declared=prev_declared,
                last_seen_at=last_seen_at,
                pick_two_found_at=pick_two_found_at,
                loop_steps=htl_engine.consecutive_loop_steps,
                recent_actions=list(htl_engine.recent_actions),
            )
            prev_declared = declared
            if action != original_action and to_print:
                print(f"[Guard/E1E2] 🧭 {arbitration_reason}: '{original_action}' → '{action}'")

        try:
            observation, reward, done, step_info = env.step([action])
        except Exception as e:
            # ALFWorld handcoded_expert 偶发 bug（如 IndexError: Cannot choose from an empty sequence），
            # 环境崩溃时该 episode 记为失败，避免整个 benchmark 中断。
            print(f"\n[Warning] 🚨 环境 step 异常: {str(e)[:200]}")
            print(f"[Warning] 该 episode 记为失败，继续下一个任务。")
            sys.stdout.flush()
            return 0, i - think_step, think_step, {
                "goal": task_desc,
                "kind": kind,
                "subtasks": subtasks,
                "trajectory": episode_traj,
                "success": 0,
                "steps": i - think_step,
                "invalid_count": invalid_count,
                "reflection_count": reflection_count,
                "removed_reflection_count": removed_reflection_count,
                "replan_count": replan_count,
                "heat_cmd_count": heat_cmd_count,
                "use_lamp_count": use_lamp_count,
                "retrieved_memory_count": len(retrieved_memories),
            }
        raw_observation = observation[0]
        observation = process_ob(raw_observation)
        reward = int(step_info["won"][0])
        done = bool(done[0])

        # 极其关键：必须更新 info，否则 admissible 永远停在旧状态。
        info = step_info

        is_think = action.startswith("think:")
        if is_think:
            observation = "OK."
            think_step += 1
            last_think = action  # v10: 供 think/act 一致性守卫使用

        if to_print:
            step_label = "Think" if is_think else f"Act {i-think_step}"
            print(f"{step_label}: {action}\nObs: {observation}")
            sys.stdout.flush()

        if not is_think:
            obs_lower = observation.lower()
            if any(x in obs_lower for x in ["nothing happens", "you can't", "you cannot", "not possible", "i don't understand"]):
                invalid_count += 1

            recent_traj.append((action, observation))
            if len(recent_traj) > 4:
                recent_traj.pop(0)

            episode_traj.append({
                "subtask": current_subtask,
                "action": action,
                "observation": observation,
            })

            # ---- E1: 世界状态更新（确定性，不依赖 LLM）----
            update_world_state(world, action, raw_observation)

            # E1: 关键顺序修复——动作后立刻推进计划，再判断 loss / reflection。
            post_idx = advance_satisfied_subtasks(
                subtasks,
                current_subtask_idx,
                world,
                goal_rt=goal_rt,
                goal_obj=goal_obj,
            )
            auto_advanced = post_idx > current_subtask_idx
            if auto_advanced:
                if to_print:
                    for sk in subtasks[current_subtask_idx:post_idx]:
                        print(f"[E1] ⏩ 动作后状态满足，自动跳过子任务: {sk}")
                    if post_idx < len(subtasks):
                        print(f"[Experiment Log] 🎯 当前执行小任务 ({post_idx+1}/{len(subtasks)}): {subtasks[post_idx]}")
                current_subtask_idx = post_idx
                micro_reflections.clear()
                reflection_inject_step = -1
                htl_engine.reset_loop_memory()
                htl_engine.consecutive_loop_steps = 0
                recent_traj.clear()

            if _recovery.enabled:
                recovery_facts, recovery_milestones = _recovery_facts(world)
                _recovery.observe(
                    proposed=match_admissible(raw_action, admissible) or raw_action,
                    executed=action, state_key=world.signature(),
                    facts=recovery_facts, milestones=recovery_milestones,
                    invalid=any(x in obs_lower for x in ["nothing happens", "you can't", "you cannot", "not possible", "i don't understand"]),
                    done=done, success=bool(reward), context=observation,
                    guard_reason=arbitration_reason)
            state_goal_ok = goal_satisfied(world, task_desc, kind)
            if state_goal_ok and reward:
                print("[E1] ✅ WorldState 与 env.won 一致：任务完成")
                return 1, i - 1 - think_step, think_step, {
                    "goal": task_desc,
                    "kind": kind,
                    "subtasks": subtasks,
                    "trajectory": episode_traj,
                    "success": 1,
                    "steps": i - 1 - think_step,
                    "invalid_count": invalid_count,
                    "reflection_count": reflection_count,
                    "removed_reflection_count": removed_reflection_count,
                    "replan_count": replan_count,
                    "heat_cmd_count": heat_cmd_count,
                    "use_lamp_count": use_lamp_count,
                    "retrieved_memory_count": len(retrieved_memories),
                }

            total_loss, l_loop = htl_engine.calculate_loss(
                len(subtasks),
                current_subtask_idx,
                action,
            )

            world_changed = (world.semantic_signature() != pre_action_semantic_sig) or auto_advanced
            if world_changed:
                # E1: 只有语义状态/子任务真正推进才清零循环；纯 location 变化不算进展。
                # cabinet1↔cabinet2 导航乒乓会继续累计并触发 replan/reflection。
                htl_engine.consecutive_loop_steps = 0
                htl_engine.reset_loop_memory()
                if micro_reflections:
                    micro_reflections.clear()
                    reflection_inject_step = -1

            # ---- 动作原语统计（验证 heat/look_at 修复效果）----
            if action.startswith("heat "):
                heat_cmd_count += 1
                # v4 修复①: heat 成功（Obs 含 "You heat"）→ 置位去重标志
                if "you heat" in obs_lower:
                    heated_done = True
            if action.startswith("cool ") and "you cool" in obs_lower:
                cooled_done = True
            if action.startswith("use ") and "lamp" in action:
                use_lamp_count += 1

            # ---- E1/Guard: inspected 由 Observation 更新；go to 只记 arrived，不等于 checked ----
            visited_containers = world.inspected

            # ---- v7 修复①: 更新最近观察文本与当前位置（守卫/先验用）----
            last_obs = raw_observation
            if action.startswith("go to ") and len(action.split()) >= 4:
                last_location = " ".join(action.split()[2:4])
            elif action.startswith(("open ", "close ")) and last_location:
                pass  # 开合容器不改变所在位置

            # ---- v7 修复②: pick_two 记录第一次拿到目标物的位置 ----
            if (
                kind == "pick_two_obj"
                and action.startswith("take ")
                and "you pick up" in obs_lower
                and not pick_two_found_at
                and last_location
            ):
                pick_two_found_at = last_location

            # ---- v9: 目标物最后目击位置（观察文本中出现目标实例即记录当前所在）----
            _tgt = parse_target_object_type(task_desc)
            if _tgt and re.search(rf"\b{_tgt} \d+\b", last_obs.lower()):
                last_seen_at = last_location

            # ---- v5 修复④: look_at 任务检测"已拿到目标物体"（take 成功）----
            if kind == "look_at_obj" and action.startswith("take ") and "you pick up" in obs_lower:
                look_at_got_target = True

            # ---- v8 修复②: 手持状态跟踪 ----
            # take 成功 → 记录手持实例与取出位置；put/move 成功 → 清空手持。
            if action.startswith("take ") and "you pick up" in obs_lower:
                tparts = action.split()
                if len(tparts) >= 3 and tparts[2].isdigit():
                    holding = (tparts[1], int(tparts[2]))
                    src = " ".join(tparts[4:6]) if len(tparts) >= 6 else ""
                    if src:
                        taken_from[holding] = src
            if action.startswith(("put ", "move ")) and ("You put the" in observation or "You move the" in observation):
                holding = None

            # ---- 记录已放置实例（防重取；pick_two 保持原语义"任何成功放置"，其余类别
            # 只对单实例容器类型确认完成——drawer/cabinet/countertop 等多实例容器按
            # 类型匹配会误吞"放错实例后需重拿重放"的纠正路径，不能按类型确认）----
            if (
                (action.startswith("put ") or action.startswith("move "))
                and ("You move the" in observation or "You put the" in observation)
            ):
                parts = action.split()
                if len(parts) >= 3 and parts[2].isdigit():
                    if kind == "pick_two_obj" or parse_put_receptacle(action) in SINGLETON_RECEPTACLES and parse_put_receptacle(action) == parse_target_receptacle(task_desc):
                        placed_instances.add((parts[1], int(parts[2])))
                        # E1: 放进目标容器成功 → 世界状态已记 placed，
                        # 由循环头的 advance_satisfied_subtasks 自动推进 put 类子任务

            # ---- 反思有效性检测：注入反思后 3 个物理动作内仍在循环 → 该反思无效，删除 ----
            # 用物理动作计数（而非迭代号 i，迭代含 think 步，会稀释检测窗口）
            phys_step = i - think_step
            if not _recovery.enabled and reflection_inject_step >= 0 and phys_step - reflection_inject_step >= 3:
                if l_loop == 1.0 and micro_reflections:
                    removed_reflection_count += 1
                    print(f"[Experiment Log] 🗑️ 反思无效(3个物理动作内仍在循环)，删除: {micro_reflections[-1][:80]}")
                    micro_reflections.pop()
                reflection_inject_step = -1

            # ---- 强制换策略：连续循环>=5步 或 反思被删2次 → 重新规划子任务，打破死循环 ----
            if not _recovery.enabled and (htl_engine.consecutive_loop_steps >= 5 or removed_reflection_count >= 2):
                replan_count += 1
                print(
                    f"[Experiment Log] 🔄 循环超限(loop_steps={htl_engine.consecutive_loop_steps}, "
                    f"反思删除={removed_reflection_count})，强制重新规划子任务"
                )
                subtasks = generate_subtasks(
                    task_desc,
                    memory_text=memory_text,
                    no_hard_rules=no_hard_rules,
                    kind=kind,
                )
                # E2: replan 使用 episode 初始 room_receptacles 做统一 grounding，
                # 不再依赖当前局部 observation。
                subtasks = ground_and_validate_subtasks(
                    subtasks,
                    room_receptacles,
                    kind,
                    state=world,
                    task_desc=task_desc,
                )
                current_subtask_idx = advance_satisfied_subtasks(
                    subtasks,
                    0,
                    world,
                    goal_rt=goal_rt,
                    goal_obj=goal_obj,
                )
                micro_reflections.clear()
                removed_reflection_count = 0
                reflection_inject_step = -1
                htl_engine = HeuristicLossEvaluator()
                recent_traj.clear()
                if to_print:
                    print(f"[Experiment Log] 📋 重新规划的小任务列表 (E2 验证后):")
                    for idx, st in enumerate(subtasks):
                        print(f"  {idx + 1}. {st}")
                    if current_subtask_idx < len(subtasks):
                        print(f"[Experiment Log] 🎯 当前执行小任务 ({current_subtask_idx+1}/{len(subtasks)}): {subtasks[current_subtask_idx]}")
                    elif subtasks:
                        print("[E1] 重规划后的计划已被当前世界状态全部满足。")
                sys.stdout.flush()
                # E2: 关键 continue——防止用重规划前的旧 loss / 旧 subtask 继续触发反思，
                # 也防止旧 world 推进逻辑污染新计划（下一轮循环头会重新 auto-skip）。
                continue

            # E1 门控：本轮世界状态有变化（进展）时不触发反思——
            # 防止 auto-skip 跳过的旧子任务残留在循环缓冲里造成"假循环"。
            if not _recovery.enabled and ((total_loss > 0.75 or l_loop == 1.0) and not world_changed) and not disable_reflection:
                reflection_count += 1
                print(f"[Experiment Log] Loss过大({total_loss:.2f})陷入死局，触发对比反思！")

                # 只在失败时检索成功 memory，用于 failed trajectory vs successful trajectory 对比。
                # --no_memory 消融: 跳过记忆检索，直接用 micro_reflect（无对比记忆）。
                # same_kind_only=True: 只检索同类成功轨迹，避免跨类型"有毒记忆"误导对比反思。
                retrieved_for_reflection = []
                if not no_memory:
                    retrieved_for_reflection = memory_db.retrieve(task_desc, kind, top_k=2, same_kind_only=True)
                print(f"[Experiment Log] Retrieved successful memories for reflection: {len(retrieved_for_reflection)}")

                reflection = comparative_reflect(
                    current_subtask,
                    recent_traj,
                    retrieved_for_reflection,
                )
                print(f"[Experiment Log] 获得对比反思记忆: {reflection}")
                micro_reflections.append(reflection)
                reflection_inject_step = i - think_step
                htl_engine.reset_loop_memory()
            else:
                if (not auto_advanced) and check_subtask_done(current_subtask, action, observation):
                    print(f"[Experiment Log] ✅ 子任务完成: {current_subtask}")
                    current_subtask_idx += 1

                    if current_subtask_idx < len(subtasks) and to_print:
                        print(f"[Experiment Log] 🎯 当前执行小任务 ({current_subtask_idx+1}/{len(subtasks)}): {subtasks[current_subtask_idx]}")

                    micro_reflections.clear()
                    reflection_inject_step = -1
                    htl_engine.reset_loop_memory()
                    htl_engine.consecutive_loop_steps = 0  # 子任务完成 = 有进展，清零循环计数
                    recent_traj.clear()

        history_prompt += f" {action}\n{observation}\n>"

        if done:
            return reward, i - think_step, think_step, {
                "goal": task_desc,
                "kind": kind,
                "subtasks": subtasks,
                "trajectory": episode_traj,
                "success": reward,
                "steps": i - think_step,
                "invalid_count": invalid_count,
                "reflection_count": reflection_count,
                "removed_reflection_count": removed_reflection_count,
                "replan_count": replan_count,
                "heat_cmd_count": heat_cmd_count,
                "use_lamp_count": use_lamp_count,
                "retrieved_memory_count": len(retrieved_memories),
            }

        if i - think_step >= max_physical_steps:
            return 0, max_physical_steps, think_step, {
                "goal": task_desc,
                "kind": kind,
                "subtasks": subtasks,
                "trajectory": episode_traj,
                "success": 0,
                "steps": max_physical_steps,
                "invalid_count": invalid_count,
                "reflection_count": reflection_count,
                "removed_reflection_count": removed_reflection_count,
                "replan_count": replan_count,
                "heat_cmd_count": heat_cmd_count,
                "use_lamp_count": use_lamp_count,
                "retrieved_memory_count": len(retrieved_memories),
            }

    return 0, max_physical_steps, think_step, {
        "goal": task_desc,
        "kind": kind,
        "subtasks": subtasks,
        "trajectory": episode_traj,
        "success": 0,
        "steps": max_physical_steps,
        "invalid_count": invalid_count,
        "reflection_count": reflection_count,
        "removed_reflection_count": removed_reflection_count,
        "replan_count": replan_count,
        "heat_cmd_count": heat_cmd_count,
        "use_lamp_count": use_lamp_count,
        "retrieved_memory_count": len(retrieved_memories),
    }


# ==================== 6. Benchmark 主循环 ====================

def run_benchmark(
    mode: str,
    split: str,
    num_envs: int,
    memory_path: str,
    max_physical_steps: int,
    quiet: bool = False,
    no_memory: bool = False,
    disable_reflection: bool = False,
    skip_envs: int = 0,
    memory_on_demand: bool = False,
    no_hard_rules: bool = False,
    max_episode_steps: Optional[int] = None,
) -> None:
    assert mode in {"build_memory", "eval"}

    # max_episode_steps 控制环境侧硬上限（think+act 合计）。
    # None → 走 config 的 50（物理动作约 25，标准预算）；
    # 设 120 → 物理动作约 60（放宽预算实验，突破 25 步天花板）。
    env = make_env(split=split, batch_size=1, max_episode_steps=max_episode_steps)
    # P0: build_memory 模式创建独立专家 env，与主 env 同步 reset（已验证 reset 推进
    # 同一 shuffle 序列的下一个 game）。agent 失败的任务由专家轨迹补全入库，
    # 解决"记忆库只存 agent 本来就会的简单任务"的 success bias。
    expert_env = None
    expert_info: Optional[Dict[str, Any]] = None
    if mode == "build_memory":
        # 专家 env 用 150 步预算（对齐 config 的 expert_timeout_steps=150）。
        # 主 env 仍用 50 步（agent 由 max_physical_steps 提前终止，不受影响）。
        expert_env = make_env(split=split, batch_size=1, max_episode_steps=150)
    memory_db = MemoryDB(memory_path)

    print("=" * 70)
    print(f"Mode: {mode}")
    print(f"Split: {split}")
    print(f"Memory path: {memory_path}")
    print(f"Loaded memories: {len(memory_db)}")
    print(f"Actor model: {ACTOR_MODEL}")
    print(f"Evaluator model: {EVALUATOR_MODEL}  # remote big model")
    print("=" * 70)

    task_names = list(TASK_PREFIXES.keys())
    cnts = {k: 0 for k in task_names}
    rs = {k: 0 for k in task_names}
    success_steps = {k: 0 for k in task_names}
    think_steps = {k: 0 for k in task_names}
    invalid_counts = {k: 0 for k in task_names}
    reflection_counts = {k: 0 for k in task_names}
    removed_reflection_counts = {k: 0 for k in task_names}
    replan_counts = {k: 0 for k in task_names}
    heat_cmd_counts = {k: 0 for k in task_names}
    use_lamp_counts = {k: 0 for k in task_names}
    # 每任务独立指标（按任务类型汇总）
    api_calls_kind = {k: 0 for k in task_names}
    tokens_kind = {k: 0 for k in task_names}
    elapsed_kind = {k: 0.0 for k in task_names}
    success_elapsed_kind = {k: 0.0 for k in task_names}
    # 每个 episode 的明细（用于逐任务报告）
    episode_details: List[Dict[str, Any]] = []

    saved_memory_count = 0

    # 支持跳过前 skip_envs 个任务（从中断处继续，避免重复跑已完成的任务）
    for _ in range(skip_envs):
        env.reset()
        if expert_env is not None:
            _ob_e, expert_info = expert_env.reset()

    for ep in range(num_envs):
        ob_list, info = env.reset()
        # 专家 env 与主 env 同步推进（同一 game 的初始状态）
        if expert_env is not None:
            _ob_e, expert_info = expert_env.reset()
        ob = "\n".join(ob_list[0].split("\n\n")[1:])
        name = parse_name_from_info(info)
        kind = parse_kind_from_info(info)

        print("\n" + "-" * 70)
        print(f"[Episode {ep+1}/{num_envs}] {name}")
        print(f"Kind: {kind}")

        if kind not in cnts:
            print(f"[Warning] Unknown task kind: {kind}, skip.")
            continue

        prompt = "Interact with a household to solve a task.\nHere is the task.\n"

        # 每任务独立指标：记录快照，episode 结束后算差值
        api_before = API_CALL_COUNT
        tokens_before = TOTAL_TOKENS
        t0 = time.time()

        success, p_steps, t_steps, record = alfworld_run(
            env=env,
            prompt=prompt,
            memory_db=memory_db,
            mode=mode,
            to_print=not quiet,
            ob=ob,
            info=info,
            max_physical_steps=max_physical_steps,
            no_memory=no_memory,
            disable_reflection=disable_reflection,
            memory_on_demand=memory_on_demand,
            no_hard_rules=no_hard_rules,
        )

        ep_api_calls = API_CALL_COUNT - api_before
        ep_tokens = TOTAL_TOKENS - tokens_before
        ep_elapsed = time.time() - t0

        cnts[kind] += 1
        rs[kind] += success
        invalid_counts[kind] += record.get("invalid_count", 0)
        reflection_counts[kind] += record.get("reflection_count", 0)
        removed_reflection_counts[kind] += record.get("removed_reflection_count", 0)
        replan_counts[kind] += record.get("replan_count", 0)
        heat_cmd_counts[kind] += record.get("heat_cmd_count", 0)
        use_lamp_counts[kind] += record.get("use_lamp_count", 0)

        if success:
            success_steps[kind] += p_steps
            think_steps[kind] += t_steps
            success_elapsed_kind[kind] += ep_elapsed

        if mode == "build_memory":
            if success:
                # agent 自己成功 → P0 结构化 schema 记忆（source=agent）
                memory_item = build_memory_item(
                    goal=record["goal"],
                    kind=record["kind"],
                    subtasks=record["subtasks"],
                    traj=record["trajectory"],
                    steps=record["steps"],
                    invalid_count=record.get("invalid_count", 0),
                    reflection_count=record.get("reflection_count", 0),
                    source="agent",
                    task_name=name,
                    split=split,
                )
                memory_db.append(memory_item)
                saved_memory_count += 1
                seq = memory_item["rule"].get("sequence") or []
                print(f"[Memory] Agent success saved. steps={memory_item['steps']} "
                      f"order={' -> '.join(seq[:6]) if seq else '-'}")
            elif expert_env is not None:
                # P0: agent 失败 → 专家轨迹补全（success bias 的解法）
                # expert_env 仍停在该 game 的初始状态（主 env 的折腾不影响它）
                expert_traj, expert_won = expert_rollout(expert_env, expert_info, max_steps=150)
                if expert_won:
                    cleaned_expert = clean_trajectory(expert_traj)
                    # 专家的动作序列即最优 subtask 序列（去掉 look/inventory 探索噪声）
                    expert_subtasks = [
                        s["action"] for s in cleaned_expert
                        if not s["action"].startswith(("look", "inventory"))
                    ]
                    memory_item = build_memory_item(
                        goal=record["goal"],
                        kind=record["kind"],
                        subtasks=expert_subtasks,
                        traj=expert_traj,
                        steps=len(cleaned_expert),
                        invalid_count=0,
                        reflection_count=0,
                        source="expert",
                        task_name=name,
                        split=split,
                    )
                    memory_db.append(memory_item)
                    saved_memory_count += 1
                    seq = memory_item["rule"].get("sequence") or []
                    print(f"[Memory] ✨ Expert completed FAILED task, saved. "
                          f"steps={len(cleaned_expert)} "
                          f"order={' -> '.join(seq[:6]) if seq else '-'}")
                else:
                    print(f"[Memory] Expert also failed (won={expert_won}, "
                          f"steps={len(expert_traj)}), no memory saved.")

        total_cnt = sum(cnts.values())
        total_rs = sum(rs.values())
        print(
            f"[Progress] ep={ep+1} r={success} "
            f"overall={total_rs}/{max(1,total_cnt)}={total_rs/max(1,total_cnt):.1%} "
            f"saved_memories={saved_memory_count} loaded+new={len(memory_db)}"
        )

        # 每任务独立指标记录（按任务类型汇总）
        api_calls_kind[kind] += ep_api_calls
        tokens_kind[kind] += ep_tokens
        elapsed_kind[kind] += ep_elapsed
        episode_details.append({
            "ep": ep + 1,
            "name": name,
            "kind": kind,
            "success": success,
            "api_calls": ep_api_calls,
            "tokens": ep_tokens,
            "elapsed": round(ep_elapsed, 2),
            "physical_steps": p_steps,
            "think_steps": t_steps,
            "total_steps": p_steps + t_steps,
            "invalid": record.get("invalid_count", 0),
            "reflections": record.get("reflection_count", 0),
            "removed_refl": record.get("removed_reflection_count", 0),
            "replans": record.get("replan_count", 0),
            "heat_cmds": record.get("heat_cmd_count", 0),
            "lamp_uses": record.get("use_lamp_count", 0),
        })

    total_cnt = sum(cnts.values())
    total_rs = sum(rs.values())

    print("\n\n" + "=" * 70)
    print("FINAL BENCHMARK RESULTS")
    print("=" * 70)
    print(f"Overall Success Rate: {total_rs} / {total_cnt} ({total_rs / max(1, total_cnt):.1%})")
    print(f"Memory DB size: {len(memory_db)}")
    if mode == "build_memory":
        print(f"Newly saved memories: {saved_memory_count}")
    print("-" * 70)

    print("Detailed Breakdown by Task Type:")
    for kind in task_names:
        c = cnts[kind]
        r = rs[kind]
        rate = r / max(1, c)
        avg_api = api_calls_kind[kind] / max(1, c)
        avg_tok = tokens_kind[kind] / max(1, c)
        avg_el = elapsed_kind[kind] / max(1, c)
        avg_ok_steps = success_steps[kind] / max(1, r)
        print(
            f"  - {kind:s}: {r:3d} / {c:3d} ({rate:6.1%}) "
            f"invalid={invalid_counts[kind]} reflections={reflection_counts[kind]} "
            f"refl_deleted={removed_reflection_counts[kind]} replans={replan_counts[kind]} "
            f"heat_cmds={heat_cmd_counts[kind]} lamp_uses={use_lamp_counts[kind]} "
            f"api={api_calls_kind[kind]:3d}({avg_api:.1f}/task) tok={tokens_kind[kind]:6d}({avg_tok:.0f}/task) "
            f"time={elapsed_kind[kind]:7.1f}s({avg_el:.1f}s/task) ok_steps={avg_ok_steps:.1f}"
        )

    print("-" * 70)
    print("Efficiency Metrics for Successful Tasks:")
    avg_act = sum(success_steps.values()) / max(1, total_rs)
    avg_thk = sum(think_steps.values()) / max(1, total_rs)
    avg_ok_time = sum(success_elapsed_kind.values()) / max(1, total_rs)
    print(f"  - Avg Physical Steps: {avg_act:.1f}")
    print(f"  - Avg Thinking Steps: {avg_thk:.1f}")
    print(f"  - Avg Success Time: {avg_ok_time:.1f}s")
    print("-" * 70)
    print("Cost Metrics (All Tasks):")
    total_api = sum(api_calls_kind.values())
    total_tok = sum(tokens_kind.values())
    total_el = sum(elapsed_kind.values())
    print(f"  - Total API Calls: {total_api} (avg {total_api / max(1, total_cnt):.1f}/task)")
    print(f"  - Total Tokens: {total_tok} (avg {total_tok / max(1, total_cnt):.0f}/task)")
    print(f"  - Total Time: {total_el:.1f}s (avg {total_el / max(1, total_cnt):.1f}s/task)")
    print("-" * 70)
    print("Per-Episode Details:")
    print(f"  {'ep':>4} {'kind':<24} {'ok':>2} {'api':>4} {'tokens':>7} {'sec':>7} {'p_steps':>7} {'t_steps':>7} {'invalid':>7} {'refl':>4} {'del':>3} {'replan':>6} {'heat':>4} {'lamp':>4}")
    for d in episode_details:
        print(
            f"  {d['ep']:>4} {d['kind']:<24} {d['success']:>2} {d['api_calls']:>4} "
            f"{d['tokens']:>7} {d['elapsed']:>7.1f} {d['physical_steps']:>7} "
            f"{d['think_steps']:>7} {d['invalid']:>7} {d['reflections']:>4} "
            f"{d['removed_refl']:>3} {d['replans']:>6} {d['heat_cmds']:>4} {d['lamp_uses']:>4}"
        )
    print("=" * 70)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["build_memory", "eval"], required=True)
    parser.add_argument("--split", type=str, default="train")
    parser.add_argument("--num_envs", type=int, default=30)
    parser.add_argument("--memory_path", type=str, default="memory_db.jsonl")
    parser.add_argument("--max_physical_steps", type=int, default=60, help="Physical action budget per episode.")
    parser.add_argument("--quiet", action="store_true", help="Suppress per-step logs (default is verbose)")
    parser.add_argument("--verbose", action="store_true", help="Print detailed logs (default behavior; kept for compatibility)")
    # 消融实验开关
    parser.add_argument("--no_memory", action="store_true",
                        help="Ablation E2: disable memory retrieval entirely (retrieved_for_reflection = [])")
    parser.add_argument("--disable_reflection", action="store_true",
                        help="Ablation E3: disable comparative reflection trigger (loss>0.75 no longer fires reflection)")
    parser.add_argument("--memory_on_demand", action="store_true",
                        help="On-demand memory: no planning-time injection; retrieve only when stuck (loss high). "
                             "Boundary-condition fix: easy tasks get zero interference, hard tasks get rescue.")
    parser.add_argument("--no_hard_rules", action="store_true",
                        help="Ablation: remove the 7 handwritten guidelines + 3 examples from the planning prompt. "
                             "Quantifies the net contribution of hard-coded domain knowledge (route B baseline).")
    parser.add_argument("--skip_envs", type=int, default=0,
                        help="Skip first N tasks (resume from interruption; keeps already-built memories)")
    parser.add_argument("--max_episode_steps", type=int, default=None,
                        help="Env hard limit on total steps (think+act). None -> config 50 (~25 physical acts). "
                             "Set 120 for the relaxed 60-physical-step experiment.")
    add_recovery_arguments(parser)
    args = parser.parse_args()
    configure_recovery(args)
    if args.recovery_mode != "legacy":
        if args.mode != "eval":
            parser.error("Shared recovery requires eval and a frozen memory bank")
        if args.no_memory or args.disable_reflection or args.memory_on_demand:
            parser.error("Use --recovery-mode for shared ablations; legacy memory flags cannot be combined")
    return args


if __name__ == "__main__":
    args = parse_args()
    run_benchmark(
        mode=args.mode,
        split=args.split,
        num_envs=args.num_envs,
        memory_path=args.memory_path,
        max_physical_steps=args.max_physical_steps,
        quiet=args.quiet,
        no_memory=args.no_memory,
        disable_reflection=args.disable_reflection,
        skip_envs=args.skip_envs,
        memory_on_demand=args.memory_on_demand,
        no_hard_rules=args.no_hard_rules,
        max_episode_steps=args.max_episode_steps,
    )
