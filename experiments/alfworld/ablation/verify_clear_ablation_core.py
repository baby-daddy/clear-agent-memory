"""Behavioral checks of observable grounding and isolated ablation branches."""
import copy, json
from clear_ablation_core import *


def state():
    s = ObservableState("put a mug in a cabinet", "mug", "cabinet", "pick_and_place")
    s.update("", "You see a cabinet 1, a drawer 1 and a countertop 1.", ["go to drawer 1"], 0)
    return s


def candidate(s, effect, use, actions=None, delay=0):
    c = {"decision":"accept", "role_bindings":{}, "premise_values":[],
         "actions": actions or [s.admissible[0]], "effect_target":effect,
         "use_target":use,"delay":delay}
    c, error = parse_candidate(json.dumps(c),s,{"op":"held","subject":"mug"},[])
    assert c and error is None
    return c


def main():
    checks = []
    s = state()
    assert s.predicate({"op":"open","subject":"cabinet 1"}) is None
    s.update("go to drawer 1","You arrive at drawer 1. The drawer 1 is closed.",["open drawer 1"],1)
    assert s.predicate({"op":"open","subject":"drawer 1"}) == 0
    s.update("open drawer 1","You open drawer 1. In drawer 1, you see a mug 2.",["take mug 2 from drawer 1"],2)
    assert s.predicate({"op":"located","subject":"mug 2","value":"drawer 1"}) == 1
    assert s.predicate({"op":"held","subject":"mug"}) is None
    s.update("take mug 2 from drawer 1","You pick up the mug 2 from the drawer 1.",["go to cabinet 1"],3)
    assert s.predicate({"op":"held","subject":"mug"}) == 1
    assert s.goal_value() == 0
    checks.append("unknown is distinct from explicit negative; stable object IDs grounded in feedback")

    # Opening an empty cupboard works but does not establish the blocked taking
    # premise. C1 confirms only execution/effect; C0 retains the unknown usefulness.
    s = state()
    s.admissible = ["open drawer 1"]
    c = candidate(s,{"op":"open","subject":"drawer 1"},{"op":"held","subject":"mug"})
    c0,c1=copy.deepcopy(c),copy.deepcopy(c)
    s.update("open drawer 1","You open drawer 1. In drawer 1, you see a plate 1.",[],1)
    v0=verify(c0,s,"open drawer 1",mode="C0")
    v1=verify(c1,s,"open drawer 1",mode="C1")
    assert v0["Exec"] == v0["Eff"] == 1 and v0["Use"] is None
    assert v0["conclusion"] == "unresolved" and v1["conclusion"] == "valid"
    checks.append("C1 changes usefulness decision only; unsupported C0 usefulness remains unknown")

    # A delayed predicate cannot confirm early even when visible state happens
    # already to satisfy its target. All groups use the frozen maturity time.
    s=state(); s.admissible=["open drawer 1"]
    c=candidate(s,{"op":"open","subject":"drawer 1"},{"op":"open","subject":"drawer 1"},delay=3)
    s.update("open drawer 1","You open drawer 1.",[],1)
    assert verify(c,s,"open drawer 1")["conclusion"] == "unresolved"
    s.update("look","You see drawer 1.",[],3)
    assert verify(c,s,"look")["conclusion"] == "unresolved"
    s.update("look","You see drawer 1.",[],4)
    assert verify(c,s,"look")["conclusion"] == "valid"
    checks.append("maturity waits the predeclared three steps")

    # A partial two-command execution with negative current target must not be
    # called an ineffective repair before its remaining command can run.
    s=state(); s.admissible=["go to drawer 1"]
    c=candidate(s,{"op":"open","subject":"drawer 1"},{"op":"open","subject":"drawer 1"},["go to drawer 1","open drawer 1"])
    s.update("go to drawer 1","You arrive at drawer 1. The drawer 1 is closed.",["open drawer 1"],1)
    v=verify(c,s,"go to drawer 1")
    assert v["Exec"] is None and v["Eff"] == 0 and v["conclusion"] == "unresolved"
    s.update("open drawer 1","You open drawer 1.",[],2)
    assert verify(c,s,"open drawer 1")["conclusion"] == "valid"
    checks.append("unfinished actions do not turn prematurity into failed effectiveness")

    # Text churn suppresses only the A1 evidence-based stagnation signal. Ensure
    # no action cycle is present in this particular stress trace.
    base = state()
    semantic,text=Detector("semantic"),Detector("text")
    for step in range(5):
        h={"step":step,"action":f"go to location {step}","state_hash":str(step),
           "observation":f"No new task fact.\n运行注记 CASE {step}","goals":[],"goal_value":None,
           "new_evidence":[],"invalid":False}
        a=semantic.observe(h,{"slot":True})
        b=text.observe(h,{"slot":True})
    assert a["suggested"] and not b["suggested"]
    assert strip_notes(h["observation"]) == "No new task fact."
    checks.append("A0 ignores artificial run notes and A1 reads full text")

    s=state(); s.admissible=["open drawer 1"]
    c=candidate(s,{"op":"open","subject":"drawer 1"},{"op":"open","subject":"drawer 1"})
    s.update("open drawer 1","You open drawer 1.",[],1)
    assert verify(c,s,"open drawer 1",force_guard=True)["close_reason"] == "guard_broken"
    assert verify(copy.deepcopy(c),s,"look",budget_ok=False)["conclusion"] == "censored"
    checks.append("shared protection and budget constraints precede confirmation")

    for key, changed in (("PA","evidence"),("PB","comparative"),("PC","verification")):
        assert [k for k in CONFIGS["P0"] if CONFIGS["P0"][k] != CONFIGS[key][k]] == [changed]
    p1=generation_prompt(state(),[],{}, {}, [],False)
    assert "Role mapping and premise comparison are not requested" in p1
    checks.append("P configurations differ in exactly the declared mechanism")
    print(json.dumps({"passed":len(checks),"checks":checks},ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
