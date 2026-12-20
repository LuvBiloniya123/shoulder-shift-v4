import ast, types

src = open(r"SHOULDER_SHIFT_v4_FINAL_FIXED.py", encoding="utf-8").read()
tree = ast.parse(src)
mod = types.ModuleType("prod_transition")
for node in tree.body:
    if isinstance(node, ast.FunctionDef) and node.name == "update_transition_state":
        exec(compile(ast.Module(body=[node], type_ignores=[]), "<prod>", "exec"), mod.__dict__)
        break

def eval_seq(seq):
    st = {"shoulder_frames": 0, "on_edge_frames": 0, "carriageway_frames": 0, "shoulder_start_edge_dist": None, "logged": False, "last_frame": 1}
    evs = []
    for idx, (reg, dist) in enumerate(seq, 1):
        trig, sh = mod.update_transition_state(st, reg, dist, idx)
        if trig:
            st["logged"] = True
            evs.append((idx, sh))
    return evs

assert len(eval_seq([("shoulder", -20)]*5 + [("on_edge", 0)]*2 + [("carriageway", 15)]*3)) == 1
print("PASS 1: gradual shoulder -> on_edge -> carriageway")
assert len(eval_seq([("shoulder", -20)]*5 + [("uncertain", None)]*1 + [("carriageway", 15)]*3)) == 0
print("PASS 2: uncertain edge reset")
assert len(eval_seq([("shoulder", -20)]*12)) == 0
print("PASS 3: shoulder-only negative")
assert len(eval_seq([("carriageway", 20)]*5 + [("on_edge", 0)]*2 + [("shoulder", -20)]*5)) == 0
print("PASS 4: reverse movement negative")
assert len(eval_seq([("shoulder", -20)]*5 + [("on_edge", 0)]*9 + [("carriageway", 15)]*3)) == 0
print("PASS 5: >8 consecutive on_edge frames resets transition")
assert len(eval_seq([("shoulder", -20)]*5 + [("on_edge", 0)]*8 + [("carriageway", 15)]*3)) == 1
print("PASS 6: brief on_edge sequence within 8-frame allowance preserves shoulder history")
print("ALL 6 PRODUCTION UNIT TESTS PASSED!")
