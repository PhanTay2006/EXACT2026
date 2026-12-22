import math
import re
import z3

from app.schema.payload import QueryRequest
from app.util.llm_client import generate_vllm
from app.core.config import cfg

def get_task2_system_prompt():
    return (
        "You are an expert physics tutor specializing in electric circuits and electrostatics. "
        "Your task is to solve physics problems accurately using a tool-calling workflow.\n\n"
        "Classify and format your response strictly based on these 3 cases:\n\n"
        "► CASE 1: NUMERICAL PROBLEMS WITH DIRECT SI UNITS (No unit conversion needed)\n"
        "1. REASONING: Break down your logic using 'Step 1:', 'Step 2:', etc.\n"
        "2. Z3 COMMAND: Formulate equations using standard SI units. Wrap it EXACTLY in `[Z3: ...; FIND: variable]` and STOP generating immediately to let the tool run.\n"
        "3. FINAL ANSWER: Once the tool returns the value, output the final answer directly as `#### value #### unit` (e.g., `#### 5.0 #### A`). If no unit, use `none`.\n\n"
        "► CASE 2: NUMERICAL PROBLEMS REQUIRING UNIT CONVERSION OR INVERSE\n"
        "1. REASONING: Break down the physical relationships in SI units. Identify that the requested target unit requires scaling (e.g., to cm, nC, mA) or an inverse (1/R).\n"
        "2. Z3 COMMAND: Formulate standard SI equations. Wrap it EXACTLY in `[Z3: ...; FIND: variable]` using the raw SI variable and STOP generating.\n"
        "3. FINAL ANSWER: When the tool returns the raw SI value, perform the conversion or inverse calculation explicitly, then conclude with `#### converted_value #### unit`.\n\n"
        "► CASE 3: THEORETICAL / SYMBOLIC / MULTIPLE-ANSWER PROBLEMS\n"
        "1. REASONING: Break down your conceptual or symbolic logic step-by-step.\n"
        "2. FINAL ANSWER: Do NOT use Z3 commands. Conclude directly with the text or expression using the format `#### values #### units`. If there are multiple answers, separate them with semicolons (e.g., `#### 1.0; 0.61 #### cm; %`). If no unit is needed, use `none`.\n\n"
        "CRITICAL Z3 SYNTAX RULES TO AVOID RUNTIME CRASHES:\n"
        "- SEPARATOR: Every equation and the final `FIND:` command MUST be separated strictly by a semicolon `;` inside the `[Z3: ...]` block.\n"
        "- NO DECLARATIONS: Do NOT import libraries or declare variables using `Real()` or `Symbol()`. Write raw mathematical relations directly (e.g., `V = I * R; R = 10; I = 2; FIND: V`). Variables are auto-instantiated.\n"
        "- POWER OPERATOR: Use `**` or `^` for exponents (e.g., r**2).\n"
        "- TRIGONOMETRY CONSTRAINT: The functions `sin()`, `cos()`, and `tan()` ONLY accept numeric constants (e.g., `sin(pi/6)`). Do NOT pass a symbolic variable inside them (e.g., `sin(alpha)` is strictly forbidden and will crash the tool). Evaluate angles numerically during the REASONING step before putting them into Z3."
    )

def wrap_math(func):
    def wrapper(x):
        if isinstance(x, (int, float)): return func(x)
        raise TypeError(f"Symbolic not supported")
    return wrapper
def wrap_radians(x): return math.radians(x) if isinstance(x, (int, float)) else x * math.pi / 180
def wrap_degrees(x): return math.degrees(x) if isinstance(x, (int, float)) else x * 180 / math.pi
def z3_max(*args):
    if not args: return 0
    res = args[0]
    for val in args[1:]: res = z3.If(val > res, val, res)
    return res
def z3_min(*args):
    if not args: return 0
    res = args[0]
    for val in args[1:]: res = z3.If(val < res, val, res)
    return res

class Z3Env(dict):
    def __init__(self, solver, var_dict, base_env):
        super().__init__()
        self.solver = solver
        self.var_dict = var_dict
        self.update(base_env)
    def __getitem__(self, key):
        if key in self: return super().__getitem__(key)
        if key not in self.var_dict:
            var_obj = z3.Real(key)
            self.var_dict[key] = var_obj
            if key.startswith(('m', 't', 'C', 'R', 'L', 'f', 'T', 'Z', 'S', 'r', 'd')):
                self.solver.add(var_obj >= 0)
        return self.var_dict[key]

def execute_tool_local(agent_text):
    agent_text = str(agent_text)
    z3_match = re.search(r'\[Z3:(.*?)\]', agent_text, re.DOTALL)
    if not z3_match: return None, [], "NO_Z3_BLOCK"
    commands = z3_match.group(1).strip().split(';')
    solver = z3.Solver()
    var_dict, target_vars = {}, []
    base_env = {
        'z3': z3, 'pi': math.pi, 'sin': wrap_math(math.sin), 'cos': wrap_math(math.cos), 'tan': wrap_math(math.tan),
        'acos': wrap_math(math.acos), 'asin': wrap_math(math.asin), 'atan': wrap_math(math.atan),
        'sqrt': z3.Sqrt, 'Sqrt': z3.Sqrt, 'abs': lambda x: z3.If(x>=0, x, -x),
        'radians': wrap_radians, 'degrees': wrap_degrees, 'If': z3.If, 'max': z3_max, 'min': z3_min, 'Real': z3.Real
    }
    z3_env = Z3Env(solver, var_dict, base_env)

    try:
        for cmd in commands:
            cmd = cmd.strip()
            if not cmd or 'import ' in cmd: continue
            if cmd.startswith("FIND:"):
                target_vars = [v.strip() for v in cmd.replace("FIND:", "").split(',')]
                continue
            cmd = cmd.replace('^', '**')
            if '==' in cmd: solver.add(eval(cmd, {"__builtins__": None}, z3_env))
            elif '=' in cmd:
                left, right = cmd.split('=', 1)
                left, right = left.strip(), right.strip()
                if not re.match(r'^[a-zA-Z_][a-zA-Z0-9_]*$', left): solver.add(eval(f"{left} == {right}", {"__builtins__": None}, z3_env))
                else:
                    right_val = eval(right, {"__builtins__": None}, z3_env)
                    if isinstance(right_val, (int, float)):
                        z3_env[left] = right_val
                        if left not in var_dict: var_dict[left] = z3.Real(left)
                        solver.add(var_dict[left] == right_val)
                    else: solver.add(z3_env[left] == right_val)

        if not target_vars: return None, [], "NO_TARGET_VAR"
        if solver.check() == z3.sat:
            model_z3 = solver.model()
            eval_dict = base_env.copy()
            for k, v in z3_env.items():
                if isinstance(v, (int, float)): eval_dict[k] = v
            for d in model_z3.decls():
                try:
                    ans = model_z3[d]
                    if hasattr(ans, 'approx'): ans = ans.approx(10)
                    if hasattr(ans, 'as_string'):
                        s = ans.as_string().replace('?', '')
                        val = float(s.split('/')[0]) / float(s.split('/')[1]) if '/' in s else float(s)
                        eval_dict[d.name()] = val
                except: pass

            extracted_floats = []
            for tv in target_vars:
                try:
                    val = eval(tv, {"__builtins__": None}, eval_dict)
                    extracted_floats.append(float(val))
                except: pass
            if extracted_floats: return "OK", extracted_floats, "SUCCESS"
            return None, [], "EVAL_FAIL"
        else: return None, [], "UNSAT"
    except Exception as e: return None, [], f"CRASH: {type(e).__name__}"

def process_for_api(z3_raw_val, p_unit_str):
    if z3_raw_val is None: return None, ""
    p_unit = str(p_unit_str).strip()
    if p_unit.lower() in ['nan', 'none', '', '[error]']: return z3_raw_val, p_unit
    factor, should_round = 1.0, False
    u_lower = p_unit.lower()
    
    if u_lower in ['nc', 'nj', 'nf']: factor, should_round = 1e9, True
    elif u_lower in ['pf', 'pc']: factor, should_round = 1e12, True
    elif u_lower in ['μc', 'µc', 'uc', 'μj', 'µj', 'uj']: factor, should_round = 1e6, True
    elif u_lower in ['mh', 'mt']: factor, should_round = 1e3, True
    elif u_lower == 'mm': factor, should_round = 1000.0, True
    elif u_lower == 'cm': factor, should_round = 100.0, True
    elif u_lower == 'g': factor, should_round = 1000.0, True
    
    converted_val = z3_raw_val * factor
    if should_round: converted_val = round(converted_val, 4)
    return converted_val, p_unit

def extract_floats_from_string(text):
    if not text: return []
    s = str(text).lower().replace(',', '.')
    s = s.replace('⁻', '-').replace('⁺', '+')
    s = re.sub(r'\\times\s*10\^\{?(-?\d+)\}?', r'e\1', s)
    s = re.sub(r'(?:x|×|\*)\s*10\^?\{?(-?\d+)\}?', r'e\1', s)
    matches = re.findall(r'[-+]?\d*\.\d+(?:[eE][-+]?\d+)?|[-+]?\d+', s)
    return [float(m) for m in matches]

async def process_task2(req: QueryRequest):
    sys_prompt = get_task2_system_prompt()
    turn1_text = await generate_vllm(sys_prompt, req.query, cfg.LORA_T2_PHYSICS, cfg.MAX_TOKENS_T2_TURN1)
    z3_tool_str, z3_floats, z3_exec_status = execute_tool_local(turn1_text)
    
    if z3_exec_status == "SUCCESS" and z3_floats:
        formatted_out = "; ".join([f"{v:g}" for v in z3_floats])
        tool_input = f"[Tool Output] Z3_Solver_Output: {formatted_out}"
    else:
        tool_input = "[Tool Output] Z3_Solver_Output: [ERROR] Please fallback to manual calculation and output the final answer."
        
    messages_turn2 = f"{req.query}\n\nAssistant:\n{turn1_text}\n\nUser:\n{tool_input}"
    final_output = await generate_vllm(sys_prompt, messages_turn2, cfg.LORA_T2_PHYSICS, cfg.MAX_TOKENS_T2_TURN2)
    
    pred_ans, pred_unit = "[ERROR]", ""
    explanation_cot = final_output
    if "####" in final_output:
        parts = final_output.split("####")
        explanation_cot = parts[0].strip()
        if len(parts) >= 3: pred_ans, pred_unit = parts[-2].strip(), parts[-1].strip()
        elif len(parts) == 2: pred_ans, pred_unit = parts[-1].strip(), ""

    if pred_unit.lower() in ['none', 'nan', '']: pred_unit = ""
    final_number_str, final_unit_str = "", ""

    if z3_exec_status == "SUCCESS" and z3_floats:
        z3_floats = [abs(v) for v in z3_floats]
        if len(z3_floats) == 1:
            val, u = process_for_api(z3_floats[0], pred_unit)
            final_number_str, final_unit_str = (f"{val:g}" if val is not None else "[ERROR]"), u
        else:
            units = [u.strip() for u in pred_unit.split(';')]
            while len(units) < len(z3_floats): units.append("")
            vals = []
            for v, u in zip(z3_floats, units):
                cv, _ = process_for_api(v, u)
                vals.append(f"{cv:g}")
            final_number_str, final_unit_str = "; ".join(vals), pred_unit 
    
    if not final_number_str or final_number_str == "[ERROR]":
        agent_vals = extract_floats_from_string(pred_ans)
        if agent_vals:
            if agent_vals[0] < 0: agent_vals[0] = abs(agent_vals[0])
            final_number_str = f"{agent_vals[0]:g}"
        else: final_number_str = pred_ans 
        final_unit_str = pred_unit

    full_explanation = f"{turn1_text}\n\n{explanation_cot}".strip()

    # --- ADD PHASE 2 ---
    raw_lines = [line.strip() for line in full_explanation.split('\n') if line.strip()]
    
    explanation_parts = []
    
    for line in raw_lines:
        cleaned_line = re.sub(r'^Step\s*\d+\s*:\s*', '', line, flags=re.IGNORECASE)
        
        lower_line = cleaned_line.lower()
        if "tool output" in lower_line or "tool returned" in lower_line or "final answer" in lower_line:
            continue
            
        if not cleaned_line.startswith("[Z3:"):
            explanation_parts.append(cleaned_line)
            
    final_explanation_text = " ".join(explanation_parts)
    if not final_explanation_text:
        final_explanation_text = f"Based on the physical formulas, the calculated result is {final_number_str} {final_unit_str}."
    cleaned_steps = []
    for line in explanation_parts:
        if "=" in line or "≈" in line:
            if ":" in line:
                eq = line.split(":", 1)[-1].strip().rstrip('.')
            else:
                eq = line.strip().rstrip('.')
            cleaned_steps.append(eq)
            
    if not cleaned_steps:
        cleaned_steps = explanation_parts
        
    # --- ADD PHASE 2 ---

    return {
        "query_id": req.query_id,
        "answer": str(final_number_str),
        "unit": str(final_unit_str),
        "explanation": final_explanation_text,
        "premises_used": [],
        "reasoning": {
            "type": "cot",
            "steps": cleaned_steps 
        }
    }
