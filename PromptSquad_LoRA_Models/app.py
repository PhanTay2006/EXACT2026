import os
import re
import json
import math
import z3
from typing import List, Optional
from fastapi import FastAPI, Request
from pydantic import BaseModel
from dotenv import load_dotenv
from openai import AsyncOpenAI
from z3 import (
    DeclareSort, Function, BoolSort, BoolVal,
    Const, ForAll, Exists, And, Or, Not, Implies,
    Solver, sat, unsat, unknown
)

# ==========================================
# 1. CONFIGURATION & SETUP
# ==========================================
load_dotenv()

class Config:
    VLLM_API_BASE = os.getenv("VLLM_API_BASE", "http://localhost:8000/v1")
    BASE_MODEL = os.getenv("BASE_MODEL", "Qwen/Qwen2.5-7B-Instruct")
    
    LORA_T1_NL2FOL = os.getenv("LORA_NAME_T1_NL2FOL", "task1_nl2fol")
    LORA_T1_EXPLAIN = os.getenv("LORA_NAME_T1_EXPLAIN", "task1_explain")
    LORA_T2_PHYSICS = os.getenv("LORA_NAME_T2_PHYSICS", "task2_physics")
    
    MAX_TOKENS_FOL = 1024
    MAX_TOKENS_EXPLAIN = 512
    MAX_TOKENS_T2_TURN1 = 768
    MAX_TOKENS_T2_TURN2 = 256

cfg = Config()
app = FastAPI()
client = AsyncOpenAI(api_key="EMPTY", base_url=cfg.VLLM_API_BASE)

class QueryRequest(BaseModel):
    query_id: str
    type: str
    query: str
    premises: List[str] = []
    options: List[str] = []

async def generate_vllm(system_prompt: str, user_prompt: str, lora_name: str, max_tokens: int, assistant_prefix: str = None):
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt}
    ]
    if assistant_prefix:
        messages.append({"role": "assistant", "content": assistant_prefix})
        
    response = await client.chat.completions.create(
        model=lora_name,
        messages=messages,
        max_tokens=max_tokens,
        temperature=0.0
    )
    return response.choices[0].message.content.strip()


# ==========================================
# 2. TASK 1: LOGIC PIPELINE Z3 (HARDCODE TỪ NOTEBOOK 1)
# ==========================================

def normalize_fol(s: str) -> str:
    s = s.replace('¬', 'NOT ').replace('~', 'NOT ')
    s = s.replace('→', '->').replace('⟶', '->').replace('⇒', '->')
    s = s.replace('∧', ' AND ').replace('∨', ' OR ')
    s = re.sub(r'∀\s*(\w+)\s*\(', r'ForAll(\1, (', s)
    s = re.sub(r'∃\s*(\w+)\s*\(', r'Exists(\1, (', s)
    s = re.sub(r'∀\s*(\w+)\s+(?!\()', r'ForAll(\1, ', s)
    s = re.sub(r'∃\s*(\w+)\s+(?!\()', r'Exists(\1, ', s)
    return s.strip()

def parse_fol_to_z3(fol_str: str, sort, predicates: dict):
    fol = normalize_fol(fol_str.strip())
    if re.match(r'(ForAll|Exists)\s*\(\s*\w+\s*,\s*True\s*\)', fol): return None, 'skip_true'
    def get_pred(name, arity):
        key = (name, arity)
        if key not in predicates:
            sig = [sort] * arity + [BoolSort()]
            predicates[key] = Function(name, *sig)
        return predicates[key]
    def get_const(name):
        name = name.strip("'\"")
        key = ('const', name)
        if key not in predicates: predicates[key] = Const(name, sort)
        return predicates[key]
    def parse_atom(s, var_map):
        s = s.strip()
        if s == 'True': return BoolVal(True), None
        if s == 'False': return BoolVal(False), None
        m = re.match(r'^NOT\s*\((.+)\)$', s, re.DOTALL)
        if m:
            inner, err = parse_expr(m.group(1).strip(), var_map)
            return (Not(inner), None) if inner is not None else (None, err)
        m = re.match(r'^NOT\s+(.+)$', s, re.DOTALL)
        if m:
            inner, err = parse_atom(m.group(1).strip(), var_map)
            return (Not(inner), None) if inner is not None else (None, err)
        m = re.match(r'^(\w+)\s*\((.*)\)$', s)
        if m:
            pred_name, args_raw = m.group(1), m.group(2).strip()
            args = split_args(args_raw) if args_raw else []
            z3_args = []
            for a in args:
                a = a.strip().strip("'\"")
                z3_args.append(var_map[a] if a in var_map else get_const(a))
            try: return get_pred(pred_name, len(z3_args))(*z3_args), None
            except Exception as e: return None, str(e)
        return None, f'Cannot parse atom: {s!r}'
    def split_args(s):
        args, depth, cur = [], 0, ''
        for c in s:
            if c == ',' and depth == 0: args.append(cur.strip()); cur = ''
            else:
                if c == '(': depth += 1
                elif c == ')': depth -= 1
                cur += c
        if cur.strip(): args.append(cur.strip())
        return args
    def find_top_op(s, op):
        depth = 0
        rng = range(len(s)-1, -1, -1) if op == '->' else range(len(s))
        for i in rng:
            if s[i] == ')': depth += 1
            elif s[i] == '(': depth -= 1
            if depth == 0 and s[i:i+len(op)] == op: return i
        return -1
    def parse_expr(s, var_map):
        s = s.strip()
        while s.startswith('(') and s.endswith(')'):
            depth, full = 0, True
            for i, c in enumerate(s):
                if c == '(': depth += 1
                elif c == ')': depth -= 1
                if depth == 0 and i < len(s)-1: full = False; break
            if full: s = s[1:-1].strip()
            else: break
        m = re.match(r'^ForAll\s*\(\s*(\w+)\s*,\s*(.+)\)$', s, re.DOTALL)
        if m:
            vn, v = m.group(1), Const(m.group(1), sort)
            body, err = parse_expr(m.group(2).strip(), {**var_map, vn: v})
            return (ForAll([v], body), None) if body is not None else (None, err)
        m = re.match(r'^Exists\s*\(\s*(\w+)\s*,\s*(.+)\)$', s, re.DOTALL)
        if m:
            vn, v = m.group(1), Const(m.group(1), sort)
            body, err = parse_expr(m.group(2).strip(), {**var_map, vn: v})
            return (Exists([v], body), None) if body is not None else (None, err)
        for op, fn in [('->', Implies), (' AND ', And), (' OR ', Or)]:
            idx = find_top_op(s, op)
            if idx != -1:
                l, err = parse_expr(s[:idx].strip(), var_map)
                if l is None: return None, err
                r, err = parse_expr(s[idx+len(op):].strip(), var_map)
                if r is None: return None, err
                return fn(l, r), None
        return parse_atom(s, var_map)
    return parse_expr(fol, {})

def build_solver(fol_list: list):
    sort = DeclareSort('Entity')
    predicates, errors = {}, []
    solver = Solver()
    solver.set('timeout', 5000)
    for fol in fol_list:
        if not fol or not fol.strip(): continue
        expr, err = parse_fol_to_z3(fol.strip(), sort, predicates)
        if expr is None:
            if err != 'skip_true': errors.append({'fol': fol, 'error': err})
        else: solver.add(expr)
    return solver, sort, predicates, errors

def check_entailment(solver: Solver, goal_expr):
    s2 = Solver()
    s2.set('timeout', 5000)
    for a in solver.assertions(): s2.add(a)
    s2.add(Not(goal_expr))
    r = s2.check()
    if r == unsat: return 'Yes', 'Goal entailed'
    elif r == sat: return 'No', 'Goal NOT entailed'
    else: return 'Unknown', 'Z3 timeout or undecidable'

def stem(w: str):
    for suf in ('tion', 'ing', 'ness', 'ment', 'ed', 'es', 's'):
        if w.endswith(suf) and len(w) - len(suf) > 3: return w[:-len(suf)]
    return w
def pred_score(pred_name, text):
    words = re.sub(r'([A-Z])', r' \1', pred_name)
    words = [stem(w) for w in re.split(r'[_\s]+', words.lower()) if len(w) > 2]
    text_words = set(stem(w) for w in re.findall(r'\w+', text.lower()))
    return sum(1 for w in words if w in text_words)
def get_unary_preds(predicates: dict): return {k[0]: v for k, v in predicates.items() if isinstance(k, tuple) and len(k) == 2 and k[1] == 1}
def get_constants(predicates: dict): return {k[1]: v for k, v in predicates.items() if isinstance(k, tuple) and k[0] == 'const'}
def find_best_pred(text, unary_preds, exclude=None):
    scored = sorted([(pred_score(n, text), n, f) for n, f in unary_preds.items() if n != exclude], reverse=True)
    return (scored[0][1], scored[0][2]) if scored and scored[0][0] > 0 else (None, None)
def find_best_const(text, constants):
    text_lower = text.lower()
    for name in sorted(constants.keys(), key=len, reverse=True):
        if name.lower() in text_lower: return name, constants[name]
    return None, None

def extract_goal_yesno(question, predicates, sort):
    unary_preds, constants = get_unary_preds(predicates), get_constants(predicates)
    if not unary_preds: return None, None, 'No unary predicates'
    q = question.strip().rstrip('?')
    const_name, const_val = find_best_const(q, constants)
    if const_name:
        pred_name, pred_func = find_best_pred(q, unary_preds)
        if pred_name:
            try: return pred_func(const_val), f'{pred_name}({const_name})', None
            except Exception as e: return None, None, str(e)
    m = re.search(r'that\s+if\s+all\s+[\w\s]+?\s+(?:are|is)\s+(.+?),?\s+then\s+all\s+[\w\s]+?\s+(?:are|is)\s+(.+)', q, re.IGNORECASE)
    if m:
        pred_p_n, pred_p = find_best_pred(m.group(1), unary_preds)
        pred_q_n, pred_q = find_best_pred(m.group(2), unary_preds, exclude=pred_p_n)
        if pred_p and pred_q:
            x = Const('__x', sort)
            return ForAll([x], Implies(pred_p(x), pred_q(x))), f'ForAll(x, {pred_p_n}(x) -> {pred_q_n}(x))', None
    m = re.search(r'(?:that\s+)?all\s+[\w\s]+?\s+(?:are|is|have|has)\s+(.+)', q, re.IGNORECASE)
    if m:
        pred_n, pred_func = find_best_pred(m.group(1), unary_preds)
        if pred_n:
            x = Const('__x', sort)
            return ForAll([x], pred_func(x)), f'ForAll(x, {pred_n}(x))', None
    pred_name, pred_func = find_best_pred(q, unary_preds)
    if pred_name:
        x = Const('__x', sort)
        return Exists([x], pred_func(x)), f'Exists(x, {pred_name}(x))', None
    return None, None, f'Cannot extract goal'

def parse_mcq_options(question: str):
    options, current_letter, current_text = {}, None, []
    for line in question.split('\n'):
        line = line.strip()
        m = re.match(r'^([A-D])[.)\s]\s*(.*)', line)
        if m:
            if current_letter: options[current_letter] = ' '.join(current_text).strip()
            current_letter, current_text = m.group(1), [m.group(2).strip()]
        elif current_letter and line: current_text.append(line)
    if current_letter: options[current_letter] = ' '.join(current_text).strip()
    return options

def extract_goals_mcq(question: str, predicates: dict, sort):
    options = parse_mcq_options(question)
    unary_preds, constants = get_unary_preds(predicates), get_constants(predicates)
    if not options: return {}, 'No options'
    g_const_name, g_const_val = find_best_const(question, constants)
    results = {}
    for letter, text in options.items():
        is_negated = any(re.search(p, text.lower()) for p in [r'\bnot\b', r'\bcannot\b', r'\bcan\'t\b', r'\bnever\b', r'\blacks\b', r'\bno \b', r'\bdoes not\b', r"\bisn\'t\b"])
        c_name, c_val = find_best_const(text, constants)
        if not c_name: c_name, c_val = g_const_name, g_const_val
        pred_n, pred_func = find_best_pred(text, unary_preds)
        if not pred_func: results[letter] = (None, f'No predicate', text); continue
        try:
            if c_name and c_val is not None:
                goal, goal_str = pred_func(c_val), f'{pred_n}({c_name})'
            else:
                x = Const('__x', sort)
                goal, goal_str = Exists([x], pred_func(x)), f'Exists(x, {pred_n}(x))'
            if is_negated: goal, goal_str = Not(goal), f'NOT {goal_str}'
            results[letter] = (goal, goal_str, text)
        except Exception as e: results[letter] = (None, str(e), text)
    return results, None

def solve_with_z3(fol_list: list, question: str, question_type: str):
    output = {'z3_result': 'Unknown', 'z3_detail': '', 'z3_goal_fol': '', 'z3_mcq': {}, 'z3_decisive': False}
    solver, sort, predicates, parse_errors = build_solver(fol_list)
    if not list(solver.assertions()): return output
    if question_type == 'yes_no':
        goal, goal_str, err = extract_goal_yesno(question, predicates, sort)
        if goal is None: return output
        output['z3_goal_fol'] = goal_str
        result, detail = check_entailment(solver, goal)
        output['z3_result'], output['z3_detail'], output['z3_decisive'] = result, detail, result in ('Yes', 'No')
    elif question_type == 'mcq':
        option_goals, err = extract_goals_mcq(question, predicates, sort)
        if err: return output
        mcq_results, entailed = {}, []
        for letter, (goal, goal_str, _) in option_goals.items():
            if goal is None: continue
            result, detail = check_entailment(solver, goal)
            mcq_results[letter] = {'result': result, 'goal': goal_str, 'detail': detail}
            if result == 'Yes': entailed.append(letter)
        output['z3_mcq'] = mcq_results
        if len(entailed) == 1:
            output['z3_result'], output['z3_decisive'] = entailed[0], True
        elif len(entailed) > 1:
            output['z3_result'], output['z3_decisive'] = entailed[-1], True
    return output

def get_premises_used(fol_list: list, goal_expr, sort, predicates: dict) -> list:
    if goal_expr is None or not fol_list: return []
    s = Solver()
    s.set('unsat_core', True)
    s.set('timeout', 5000)
    labels = {}
    for i, fol in enumerate(fol_list):
        expr, err = parse_fol_to_z3(fol.strip(), sort, predicates)
        if expr is not None:
            label = z3.Bool(f'p{i}')
            s.assert_and_track(expr, label)
            labels[f'p{i}'] = i
    s.add(Not(goal_expr))
    if s.check() == unsat:
        core = s.unsat_core()
        indices = sorted([labels[str(c)] for c in core if str(c) in labels])
        return indices # SỬA THEO LUẬT EXACT 2026: 0-indexed (Trong notebook của bạn là i+1)
    return []

def classify_question(question: str) -> str:
    if re.search(r'(?:^|\n)\s*[A-D][.)\s]', question.strip()): return 'mcq'
    return 'yes_no'

async def process_task1(req: QueryRequest):
    # Bước 1: NL2FOL
    nl2fol_sys = "You are a formal logic translator. Convert natural language premises to First-Order Logic (FOL). Output ONLY a JSON array of FOL strings."
    user_content = 'Convert these premises to FOL:\n' + '\n'.join(f'{i+1}. {p}' for i, p in enumerate(req.premises))
    
    raw_fol = await generate_vllm(nl2fol_sys, user_content, cfg.LORA_T1_NL2FOL, cfg.MAX_TOKENS_FOL)
    try: fol_list = json.loads(re.search(r'\[[\s\S]*?\]', raw_fol).group())
    except: fol_list = []

    # Bước 2: Z3 Solver
    q_type = classify_question(req.query + "\n" + "\n".join(req.options))
    z3_result, z3_decisive, premises_used = "Unknown", False, []
    
    if fol_list:
        z3_out = solve_with_z3(fol_list, req.query, q_type)
        z3_result, z3_decisive = z3_out['z3_result'], z3_out['z3_decisive']
        if z3_decisive:
            _, sort_pu, preds_pu, _ = build_solver(fol_list)
            if q_type == 'yes_no':
                goal_pu, _, _ = extract_goal_yesno(req.query, preds_pu, sort_pu)
                premises_used = get_premises_used(fol_list, goal_pu, sort_pu, preds_pu)
            elif q_type == 'mcq' and z3_result in ('A','B','C','D'):
                option_goals_pu, _ = extract_goals_mcq(req.query, preds_pu, sort_pu)
                if z3_result in option_goals_pu:
                    goal_pu = option_goals_pu[z3_result][0]
                    premises_used = get_premises_used(fol_list, goal_pu, sort_pu, preds_pu)

    # Bước 3: Explain Model
    explain_sys = "You are a deterministic logic engine. Output ONLY valid JSON with fields: answer, explanation."
    premises_text = '\n'.join(f'P{i+1}: {p}' for i, p in enumerate(req.premises))
    prefix = json.dumps({"answer": z3_result, "explanation": ""}, ensure_ascii=False)[:-2] if z3_decisive and z3_result else None
    user_q = f'PREMISES:\n{premises_text}\n\nQUESTION: {req.query}'
    
    raw_exp = await generate_vllm(explain_sys, user_q, cfg.LORA_T1_EXPLAIN, cfg.MAX_TOKENS_EXPLAIN, prefix)
    if prefix: raw_exp = prefix + raw_exp
        
    try:
        parsed_exp = json.loads(re.search(r'\{[\s\S]*\}', raw_exp).group())
        ans, exp = parsed_exp.get('answer', z3_result), parsed_exp.get('explanation', '')
    except:
        ans, exp = z3_result, raw_exp

    return {
        "query_id": req.query_id,
        "answer": str(ans),
        "unit": "",
        "explanation": str(exp) if str(exp) else "Explanation generated by Logic Pipeline.",
        "premises_used": premises_used,
        "reasoning": None 
    }

# ==========================================
# 3. TASK 2: PHYSICS PIPELINE Z3 (HARDCODE TỪ NOTEBOOK 2)
# ==========================================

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

    return {
        "query_id": req.query_id,
        "answer": str(final_number_str),
        "unit": str(final_unit_str),
        "explanation": full_explanation if full_explanation else "Explanation generated by Physics Pipeline.",
        "premises_used": [],
        "reasoning": None
    }


# ==========================================
# 4. EXACT 2026 PREDICTION ENDPOINT
# ==========================================
@app.post("/predict")
async def predict_endpoint(req: QueryRequest):
    if req.type == "type1":
        result = await process_task1(req)
    elif req.type == "type2":
        result = await process_task2(req)
    else:
        result = {
            "query_id": req.query_id,
            "answer": "Unknown",
            "unit": "",
            "explanation": "Invalid type provided.",
            "premises_used": [],
            "reasoning": None
        }
    return [result]

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=os.getenv("HOST", "0.0.0.0"), port=int(os.getenv("PORT", 8080)))