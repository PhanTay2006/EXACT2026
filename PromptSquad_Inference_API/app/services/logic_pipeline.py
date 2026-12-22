import re
import json
import z3
from z3 import (
    DeclareSort, Function, BoolSort, BoolVal,
    Const, ForAll, Exists, And, Or, Not, Implies,
    Solver, sat, unsat, unknown
)

from app.schema.payload import QueryRequest
from app.util.llm_client import generate_vllm
from app.core.config import cfg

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
        if pred_p_n and pred_q_n:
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
        if pred_func is None: results[letter] = (None, f'No predicate', text); continue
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
    # Test for "Yes"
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
        return sorted([labels[str(c)] for c in core if str(c) in labels])
        
    # Test for "No"
    s2 = Solver()
    s2.set('unsat_core', True)
    s2.set('timeout', 5000)
    labels2 = {}
    for i, fol in enumerate(fol_list):
        expr, err = parse_fol_to_z3(fol.strip(), sort, predicates)
        if expr is not None:
            label = z3.Bool(f'p{i}')
            s2.assert_and_track(expr, label)
            labels2[f'p{i}'] = i
    s2.add(goal_expr)
    if s2.check() == unsat:
        core = s2.unsat_core()
        return sorted([labels2[str(c)] for c in core if str(c) in labels2])
        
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
    explain_sys = "You are a deterministic logic engine. Output ONLY valid JSON with fields: answer, explanation, premises_used (list of integers), reasoning."
    premises_text = '\n'.join(f'P{i+1}: {p}' for i, p in enumerate(req.premises))
    prefix = json.dumps({"answer": z3_result, "premises_used": premises_used, "explanation": ""}, ensure_ascii=False)[:-2] if z3_decisive and z3_result else None
    user_q = f'PREMISES:\n{premises_text}\n\nQUESTION: {req.query}'
    
    raw_exp = await generate_vllm(explain_sys, user_q, cfg.LORA_T1_EXPLAIN, cfg.MAX_TOKENS_EXPLAIN, prefix)
    if prefix: raw_exp = prefix + raw_exp
        
    try:
        parsed_exp = json.loads(re.search(r'\{[\s\S]*\}', raw_exp).group())
        ans = parsed_exp.get('answer', z3_result)
        exp = parsed_exp.get('explanation', '')
        pu = parsed_exp.get('premises_used', premises_used)
        reas = parsed_exp.get('reasoning', None)
    except:
        ans, exp, pu, reas = z3_result, raw_exp, premises_used, None

    if not pu and premises_used:
        pu = premises_used
        
    if pu and isinstance(pu, list) and all(isinstance(x, int) for x in pu) and len(pu) > 0 and min(pu) > 0:
        pu = [x-1 for x in pu]

    return {
        "query_id": req.query_id,
        "answer": str(ans),
        "unit": "",
        "explanation": str(exp) if str(exp) else "Explanation generated by Logic Pipeline.",
        "premises_used": pu if pu else [],
        "reasoning": str(reas) if reas else None
    }
