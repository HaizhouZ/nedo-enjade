"""Check that the Lean declarations match the Python/Triton scalar expressions."""
import ast
from pathlib import Path
import sys

ROOT = Path(__file__).parent
def translate(node, names):
    if isinstance(node, ast.Name) and node.id in names:
        return names[node.id]
    if isinstance(node, ast.Constant) and type(node.value) in (float, int):
        return str(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op,ast.USub):
        return f"(-{translate(node.operand,names)})"
    if isinstance(node, ast.Call) and isinstance(node.func,ast.Name) and node.func.id in ('add','mul'):
        sign = {'add':'+','mul':'*'}[node.func.id]
        return f"({translate(node.args[0],names)} {sign} {translate(node.args[1],names)})"
    if ast.unparse(node) == 'vec(n, t, b, gl, gu, gv)':
        return 'socDual'
    if isinstance(node, ast.BinOp) and type(node.op) in (ast.Add, ast.Mult, ast.Sub):
        op = {ast.Add: "+", ast.Mult: "*", ast.Sub: "-"}[type(node.op)]
        return f"({translate(node.left,names)} {op} {translate(node.right,names)})"
    if ast.unparse(node) == 'r.square().sum(dim=(1, 2))':
        return '(∑ i, r i ^ 2)'
    if isinstance(node, ast.Call) and ast.unparse(node.func) == 'tl.where' and ast.unparse(node.args[0]) == 'mu > 0.0':
        return f"(if friction then {translate(node.args[1],names)} else {translate(node.args[2],names)})"
    raise ValueError(f"Unsupported production expression: {ast.unparse(node)}")

def check():
    tree = ast.parse((ROOT/'soc.py').read_text())
    merit = next(f for f in tree.body if getattr(f,'name',None)=='merit')
    operator = next(f for f in tree.body if getattr(f,'name',None)=='Operator')
    score = next(f for f in operator.body if getattr(f,'name',None)=='score')
    names = {s:s for s in ('a','b','f','fx','fy','c','u','v','equilibrium')}
    normal,tangent = [translate(node,names) for node in merit.body[-1].value.elts[-2:]]
    eq = next(s.value for s in score.body if isinstance(s,ast.Assign) and ast.unparse(s.targets[0])=='equilibrium')
    total = translate(score.body[-1].value.elts[0],names)
    post = next(f for f in tree.body if getattr(f,'name',None)=='post')
    adj = translate(post.body[-1].value.elts[1],{'eq_seed':'stencilSeed'})
    exprs = [
        f'def eqPart {{n : ℕ}} (r : Fin n → ℝ) : ℝ := {translate(eq,names)}',
        f'def normalPart (f : ℝ) : ℝ := {normal}',
        f'def tangentPart (friction : Bool) (fx fy c u v : ℝ) : ℝ := {tangent}',
        f'def dualSeed (socDual stencilSeed : ℝ) : ℝ := {adj}',
        f'def total (equilibrium a b : ℝ) : ℝ := {total}',
    ]
    proof = (ROOT/'Merit.lean').read_text()
    if proof.split('-- BEGIN EXTRACTED\n')[1].split('\n-- END EXTRACTED')[0] != '\n'.join(exprs):
        sys.exit('Lean declarations differ from production:\n'+'\n'.join(exprs))
if __name__=='__main__':
    check()
