from pathlib import Path
import os,sys,shutil,subprocess
here=Path(__file__).resolve().parent
base=here.parents[1]
src=base.parent/'cubic_stiff_matched'
dst=base.parent/'cubic_curve_probe'
dst.mkdir(exist_ok=True)
if (dst/'curve_v2_ready').exists():sys.exit(0)
(dst/'training').mkdir(exist_ok=True)
for k in ('geom.npz','rollout'):
 if not (dst/k).is_symlink():(dst/k).symlink_to((src/k).readlink())
for k in ('training/__init__.py','training/build_pair_contact.py','training/pair_contact.py','fb.py','arena.py','fixed_sampler.py','fixed_physics.py','triton_graph.py','yielding.py','evaluate.py','sphere.py','env.sh','run'):
 shutil.copyfile(src/k,dst/k)
d=dst/'.enjade-training'
old=src/'.enjade-training'
for k in ('build','src'):
 if not (d/k).exists():shutil.copytree(old/k,d/k,symlinks=True,ignore=shutil.ignore_patterns('__pycache__'))
if not (d/'pyproject.toml').is_symlink():(d/'pyproject.toml').symlink_to(old/'pyproject.toml')
(d/'ready').unlink(missing_ok=True)
def patch(file,changes):
 rel=Path('src/enjade/contact')/file
 txt=(old/rel).read_text()
 for a,b in changes:
  assert txt.count(a)==1,(file,a,txt.count(a))
  txt=txt.replace(a,b)
 (d/rel).write_text(txt)
patch('views.py',[('area_weight assembly_data_bulk_diagonal','curve area_weight assembly_data_bulk_diagonal')])
patch('runtime.py',[('        self.area_weight = gpu.ones((1, 1))','        self.curve = gpu.zeros((worlds, 4*w.cap+4), device="cuda")\n        self.area_weight = gpu.ones((1, 1))')])
patch('contact_area.py',[
 ('    _, ns = projected_force(', '    normal_load, ns = projected_force('),
 ('        result[k] = episode * fc[k]','''        result[k] = episode * fc[k]
    return normal_load, depth, max(dot(normal, lam), 0.0)'''),
 ('                _evaluate_response_values(', '                load_out, depth_out, old_out = _evaluate_response_values('),
 ('                response.store(response.load() * area)','''                offset = 4+4*slot
                arg_curve[world, offset+1] = load_out
                arg_curve[world, offset+2] = depth_out
                arg_curve[world, offset+3] = old_out
                response.store(response.load() * area)'''),
 ('width, predictor, inv_scale, cubic_a):','width, predictor, inv_scale, cubic_a, ref, beta, freq):'),
 ('width, predictor, inv_scale, cubic_a\n','width, predictor, inv_scale, cubic_a, ref, beta, freq\n'),
 ('arg_tangent_compliance: cute.Tensor, jobs_limit: cutlass.Int32):','arg_tangent_compliance: cute.Tensor, arg_curve: cute.Tensor, jobs_limit: cutlass.Int32):'),
 ('contact_response.fb_inverse(arg_integration_integers, world), cubic_a)','contact_response.fb_inverse(arg_integration_integers, world), cubic_a, arg_curve[world, 4*slot+4], arg_curve[world, 0], arg_curve[world, 1])')])
patch('response.py',[
 ('soft_width, inv_scale=0.01, cubic_a=500000.0):','soft_width, inv_scale=0.01, cubic_a=500000.0, ref=0.0, beta=0.0, freq=1.0):'),
 ('predictor=None, inv_scale=0.01, cubic_a=500000.0):','predictor=None, inv_scale=0.01, cubic_a=500000.0, ref=0.0, beta=0.0, freq=1.0):'),
 ('abs(form), soft_width, inv_scale, cubic_a)','abs(form), soft_width, inv_scale, cubic_a, ref, beta, freq)'),
 ('        normal_stiffness = 2.0 * a * y / (1.0 + 2.0 * rho * a * y)',(here/'curve.inc').read_text().rstrip())])
(dst/'compile_law.py').write_text("from training import build_pair_contact as tool\ntool.build('contact_contact_area')\ntool.finish()\n")
subprocess.run([sys.executable,'compile_law.py'],cwd=dst,env=dict(os.environ,ENJADE_ROOT=str(Path.home()/'Documents/enjade')),check=True)
(dst/'curve_v2_ready').touch()
