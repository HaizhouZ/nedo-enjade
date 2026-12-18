fields=d/'src/enjade/common/fields.py'
t=fields.read_text()
assert ' = 15\n' not in t.split('class ShapeField:')[0]
fields.write_text(t.replace('    fb_inverse = 14','    fb_inverse = 14\n    al_a = 15'))
s=p.read_text()
s=s.replace('def cubic_al(depth, old):\n    a = cutlass.Float32(500000.0)', '''def al_coefficient(integers, world):
    a = cutlass.Int32(integers[world, Field.al_a]).bitcast(cutlass.Float32)
    return a if a > 0.0 else cutlass.Float32(500000.0)


@cute.jit
def cubic_al(depth, old, a):''')
s=s.replace('form, soft_width, inv_scale=0.01):','form, soft_width, inv_scale=0.01, cubic_a=500000.0):').replace('f, k = cubic_al(depth, old)','f, k = cubic_al(depth, old, cubic_a)')
s=s.replace('predictor=None, inv_scale=0.01):\n    incoming','predictor=None, inv_scale=0.01, cubic_a=500000.0):\n    incoming').replace('abs(form), soft_width, inv_scale)','abs(form), soft_width, inv_scale, cubic_a)')
assert s.count('cubic_a=')==2
p.write_text(s)
mesh=d/'src/enjade/contact/contact_area.py'
s=mesh.read_text().replace('tangent_compliance, width, predictor, inv_scale):','tangent_compliance, width, predictor, inv_scale, cubic_a):').replace('tangent_compliance, hessian, width, predictor, inv_scale','tangent_compliance, hessian, width, predictor, inv_scale, cubic_a')
s=s.replace('raw, contact_response.fb_inverse(arg_integration_integers, world))','raw, contact_response.fb_inverse(arg_integration_integers, world), contact_response.al_coefficient(arg_integration_integers, world))')
assert s.count('al_coefficient(')==1
mesh.write_text(s)
bsr=d/'src/enjade/assembly/bsr/runtime.py'
s=bsr.read_text().replace('from enjade.contact.response import ', 'from enjade.contact.response import al_coefficient\nfrom enjade.contact.response import ',1).replace('plane_predictor(plane_state, plane, vertex, 0), fb_inverse(integers, 0),','plane_predictor(plane_state, plane, vertex, 0), fb_inverse(integers, 0), al_coefficient(integers, 0),')
assert s.count('al_coefficient')==2
bsr.write_text(s)
s=r.read_text().replace('import cubic_al, normal_response','import al_coefficient, cubic_al, normal_response').replace('embedded_writeback, cubic_al, normal_response','embedded_writeback, al_coefficient, cubic_al, normal_response').replace('cubic_al(al_depth, dot(normal, prior))','cubic_al(al_depth, dot(normal, prior), al_coefficient(integers,w))').replace('plane_predictor(plane_state, p, v, w), fb_inverse(integers, w))','plane_predictor(plane_state, p, v, w), fb_inverse(integers, w), al_coefficient(integers,w))').replace('area * plane_compliance[p, v, w], 0, 0.0)','area * plane_compliance[p, v, w], 0, 0.0, 0.01, al_coefficient(integers,w))')
assert s.count('al_coefficient')==4
r.write_text(s)
