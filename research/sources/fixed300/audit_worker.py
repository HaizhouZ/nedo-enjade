import feedback
"""Train the direction-only NeDO optimizer on online enjade-checked corpus states."""

import argparse
import gc
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import math
from dt_encoding import encode_dt
import random
from pathlib import Path
import time

import numpy as np
import torch

import sys, os
from training.fb.m3 import M3, Window
M3_ENABLED = os.environ.get("NEDO_MODE","m3") == "m3"
if "--online-physics" in sys.argv:
    from training.pair_contact import activate
    activate()

from enjade.common import runtime as gpu
from diffnet import LearnedOptimizer
from training.fb.muon import BatchedMuon
from training.fb.yielding import checkpoint_if_requested, pause_if_requested
from training.batched_muon import TorchMuon
from training.clothtransformer_data import SUBSETS
from training.clothtransformer_online import OnlineClothTransformer, SampleExhausted
from training.enjade_dual_training import NativeDualTraining
from training.smcg_step import smcg_step


@torch.no_grad()
def normalized_proposal_gradient(gradient, active):
    """Unit RMS per valid mesh, averaged over valid meshes only (including zero gradients)."""
    g = torch.where(active[:, None, None], gradient, 0)
    # Rescale before squaring so a finite contact spike cannot overflow the FP32 RMS.
    peak = g.abs().amax(dim=(1, 2), keepdim=True).clamp_min(1e-12)
    scaled = g / peak
    rms = scaled.square().mean(dim=(1, 2), keepdim=True).sqrt()
    return (scaled / torch.maximum(rms, 1e-12 / peak)) / active.sum().clamp_min(1)


def native_fb_gradient(post_rhs, pinned, active):
    """Gradient of the post-eval local FB potential with solver state frozen.

    The assembled force is minus the potential derivative. Do not differentiate
    contact selection, FB coefficients, multiplier recovery or previous rounds.
    Normalize after masking fixed nodes and before the network VJP.
    """
    return normalized_proposal_gradient(
        (-post_rhs).masked_fill(pinned[None, :, None], 0), active)


def contact_trace_state(owner):
    history = owner.contact.history
    count = min(int(owner.integration.status[0, 1].item()), history.rows.shape[1])
    slots = np.unique(history.rows[0, :count].numpy())
    slots = slots[(slots >= 0) & (slots < history.keys.shape[2])]
    if not len(slots):
        return set(), set(), set()
    end = int(slots[-1]) + 1
    keys = [tuple(key) for key in history.keys[0, :, :end].numpy()[:, slots].T]
    normal = history.state[0, :end, 4:7].numpy()[slots]
    force = owner.assembly.contact_inputs[0, :end, 8:11].numpy()[slots]
    normal_load = np.einsum("ij,ij->i", normal, force)
    tangent = np.linalg.norm(force - normal * normal_load[:, None], axis=1)
    friction = history.data[0, 12, :end].numpy()[slots]
    loaded = normal_load > 1e-6
    near_cone = loaded & (friction > 0) & (tangent >= 0.95 * friction * normal_load)
    return set(keys), {keys[i] for i in np.flatnonzero(loaded)}, {keys[i] for i in np.flatnonzero(near_cone)}


def compare_contact_trace(before, after):
    pairs_before, loaded_before, cone_before = before
    pairs_after, loaded_after, cone_after = after
    return {
        "pairs_before": len(pairs_before),
        "pairs_after": len(pairs_after),
        "pairs_added": len(pairs_after - pairs_before),
        "pairs_removed": len(pairs_before - pairs_after),
        "load_on": len(loaded_after - loaded_before),
        "load_off": len(loaded_before - loaded_after),
        "cone_changed": len((cone_before ^ cone_after) & loaded_before & loaded_after),
    }


@torch.no_grad()
def seed_history(history, seed_gradient, seed_update, initial_log_scale, carry):
    """Keep state in-place so replayed CUDA graphs see each slot's own history."""
    for dest, seed in ((history.last_gradient, seed_gradient),
                       (history.last_update, seed_update),
                       (history.log_scale, initial_log_scale)):
        if dest is not None:
            if carry is None:
                dest.copy_(seed)
            else:
                dest.copy_(torch.where(carry[:, None, None], dest, seed))


def prepare_corrections(samples, network, optimizer, choose_step, *, native_graph=False, full_graph=False,
                        quadratic=False, quadratic_base="post-eval", normalize_backward=True, al_merit=False, native_fb=False, smcg_exact=False, projection_head=None):
    if projection_head is not None and (optimizer is not None or not native_fb or network.scale_head):
        raise ValueError("Projected curvature distillation requires a frozen direction network and native FB")
    if not isinstance(samples, list):
        samples = [samples]
    if native_fb and (quadratic or al_merit or not normalize_backward or (not network.scale_head and choose_step is None and not smcg_exact and projection_head is None)):
        raise ValueError("Native FB requires a scale head or SMCG, normalized backward and no other objective")
    first = samples[0]
    owners = [sample.owner for sample in samples]
    supervise = optimizer is not None and getattr(network, "smcg_supervision", None)
    mode = getattr(network, "smcg_supervision", None)
    need_features = bool(supervise or projection_head is not None)
    pool_hidden = mode == "pooled" and need_features
    vertex_head = mode == "vertex" and need_features
    if supervise:
        from training.smcg_head import compiled_label, compiled_loss
        supervision_stats = torch.zeros(4, device="cuda")
    assembled = quadratic or smcg_exact
    backend = NativeDualTraining(owners, energy_diagonal=not assembled and not network.scale_head, quadratic=assembled)
    if smcg_exact or projection_head is not None:
        raw = getattr(network, "smcg_raw_basis", False)
        if raw:
            from training.smcg_step import compiled_raw_basis as compiled_basis, compiled_raw_projection as compiled_projection
            from training.smcg_head import compiled_raw_teacher_columns
            if (supervise or projection_head is not None) and not vertex_head:
                raise ValueError("Raw SMCG supports the vertex head or exact projection alone")
            if projection_head is not None and not smcg_exact:
                raw_predict = torch.compile(projection_head.solve_raw, fullgraph=True, dynamic=True)
        else:
            from training.smcg_step import compiled_basis, compiled_projection
    if assembled:
        from training.enjade_matrix import apply_cloth_matrix_views, cloth_matrix_views

        matrix_views = [cloth_matrix_views(owner.assembly.data) for owner in owners]
    if al_merit:
        from training.enjade_al_merit import ClothMerit
        merits = [ClothMerit(o) for o in owners]
        stats = torch.zeros(3, device="cuda")
    if native_fb:
        fb_stats = torch.zeros(3, device="cuda")
    clip = first.probe.clip
    if hasattr(clip, "fixed"):
        meshes = [mesh for mesh, _, _ in clip.fixed]
    elif hasattr(clip, "labels"):
        meshes = [*clip.layers, clip.collider]
    else:
        meshes = [clip.cloth, clip.collider]
    offset = 0
    faces = []
    for mesh in meshes:
        faces.append(torch.as_tensor(mesh.faces, device="cuda", dtype=torch.long) + offset)
        offset += len(mesh.vertices)
    faces = torch.cat(faces)
    free_idx = None
    fixed = first.probe.fixed_np
    if fixed is not None and fixed.any():
        actual = np.flatnonzero(~fixed)
        free_idx = torch.as_tensor(actual, device="cuda")
        inverse = torch.full((len(fixed),), -1, device="cuda", dtype=torch.long)
        inverse[free_idx] = torch.arange(len(actual), device="cuda")
        faces = inverse[faces]
        faces = faces[(faces >= 0).all(dim=1)]
    edges = torch.cat((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    edges = torch.unique(torch.cat((edges, edges.flip(1))), dim=0)
    shape = backend.trials[0].shape
    n = shape[0]
    from training.triton_graph import SymmetricTritonGraph

    net_n = n if free_idx is None else len(free_idx)
    stacked = torch.cat([edges + b * net_n for b in range(len(samples))])
    graph = SymmetricTritonGraph.build(stacked.T, net_n * len(samples))
    pinned = torch.as_tensor(first.probe.collider, device="cuda")
    if free_idx is not None:
        pinned = torch.zeros(net_n, device="cuda", dtype=torch.bool)
    elif hasattr(clip, "second_layer_start"):
        pinned = torch.zeros_like(pinned)
    context = torch.tensor([encode_dt(s.physics.hz, network.dt_encoding) if getattr(network,"override_code",None) is None else network.override_code for s in samples], device="cuda")
    context = context[:, None, None].expand(-1, net_n, 1)
    obs=context.new_zeros(len(samples),net_n,6)
    channels=feedback.mask(network.kind,context)
    if not hasattr(network,"world_streams"):
        network.world_streams=[gpu.Stream(handle=torch.cuda.Stream().cuda_stream) for _ in range(16)]
    owner_streams=network.world_streams[:len(owners)-1]

    def stage(fn):
        caller = gpu.current_stream()
        with gpu.concurrent_worlds():
            for owner, stream in zip(owners[:-1], owner_streams, strict=True):
                stream.wait_stream(caller)
                with gpu.stream(stream):
                    fn(owner)
            fn(owners[-1])
            for stream in owner_streams:
                caller.wait_stream(stream)

    rhs = backend.baseline_rhs if assembled else tuple(backend.outputs[owner] for owner in owners)
    statuses = [torch.from_dlpack(owner.integration.status)[0, 2] for owner in owners]
    diagnostics = [torch.from_dlpack(owner.assembly.data.diagnostic).reshape(-1) for owner in owners]

    def good(force):
        return ((torch.stack(statuses) == 0)
                & ~(torch.stack(diagnostics) != 0).any(dim=1)
                & torch.isfinite(force).flatten(1).all(dim=1))

    force = rhs[0].new_zeros((len(samples), net_n, 3))
    active = torch.zeros(len(samples), device=force.device, dtype=torch.bool)
    scale = force.new_ones((len(samples), 1, 1))
    history = network.original.initial_history(force)
    memory = Window(len(samples)*net_n, force.device) if M3_ENABLED else None
    initial_log_scale = history.log_scale.clone() if network.scale_head else None
    trial_step = torch.zeros_like(force)
    captured = None
    full_capture = None
    residual = force.new_ones(())
    energy = force.new_zeros(())
    successful_updates = torch.zeros((), device=force.device, dtype=torch.int32)
    proposal_trace = None
    trace_contacts = False

    def free_nodes(value):
        return value if free_idx is None else value.index_select(1, free_idx)

    @torch.no_grad()
    def apply_basis(vector):
        if free_idx is not None:
            vector = vector.new_zeros((len(samples), n, 3)).index_copy_(1, free_idx, vector)
        flags = active.to(torch.int32).split(1)
        return free_nodes(torch.stack([
            apply_cloth_matrix_views(views, x, flag)
            for views, x, flag in zip(matrix_views, vector, flags, strict=True)
        ]))

    dual = None
    dual_checked = False
    if smcg_exact and optimizer is not None and getattr(clip, "meta", {}).get("family") != "human_layered":
        from training.fb.dual_bsr import Dual
        dual = Dual(matrix_views)

    @torch.no_grad()
    def both(u,v):
        nonlocal dual_checked
        if dual is None:
            return apply_basis(u),apply_basis(v)
        def expand(x):
            return x if free_idx is None else x.new_zeros((len(samples),n,3)).index_copy_(1,free_idx,x)
        a,b=dual(expand(u),expand(v),active)
        result=free_nodes(a),free_nodes(b)
        if not dual_checked:
            for x,y in zip((u,v), result):
                torch.testing.assert_close(y,apply_basis(x),atol=1e-5,rtol=1e-5,equal_nan=True)
            dual_checked=True
        return result

    logbuf=[torch.zeros_like(force) for _ in range(5)]
    records=[]
    def correction():
        local_diagonal = None if network.scale_head else free_nodes(
            torch.stack(backend.baseline_curvature if assembled else backend.energy_diagonals))
        with torch.set_grad_enabled(optimizer is not None):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=network.bf16):
                outputs = network.compiled(gradient=-force, pinned=pinned, graph=graph,
                                                        history=history, node_context=torch.cat((context,obs),-1),
                                                        local_curvature=local_diagonal, return_pooled=pool_hidden, return_vertices=vertex_head, temporal=memory.args() if memory else None)
                if network.odd:
                    from nedo.state import History
                    flipped=History(-history.last_gradient,-history.last_update,None)
                    minus=network.compiled(gradient=force,pinned=pinned,graph=graph,
                        history=flipped,node_context=torch.cat((context,obs),-1),
                        local_curvature=local_diagonal,return_vertices=vertex_head)[0]
            update, next_history = outputs[:2]
            if network.odd:
                update=(update.float()-minus.float())*.5
            hidden = outputs[2] if pool_hidden or vertex_head else None
            update = update.float().masked_fill(pinned[None, :, None], 0)
            if smcg_exact or projection_head is not None:
                u, v, second = compiled_basis(update, trial_step)
                if smcg_exact:
                    au, av = both(u,v)
                    proposal = compiled_projection(u, v, second, -force, au, av)
                    prediction = None
                    features = hidden
                    if vertex_head:
                        # Keep only three predicted scalars per frame in the evaluation recorder.
                        head = network.curvature_head if supervise else projection_head.vertex_head
                        if raw:
                            with torch.no_grad():
                                v, av = compiled_raw_teacher_columns(u, v, au, av)
                        prediction = head.project(hidden, u, v, local_diagonal)
                        features = prediction.detach()
                    if supervise:
                        with torch.no_grad():
                            labels = compiled_label(u, v, force, local_diagonal, graph, active, au, av, features)
                    if projection_head is not None:
                        projection_head.record(u, v, force, local_diagonal, graph, active, au, av, features)
                else:
                    predict = raw_predict if raw else projection_head.predict
                    proposal = predict(u, v, second, force, local_diagonal, hidden if hidden is not None else graph)
            else:
                proposal = (update if network.scale_head else choose_step(
                    update, -force, history.last_gradient, trial_step, local_diagonal))
        with torch.no_grad():
            for dst,src in zip(logbuf,(force,update,trial_step,proposal,torch.zeros_like(force))):dst.copy_(src)
            old_full = torch.stack(backend.trials)
            old_trial = free_nodes(old_full)
            if al_merit:
                for merit in merits:
                    merit.snapshot()
            eligible = active & torch.isfinite(proposal).flatten(1).all(dim=1)
            proposed = torch.where(eligible[:, None, None], proposal.detach(), 0)
            if free_idx is not None:
                proposed = proposed.new_zeros((len(samples), n, 3)).index_copy_(1, free_idx, proposed)
            if trace_contacts:
                contact_before = [contact_trace_state(owner) for owner in owners]
            if quadratic and (trace_contacts or quadratic_base == "pre-step"):
                pre_action = free_nodes(torch.stack([
                    apply_cloth_matrix_views(views, delta)
                    for views, delta in zip(matrix_views, proposed, strict=True)
                ]))
                if trace_contacts:
                    pre_twice_quadratic = (free_nodes(proposed) * pre_action).sum(dim=(1, 2))
                    pre_linear_work = (free_nodes(proposed) * force).sum(dim=(1, 2))
            if captured is None:
                candidate, displacement = backend.step(proposed, eligible, stage)
            else:
                old_anchor = torch.stack(backend.anchors)
                backend.load_proposal(proposed, eligible)
                captured.replay()
                candidate = torch.stack(backend.trials)
                displacement = torch.stack(backend.anchors) - old_anchor
            final_force = free_nodes(torch.stack(rhs))
            logbuf[4].copy_(final_force)
            if quadratic:
                if quadratic_base == "pre-step":
                    action, base_rhs = pre_action, force
                else:
                    action = free_nodes(torch.stack([
                        apply_cloth_matrix_views(views, delta)
                        for views, delta in zip(matrix_views, proposed, strict=True)
                    ]))
                    base_rhs = final_force
                quadratic_gradient = action - base_rhs
                half_work = 0.5 * (free_nodes(proposed) * action)
            active.logical_and_(eligible & good(final_force))
            if quadratic:
                active.logical_and_(torch.isfinite(quadratic_gradient).flatten(1).all(dim=1)
                                    & torch.isfinite(half_work).flatten(1).all(dim=1))
            if al_merit:
                values, grads = zip(*(m.score(a, b) for m, a, b in
                                      zip(merits, old_full, candidate, strict=True)))
                change = torch.stack(values)
                al_gradient = free_nodes(torch.stack(grads)).masked_fill(pinned[None, :, None], 0)
                active.logical_and_(torch.isfinite(change) & torch.isfinite(al_gradient).flatten(1).all(1))
                stats[0].add_(torch.where(active, change, 0).sum())
                stats[1].add_((active & (change < 0)).sum())
                stats[2].add_(active.sum())
                energy.copy_(stats[0] / stats[2].clamp_min(1))
            if native_fb:
                # Absolute force diagnostics only. No residual objective or
                # cross-round energy is inferred from the changing local model.
                post_ms = final_force.square().mean((1, 2))
                pre_ms = force.square().mean((1, 2))
                fb_stats[0].add_(torch.where(active, post_ms.sqrt(), 0).sum())
                fb_stats[1].add_((active & (post_ms < pre_ms)).sum())
                fb_stats[2].add_(active.sum())
                residual.copy_(fb_stats[0] / fb_stats[2].clamp_min(1))
            keep = active[:, None, None]
            valid_update = active.any()
        if quadratic:
            # Differentiate the selected frozen symmetric Schur model.
            # Keep the raw quadratic score comparable across backward policies.
            delta = torch.where(keep, proposal.detach() if normalize_backward else proposal, 0)
            gradient = torch.where(keep, quadratic_gradient, 0)
            work = torch.where(keep, half_work, 0)
            energy_terms = delta * gradient - work
            total_energy = energy_terms.sum() / active.sum().clamp_min(1)
            with torch.no_grad():
                energy.copy_(torch.where(valid_update, total_energy.detach(), energy))
        if proposal_trace is not None:
            with torch.no_grad():
                trace = {
                    "valid": active.tolist(),
                    "proposal_max": proposal.detach().abs().amax(dim=(1, 2)).tolist(),
                    "trial_step_max": (free_nodes(candidate) - old_trial).abs().amax(dim=(1, 2)).tolist(),
                    "force_rms": final_force.square().mean(dim=(1, 2)).sqrt().tolist(),
                }
                if al_merit:
                    trace["al_merit_delta"] = change.tolist()
                if network.scale_head:
                    trace["scale_max"] = next_history.log_scale.detach().exp().amax(dim=(1, 2)).tolist()
                if quadratic:
                    trace["quadratic_term"] = half_work.sum(dim=(1, 2)).tolist()
                    trace["linear_term"] = -(free_nodes(proposed) * base_rhs).sum(dim=(1, 2))
                    trace["linear_term"] = trace["linear_term"].tolist()
                if trace_contacts:
                    trace["contact_changes"] = [compare_contact_trace(before, contact_trace_state(owner))
                                                for before, owner in zip(contact_before, owners, strict=True)]
                    if quadratic:
                        trace["pre_dHd"] = pre_twice_quadratic.tolist()
                        trace["pre_bd"] = pre_linear_work.tolist()
                proposal_trace.append(trace)
        if optimizer is not None:
            muon, adamw = optimizer
            for opt in optimizer:
                opt.zero_grad(set_to_none=True)
            if supervise:
                if supervise in ("curvature", "pooled", "vertex"):
                    # Only the prediction head learns from detached SMCG features and targets.
                    loss, batch_stats = compiled_loss(network.curvature_head, labels, None, None, active, prediction)
                else:
                    loss, batch_stats = compiled_loss(network.curvature_head, labels, u, proposal, active)
                supervision_stats.add_(batch_stats)
                if supervise in ("joint", "curvature", "pooled", "vertex"):
                    torch.autograd.backward((proposal, loss), (native_fb_gradient(final_force, pinned, active), None))
                else:
                    loss.backward()
            elif native_fb:
                proposal.backward(native_fb_gradient(final_force, pinned, active))
            elif al_merit:
                proposal.backward(normalized_proposal_gradient(al_gradient, active))
            elif quadratic and normalize_backward:
                proposal.backward(normalized_proposal_gradient(quadratic_gradient, active))
            elif quadratic:
                (total_energy / (proposal.shape[1] * 3)).backward()
            else:
                proposal.backward(torch.where(keep, -final_force / (proposal.numel() * scale), 0))
            muon.step(enabled=valid_update)
            adamw.found_inf = (~valid_update).float()
            adamw.step()
            del adamw.found_inf
            network.cooldown.advance(valid_update)
        with torch.no_grad():
            if memory:
                memory.advance(outputs[3], keep, net_n)
            history.last_gradient.copy_(torch.where(keep, next_history.last_gradient.detach(), 0))
            actual_trial_step = (free_nodes(candidate) - old_trial).detach()
            obs.copy_(feedback.compiled(update,u,v,proposal,actual_trial_step,force,local_diagonal,active,channels))
            if network.scale_head:
                history.log_scale.copy_(torch.where(keep, next_history.log_scale.detach(), initial_log_scale))
                history.last_update.copy_(torch.where(keep, actual_trial_step, 0))
            else:
                # Native FB gradients are evaluated at the trial state. Pair them
                # with trial displacements, not the DAT-limited anchor motion.
                previous_update = actual_trial_step if native_fb else free_nodes(displacement).detach()
                history.last_update.copy_(torch.where(keep, previous_update, 0))
                trial_step.copy_(torch.where(keep, actual_trial_step, 0))
            force.copy_(torch.where(keep, final_force, 0))
            if not quadratic and not al_merit and not native_fb:
                next_residual = ((force / scale).square().mean(dim=(1, 2)).sum() / active.sum().clamp_min(1)).sqrt()
                residual.copy_(torch.where(valid_update, next_residual, residual))
            successful_updates.add_(valid_update)

    def run(seeds, count, *, diagnostics=None):
        nonlocal captured, full_capture, proposal_trace, trace_contacts
        proposal_trace = [] if diagnostics is not None and diagnostics.get("trace_proposals") and optimizer is None else None
        trace_contacts = proposal_trace is not None and bool(diagnostics.get("trace_contacts"))
        if not isinstance(seeds, list):
            seeds = [seeds]
        mixed = optimizer is not None and hasattr(seeds[0],'remaining')
        starting = [not mixed or s.new_frame for s in seeds]
        finishing = [not mixed or s.remaining<=count for s in seeds]
        start_owners={s.owner for s,v in zip(seeds,starting) if v}
        finish_owners={s.owner for s,v in zip(seeds,finishing) if v}
        if start_owners:
            stage(lambda owner: backend.evaluate_native(owner, first=1, refresh=False) if owner in start_owners else None)
        initial = free_nodes(torch.stack(rhs))
        if mixed and not all(starting):
            mask=torch.tensor(starting,device=force.device)[:,None,None]
            initial=torch.where(mask,initial,force)
        active.copy_(good(initial))
        if diagnostics is not None:
            diagnostics["initial_valid"] = active.tolist()
            diagnostics["initial_rms"] = initial.square().mean(dim=(1, 2)).sqrt().tolist()
        force.copy_(torch.where(active[:, None, None], initial, 0))
        if not quadratic and not native_fb:
            scale.copy_(force.square().mean(dim=(1, 2), keepdim=True).sqrt().clamp_min(1e-6))
        energy.zero_()
        if supervise:
            supervision_stats.zero_()
        if native_fb:
            fb_stats.zero_()
        if al_merit:
            stats.zero_()
        continued = [not v or bool(getattr(s, "check", {}).get("continued", False)) for s,v in zip(seeds,starting)]
        carry = torch.tensor(continued, device=force.device) if any(continued) else None
        # Explicit secants are local to one implicit solve, for both arms.
        reset = torch.tensor(starting, device=force.device)[:,None,None]
        history.last_gradient.masked_fill_(reset,0)
        history.last_update.masked_fill_(reset,0)
        obs.masked_fill_(reset,0)
        if memory:
            memory.boundary(starting,continued,net_n)
        if mixed and not all(starting):
            trial_step.masked_fill_(mask,0)
        else:
            trial_step.zero_()
        if diagnostics is not None:
            diagnostics["continued"] = continued
            if proposal_trace is not None and network.scale_head:
                diagnostics["initial_scale"] = history.log_scale.exp().squeeze(1).tolist()
        residual.fill_(1)
        successful_updates.zero_()
        if native_graph and not full_graph and captured is None and count >= 8:
            captured = torch.cuda.CUDAGraph()
            capture_stream = torch.cuda.Stream()
            with (gpu._suspend_capture_gc(), torch.cuda.graph(captured, stream=capture_stream),
                  gpu.stream(gpu.Stream(handle=capture_stream.cuda_stream))):
                backend.advance(stage)
        energy_trace = [] if quadratic and diagnostics is not None and optimizer is None else None
        trace_rms = [] if optimizer is None else None
        for attempt in range(count):
            pause_if_requested(torch.cuda.synchronize)
            if full_capture is not None:
                full_capture.replay()
                if attempt % 8 == 7 and not active.any().item():
                    break
            elif full_graph and proposal_trace is None and attempt >= 2:
                full_capture = torch.cuda.CUDAGraph()
                if not hasattr(network,"capture_stream"):
                    network.capture_stream=torch.cuda.Stream()
                    network.shared_pool=torch.cuda.graph_pool_handle()
                stream=network.capture_stream
                with (gpu._suspend_capture_gc(), torch.cuda.graph(full_capture, stream=stream,pool=network.shared_pool),
                      gpu.stream(gpu.Stream(handle=stream.cuda_stream))):
                    correction()
                pause_if_requested(torch.cuda.synchronize)
                full_capture.replay()
            else:
                correction()
                if not active.any().item():
                    break
            records.append(torch.stack(logbuf))
            if trace_rms is not None:
                trace_rms.append((attempt+1,force.square().mean((1,2)).sqrt().masked_fill(~active,float("nan"))))
            if energy_trace is not None:
                energy_trace.append(energy.item() if active.any().item() else None)
        result = successful_updates.item(), (energy if quadratic or al_merit else residual).item()
        if native_fb and diagnostics is not None:
            if supervise:
                angle, nangle, matrix, nmatrix = supervision_stats.tolist()
                diagnostics.update(direction_loss=angle/max(1,nangle), curvature_loss=matrix/max(1,nmatrix),
                                   direction_labels=nangle, curvature_labels=nmatrix)
            diagnostics["fb_force_rms_mean"] = result[1]
            diagnostics["fb_force_decrease_fraction"] = (fb_stats[1] / fb_stats[2].clamp_min(1)).item()
            diagnostics["fb_count"] = int(fb_stats[2].item())
        if al_merit and diagnostics is not None:
            diagnostics["al_merit_delta"] = energy.item()
            diagnostics["dofs_per_sample"] = net_n * 3
            diagnostics["al_descent_fraction"] = (stats[1] / stats[2].clamp_min(1)).item()
            diagnostics["al_count"] = int(stats[2].item())
        if quadratic and diagnostics is not None:
            diagnostics["quadratic_energy"] = energy.item()
            diagnostics["dofs_per_sample"] = net_n * 3
            if energy_trace is not None:
                diagnostics["quadratic_energy_trace"] = energy_trace
        if diagnostics is not None:
            if trace_rms is not None:
                diagnostics["rms_curve"]={i:x.tolist() for i,x in trace_rms}
            diagnostics["final_valid"] = active.tolist()
            diagnostics["final_rms"] = [value if valid else None for value, valid in
                                        zip(force.square().mean(dim=(1, 2)).sqrt().tolist(),
                                            diagnostics["final_valid"], strict=True)]
        if finish_owners:
            stage(lambda owner: backend._when(backend.flags[owner][1], owner.commit_frame) if owner in finish_owners else None)
        if native_fb:
            committed = (active & (torch.stack(statuses) == 0)).tolist()
            if mixed:
                diagnostics["good_chunks"]=committed
                diagnostics["continued"]=[a and b for a,b in zip(continued,starting)]
                committed=[ok and due for ok,due in zip(committed,finishing)]
            for sample, valid in zip(seeds, committed, strict=True):
                sample.can_continue = valid
            if diagnostics is not None:
                diagnostics["committed"] = committed
                if proposal_trace is not None and network.scale_head:
                    diagnostics["end_scale"] = history.log_scale.exp().squeeze(1).tolist()
        if proposal_trace is not None:
            diagnostics["proposals"] = proposal_trace
            proposal_trace = None
        return result

    return run, stage,records,backend,apply_basis


def corrections(samples, network, optimizer, count, choose_step, *, native_graph=False, full_graph=False,
                quadratic=False, quadratic_base="post-eval", normalize_backward=True, al_merit=False, native_fb=False, smcg_exact=False):
    run, _ = prepare_corrections(samples, network, optimizer, choose_step,
                                 native_graph=native_graph, full_graph=full_graph, quadratic=quadratic,
                                 quadratic_base=quadratic_base, normalize_backward=normalize_backward, al_merit=al_merit, native_fb=native_fb, smcg_exact=smcg_exact)
    return run(samples, count)


@torch.no_grad()
def last_gradient_norms(network):
    """Read the last backward buffers after replay, outside the captured graph."""
    groups = {"backbone": [], "direction": [], "curvature": [], "memory": []}
    for name, param in network.original.named_parameters():
        if param.grad is not None:
            groups["memory" if name.startswith("memory.") else "direction" if name.startswith("direction_head.") else "backbone"].append(param.grad)
    if hasattr(network, "curvature_head"):
        groups["curvature"] = [p.grad for p in network.curvature_head.parameters() if p.grad is not None]
    norms = {name: torch.stack(torch._foreach_norm(grads)).norm()
             for name, grads in groups.items() if grads}
    if not norms:
        return {}
    return dict(zip((f"grad/{k}_last_l2" for k in norms), torch.stack(list(norms.values())).tolist(), strict=True))


class CompiledNetwork:
    def __init__(self, *, bf16=False, scalar_features=False, scale_head=False):
        self.bf16 = bf16
        self.scale_head = scale_head
        self.original = LearnedOptimizer(context_channels=0 if scale_head else 7,
                                         direction_only=not scale_head, scalar_features=scalar_features).cuda()
        if M3_ENABLED:
            self.original.memory = M3().cuda()
            del self.original.blocks[0].mlp
        self.compiled = torch.compile(self.original, dynamic=True, fullgraph=True,
                                      options={"triton.cudagraphs": False})


def main():
    launched = time.perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-fb", action="store_true",
                        help="Backpropagate the frozen local FB potential via negative post-eval native RHS")
    parser.add_argument("--al-merit", action="store_true")
    parser.add_argument("--quadratic-loss", action="store_true")
    parser.add_argument("--normalize-backward", action=argparse.BooleanOptionalAction, default=None,
                        help="Normalize each native FB, AL or quadratic proposal gradient by its own RMS before averaging "
                             "(default on for new quadratic runs, inherited on resume)")
    parser.add_argument("--quadratic-base", choices=("post-eval", "pre-step"), default="post-eval",
                        help="Choose the frozen Schur model used to score the proposed increment")
    step_options = parser.add_mutually_exclusive_group()
    parser.add_argument("--smcg-supervision", choices=("direct", "joint", "curvature", "pooled", "vertex"), help="Online SMCG supervision. curvature, pooled and vertex keep native FB as the sole direction gradient")
    parser.add_argument("--smcg-raw-basis", action="store_true",
                        help="Project the exact operator on the unnormalized direction and previous displacement")
    parser.add_argument("--smcg-exact", action="store_true", help="Project the assembled pre-step cloth operator onto the SMCG basis")
    step_options.add_argument("--smcg", action="store_true",
                              help="Use the learned direction with a damped two-dimensional SMCG step")
    step_options.add_argument("--scale-head", action="store_true",
                        help="Use the upstream nine-feature NeDO model and autoregressive step scale")
    parser.add_argument("--scalar-features", action="store_true",
                        help="Use direction-preserving per-sample scalars in the GNN inputs")
    parser.add_argument("--recorded-root", nargs="+", type=Path)
    parser.add_argument("--root", type=Path, default=Path(".cache/clothtransformer"))
    parser.add_argument("--legacy", type=Path, default=Path(".cache/data"))
    parser.add_argument("--dlayers", type=Path)
    parser.add_argument("--hint", action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--updates", type=int, default=500_000)
    parser.add_argument("--corrections", type=int, default=50)
    parser.add_argument("--validate-every", type=int, default=5000)
    parser.add_argument("--checkpoint-every", type=int, default=5000)
    parser.add_argument("--prefetch", type=int, default=4)
    parser.add_argument("--source-mix", choices=("uniform", "archive-count", "coverage-balanced", "adaptive"), default="uniform")
    parser.add_argument("--coverage-reference-rollouts", type=int, default=None,
                        help="Set the largest family quota in a balanced coverage cycle")
    parser.add_argument("--prefetch-batch", action="store_true",
                        help="Decode recorded inputs for one upcoming coverage group")
    parser.add_argument("--reuse-rollouts", type=int, default=1)
    parser.add_argument("--continuous-frames", action="store_true",
                        help="Keep native and NeDO state across consecutive valid frames of a recorded window")
    parser.add_argument("--recorded-window", type=int, default=1,
                        help="Sample up to this many consecutive eligible frames per recorded window")
    parser.add_argument("--worker-updates", type=int, default=0)
    parser.add_argument("--vram-limit-gib", type=float, default=0)
    parser.add_argument("--bf16", action="store_true", help="Autocast the direction network only")
    parser.add_argument("--full-graph", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--native-graph", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--wandb-project")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--sources", nargs="+", default=None)
    parser.add_argument("--human-batch-cap", type=int, default=0)
    parser.add_argument("--muon-precision", choices=("bf16", "fp32"), help="Newton-Schulz math only")
    parser.add_argument("--muon-lr", type=float, help="Muon base LR before shape scaling (default 1e-4)")
    parser.add_argument("--adamw-lr", type=float, help="AdamW vector LR (default 1e-4)")
    parser.add_argument("--muon-adjust-lr", choices=("original", "match_rms_adamw", "spectral_unclamped"))
    parser.add_argument("--muon-backend", choices=("batched", "torch"),
                        help="Batched Newton-Schulz or torch.optim.Muon with a CUDA Graph-safe skip")
    parser.add_argument("--online-physics", action="store_true")
    args = parser.parse_args()
    if args.human_batch_cap < 0 or args.human_batch_cap == 1:
        parser.error("Human batch cap must be zero or at least two")
    if (args.online_physics or args.source_mix == "adaptive") and not (args.native_fb and args.recorded_root):
        parser.error("Adaptive sampling and online physics require recorded native FB training")
    if min(args.updates, args.batch_size, args.reuse_rollouts, args.recorded_window, args.corrections, args.validate_every, args.checkpoint_every) <= 0:
        parser.error("Updates, corrections and intervals must be positive")
    if (args.batch_size != 1 or args.reuse_rollouts != 1) and not args.recorded_root:
        parser.error("Batched training requires --recorded-root")
    if args.scale_head and args.scalar_features:
        parser.error("--scale-head uses the upstream feature normalization")
    if args.continuous_frames and (not args.native_fb or args.recorded_window < 2 or args.reuse_rollouts < 2):
        parser.error("--continuous-frames requires --native-fb and window/reuse lengths of at least two")
    if args.smcg_raw_basis and (not args.smcg_exact or args.smcg_supervision not in (None, "vertex")):
        parser.error("--smcg-raw-basis requires --smcg-exact and optional vertex supervision")
    if args.smcg_supervision and not args.smcg_exact:
        parser.error("--smcg-supervision requires --smcg-exact")
    if args.smcg_exact and not (args.smcg and args.native_fb):
        parser.error("--smcg-exact requires --smcg --native-fb")
    if args.native_fb and (not args.recorded_root or not (args.scale_head or args.smcg) or args.quadratic_loss
                           or args.al_merit or args.normalize_backward is False):
        parser.error("--native-fb requires recorded cloth, --scale-head or --smcg, normalized backward and no other objective")
    if args.al_merit and (not args.recorded_root or not args.scale_head or args.quadratic_loss
                          or args.normalize_backward is False):
        parser.error("--al-merit requires recorded cloth, scale head, normalized backward and no quadratic loss")
    if args.normalize_backward and not (args.quadratic_loss or args.al_merit or args.native_fb):
        parser.error("--normalize-backward requires --native-fb, --al-merit or --quadratic-loss")
    if args.quadratic_base != "post-eval" and not args.quadratic_loss:
        parser.error("--quadratic-base requires --quadratic-loss")
    if args.quadratic_loss and not args.recorded_root:
        parser.error("--quadratic-loss requires recorded roots")
    if args.coverage_reference_rollouts is not None and (args.coverage_reference_rollouts < 1
                                                        or args.source_mix != "coverage-balanced"):
        parser.error("--coverage-reference-rollouts requires a positive coverage-balanced quota")
    if args.prefetch_batch and (args.source_mix not in ("coverage-balanced", "adaptive") or args.batch_size < 2
                                or not args.vram_limit_gib):
        parser.error("--prefetch-batch requires coverage-balanced or adaptive sampling, batching and a VRAM limit")
    if args.source_mix == "coverage-balanced" and not args.recorded_root:
        parser.error("--source-mix coverage-balanced requires --recorded-root")
    if args.sources and "dlayers" in args.sources and args.dlayers is None and not args.recorded_root:
        parser.error("--sources dlayers requires --dlayers")
    args.output.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output / "checkpoint.pt"
    if not args.resume and (checkpoint.exists() or (args.output / "metrics.jsonl").exists()):
        parser.error("Existing run directory requires --resume")
    state = torch.load(checkpoint, weights_only=False, map_location="cpu") if args.resume else None
    saved_opts = [o["param_groups"][0] for o in state["optimizers"]] if state else [{}, {}]
    args.muon_backend = args.muon_backend or (state["config"].get("muon_backend") if state else None) or "batched"
    args.muon_precision = args.muon_precision or (state["config"].get("muon_precision") if state else None) or "bf16"
    if args.muon_backend == "torch" and args.muon_precision != "bf16":
        parser.error("torch.optim.Muon uses BF16 internally. Select --muon-backend batched for FP32")
    args.muon_adjust_lr = args.muon_adjust_lr or saved_opts[0].get("adjust_lr_fn") or "original"
    for name, group in zip(("muon_lr", "adamw_lr"), saved_opts, strict=True):
        if getattr(args, name) is None:
            setattr(args, name, float(state["config"].get(name, group["lr"])) if state else 1e-4)
        if not math.isfinite(getattr(args, name)) or getattr(args, name) < 0:
            parser.error(f"{name} must be finite and nonnegative")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    network = CompiledNetwork(bf16=args.bf16, scalar_features=args.scalar_features,
                              scale_head=args.scale_head)
    network.smcg_supervision = args.smcg_supervision
    network.smcg_raw_basis = args.smcg_raw_basis
    params = list(network.original.parameters())
    if args.smcg_supervision:
        from training.smcg_head import make_curvature_head
        network.curvature_head = make_curvature_head(args.smcg_supervision, network.original.width).cuda()
        if args.smcg_supervision == "vertex":
            network.curvature_head.project = torch.compile(network.curvature_head.forward, fullgraph=True, dynamic=True)
        params.extend(network.curvature_head.parameters())
    print("MIMO" if M3_ENABLED else "MLP", "resume" if args.resume else "random init",sum(p.numel() for p in params),flush=True)
    muon_class = TorchMuon if args.muon_backend == "torch" else BatchedMuon
    muon_opts = {} if True else {
        "ns_dtype": torch.float32 if args.muon_precision == "fp32" else torch.bfloat16}
    optimizer = (muon_class([p for p in params if p.ndim == 2], lr=args.muon_lr,
                            adjust_lr_fn=args.muon_adjust_lr, **muon_opts),
                 torch.optim.AdamW([p for p in params if p.ndim != 2], lr=args.adamw_lr, fused=True, capturable=True))
    choose_step = torch.compile(smcg_step, dynamic=True, fullgraph=True)
    proposals = Counter()
    proposal_log = (args.output / "proposals.jsonl").open("a", buffering=65536)

    def log_proposal(row):
        source = row["clip"].split("/")[0]
        proposals[source, "proposed"] += 1
        proposals[source, "accepted"] += row["accepted"]
        print(json.dumps(row), file=proposal_log)

    if args.recorded_root:
        from training.fb.mixed_fast_sampler import RecordedRolloutSampler
        from training.instance_budget import before_chunk, advance

        sampler = RecordedRolloutSampler(args.recorded_root, seed=args.seed, split="train", log=log_proposal, online_physics=args.online_physics, quadratic=args.quadratic_loss or args.smcg_exact)
        validation = RecordedRolloutSampler(args.recorded_root, seed=args.seed + 1, split="val", quadratic=args.quadratic_loss or args.smcg_exact)
        args.sources = args.sources or sorted(sampler.catalog)
        if not args.sources or any(source not in sampler.catalog for source in args.sources):
            parser.error("Each requested source needs a recorded training split")
    else:
        args.sources = args.sources or [*SUBSETS, "vto"]
        options = dict(legacy=args.legacy, hints=args.hint, dlayers=args.dlayers)
        sampler = OnlineClothTransformer(args.root, seed=args.seed, split="train", log=log_proposal,
                                         prefetch=args.prefetch, **options)
        validation = OnlineClothTransformer(args.root, seed=args.seed + 1, split="val", **options)
    adaptive = None
    if args.source_mix == "adaptive":
        from training.adaptive_cloth import Curriculum
        adaptive = sampler.adaptive = Curriculum(args.sources, args.seed)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
              if k not in ("updates", "resume", "output")}
    if args.normalize_backward is None:
        config["normalize_backward"] = args.quadratic_loss or args.al_merit or args.native_fb
    if args.recorded_root:
        config["recorded_root"] = [str(path) for path in args.recorded_root]
        config["objective"] = (f"enjade_{args.quadratic_base.replace('-', '_')}_primal_quadratic"
                               if args.quadratic_loss else "enjade_online_force_at_nedo_proposal")
        if args.al_merit:
            config["objective"] = "enjade_post_eval_cloth_al"
        if args.native_fb:
            config["objective"] = "enjade_post_eval_native_fb_local_potential"
        if args.smcg_supervision:
            config["objective"] = "online_smcg_" + args.smcg_supervision
        config["pcg"] = False
    config.update(temporal="m3" if M3_ENABLED else "mlp", warm_start=None, mimo_rank=4 if M3_ENABLED else 0, cell_bptt=2 if M3_ENABLED else 0, frame_local=True)
    step = frame = 0
    run_id = None
    if args.resume:
        state["config"].setdefault("normalize_backward", False)
        if args.normalize_backward is None:
            config["normalize_backward"] = state["config"]["normalize_backward"]
        state["config"].setdefault("continuous_frames", False)
        state["config"].setdefault("native_fb", False)
        state["config"].setdefault("al_merit", False)
        state["config"].setdefault("quadratic_loss", False)
        state["config"].setdefault("quadratic_base", "post-eval")
        state["config"].setdefault("scalar_features", False)
        state["config"].setdefault("scale_head", False)
        state["config"].setdefault("smcg", False)
        state["config"].setdefault("smcg_exact", False)
        state["config"].setdefault("smcg_raw_basis", False)
        state["config"].setdefault("smcg_supervision", None)
        state["config"].setdefault("coverage_reference_rollouts", None)
        state["config"].setdefault("bf16", False)
        state["config"].setdefault("recorded_window", 1)
        state["config"].setdefault("prefetch_batch", False)
        state["config"].setdefault("online_physics", False)
        state["config"].setdefault("human_batch_cap", 0)
        # Both implementations use the official Muon state dict layout.
        for name in ("muon_backend", "muon_precision", "muon_adjust_lr", "muon_lr", "adamw_lr"):
            state["config"][name] = getattr(args, name)
        if adaptive:
            adaptive.restore(state["curriculum"])
        # A recorded sampling window changes frame selection only.
        resumed_config = {**state["config"], "recorded_window": args.recorded_window,
                          "prefetch_batch": args.prefetch_batch}
        resumed_config["wandb_project"]=None
        if config != resumed_config:
            raise ValueError("Resume requires the saved config")
        network.original.load_state_dict(state["network"])
        if args.smcg_supervision:
            network.curvature_head.load_state_dict(state["curvature_head"])
        for opt, tensors in zip(optimizer, state["optimizers"], strict=True):
            opt.load_state_dict(tensors)
        optimizer[0].param_groups[0].update(lr=args.muon_lr, adjust_lr_fn=args.muon_adjust_lr)
        optimizer[1].param_groups[0]["lr"] = args.adamw_lr
        step, frame, run_id = state["step"], state["frame"], state["wandb_id"]
        sampler.rng.setstate(state["sampler_rng"])
        validation.rng.setstate(state["validation_rng"])
        sampler.rejected_assets.update(state["rejected_assets"])
    from training.ema_plateau import GraphEMA
    assert args.updates==500000
    initial = state if state is not None else dict(
        step=0,network=network.original.state_dict(),curvature_head=network.curvature_head.state_dict(),
        controller=dict(lr=args.muon_lr,ema_start=0,decay=0.999,last_eval=-1,
                        stale=0,next_eval=args.validate_every))
    cooldown = network.cooldown = GraphEMA(optimizer,network,initial)
    control = cooldown.control
    next_eval = control['next_eval']
    assert step < next_eval <= args.updates
    from training.interleaved_cloth import Rotation
    from training.fb.pinnedpool import Area
    rotation = Rotation(adaptive, state["rotation"] if state else None)
    bank = {}
    torch.compiler.config.force_cudagraph_gc=False
    quantum=10
    chunk=state.get("rotation_chunk",0) if state else 0
    resident=None
    starting_step = step
    speed_step, speed_time, speed_samples = step, time.perf_counter(), 0
    print("Mixed fast worker",step,flush=True)
    run = None
    assert not args.wandb_project
    if args.wandb_project:
        import wandb
        run = wandb.init(project=args.wandb_project, id=run_id, resume="must" if run_id else None, config=config)

    old_step = step

    def save():
        pending = checkpoint.with_suffix(".tmp")
        cooldown.check(step)
        torch.save(dict(instance_schedule=dict(budgets=[10,20,30], horizon_unlock=5000, quantum=10),ema=cooldown.ema, controller=control, cooldown=cooldown.spec, rotation=rotation.state(), rotation_chunk=chunk, config=config, network=network.original.state_dict(),
                        curvature_head=network.curvature_head.state_dict() if args.smcg_supervision else None,
                        optimizers=[opt.state_dict() for opt in optimizer], step=step, frame=frame,
                        sampler_rng=sampler.rng.getstate(), validation_rng=validation.rng.getstate(),
                        rejected_assets=sampler.rejected_assets, curriculum=adaptive.state() if adaptive else None,
                        wandb_id=None if run is None else run.id), pending)
        pending.replace(checkpoint)
        if step and (step == args.updates or step%5000==0):
            snapshot = checkpoint.with_name(f"step-{step}.pt")
            if not snapshot.exists():
                snapshot.hardlink_to(checkpoint)

    if state is None:
        save()
        (args.output / "step-0.pt").hardlink_to(checkpoint)
    # Long-lived modules are outside the cyclic world graph. Bound full sweeps
    # by retirement count and pressure instead of flushing every expired world.
    gc.collect()
    gc.freeze()
    gc.set_threshold(30000, 20, 10000)
    retirements = 0
    stagnant = 0
    sample = runner = native_stage = None
    source = None
    weights = ([len(sampler.catalog[name]) for name in args.sources]
               if args.recorded_root and args.source_mix != "uniform" else None)
    coverage_schedule = []
    if args.source_mix == "coverage-balanced":
        # Assign each family a share of a shuffled cycle. Rare families get a
        # shorter reuse window, so coverage does not upweight them to a full group.
        groups = []
        largest = max(weights)
        reference_rollouts = args.coverage_reference_rollouts or 4 * args.reuse_rollouts
        for name, weight in zip(args.sources, weights, strict=True):
            rollouts = max(1, round(reference_rollouts * weight / largest))
            groups_count = math.ceil(rollouts / args.reuse_rollouts)
            for group in range(groups_count):
                size = (group + 1) * rollouts // groups_count - group * rollouts // groups_count
                groups.append((name, size))
        random.Random(args.seed).shuffle(groups)
        coverage_schedule = [(name, index == 0, index + 1 == count)
                             for name, count in groups for index in range(count)]
    worker_end = min(args.updates, step + args.worker_updates) if args.worker_updates else args.updates
    worker_end = min(worker_end, next_eval, int(os.environ.get("NEDO_END","500000")))
    executor = ThreadPoolExecutor(max_workers=1) if args.prefetch_batch else None
    prefetched = None

    def batch_size(name):
        if args.human_batch_cap and name.startswith("human"):
            return min(args.human_batch_cap, args.batch_size)
        return args.batch_size

    def prepare_batch(index, name):
        sampler.prefetch(name, seed=args.seed + index, count=batch_size(name))

    try:
        stream = gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)
        with gpu.stream(stream), (args.output / "metrics.jsonl").open("a", buffering=1) as log:
            while step < worker_end:
                pause_if_requested(torch.cuda.synchronize)
                checkpoint_if_requested(save)
                start=time.perf_counter()
                source, left = rotation.peek()
                group_end = left == 1 and chunk==4
                reuse = source in bank
                if reuse:
                    sample,runner,native_stage,area,age,grads = bank.pop(source)
                    if resident is not area:
                        torch.cuda.synchronize()
                        area.park(True)
                        resident=area
                    for p,g in zip(params,grads,strict=True):
                        p.grad=g
                else:
                    torch.cuda.synchronize()
                    area=Area()
                    resident=area
                    age=0
                restored=time.perf_counter()
                frame += 1
                loader_start = sampler.loader_wait_s
                prefetched_batch = False
                try:
                    if reuse:
                        before_chunk(sample,sampler,native_stage,step,False)
                    else:
                        if prefetched is not None and prefetched[0]==source:
                            prefetched[1].result()
                            prefetched_batch=True
                            prefetched=None
                        area.__enter__()
                        sampler.area=area
                        if sample is None and args.recorded_root and args.batch_size > 1:
                            sample = sampler.sample_batch(source, batch_size=batch_size(source), max_attempts=32,
                                                          order_seed=args.seed + frame - 1 if prefetched_batch or adaptive else None)
                        elif sample is None:
                            sample = sampler.sample(source, max_attempts=12 if source == "contour_layers" else 96)
                        before_chunk(sample,sampler,None,step,True)
                        # Cover the longest sampled instance before retiring the batch.
                        lifetime=max((16 if source.startswith("human") else 40)*2,
                                     max(v.horizon*v.budget//10 for v in sample))
                        for v in sample: v.lifetime=lifetime
                        runner, native_stage = prepare_corrections(sample, network, optimizer, choose_step,
                                                     native_graph=args.native_graph, full_graph=args.full_graph, quadratic=args.quadratic_loss,
                                                     quadratic_base=args.quadratic_base,
                                                     normalize_backward=config["normalize_backward"], al_merit=args.al_merit, native_fb=args.native_fb, smcg_exact=args.smcg_exact)
                except SampleExhausted:
                    sample = runner = native_stage = None
                    gc.collect()
                    stagnant += 1
                    if stagnant >= len(args.sources) * 4:
                        raise RuntimeError("Repeated sampling failures without an optimizer update")
                    continue
                finally:
                    if not reuse:
                        area.__exit__()
                        sampler.area=None
                prepared = time.perf_counter()
                # Anchor slots are deterministic. Decode the next fixed family
                # while this one is training, without advancing curriculum RNG.
                if executor is not None and prefetched is None:
                    anchor=rotation.slots[(rotation.i+1)%len(rotation.slots)][0]
                    if anchor is not None and anchor not in bank:
                        last_frame=frame+left*5-chunk-1
                        prefetched=anchor,executor.submit(prepare_batch,last_frame,anchor)
                old_step = step
                if args.vram_limit_gib:
                    free_bytes, total_bytes = torch.cuda.mem_get_info()
                    if total_bytes-free_bytes >= (args.vram_limit_gib-.35)*(1<<30) and not reuse:
                        gc.collect()
                        torch.cuda.empty_cache()
                        free_bytes,total_bytes=torch.cuda.mem_get_info()
                    if total_bytes - free_bytes >= args.vram_limit_gib * (1 << 30):
                        print(f"Stopping before correction at step {step}: GPU memory limit reached", flush=True)
                        save()
                        break
                chunk=(chunk+1)%5
                if chunk==0:
                    rotation.advance()
                if group_end and executor is not None:
                    name = rotation.peek()[0]
                    if name not in bank and (prefetched is None or prefetched[0]!=name):
                        prefetched = name, executor.submit(prepare_batch, frame, name)
                measures = {} if args.quadratic_loss or args.al_merit or args.native_fb else None
                count=min(quantum, worker_end-step)
                updated, residual = runner(sample, count, diagnostics=measures)
                corrected=time.perf_counter()
                free_bytes, total_bytes = torch.cuda.mem_get_info()
                device_used_gib = (total_bytes - free_bytes) / (1 << 30)
                feedback=adaptive.update(source,sample,{**measures,"committed":measures["good_chunks"]})
                feedback.update(advance(sample,measures,count))
                feedback["physics/contact_draws"]=feedback["rollout/new_instances"]
                feedback["physics/new_worlds"]=len(sample) if not reuse else 0
                if args.smcg_supervision == "vertex" and updated and any(measures["final_valid"]):
                    feedback.update(last_gradient_norms(network))
                age+=1
                t_retire=time.perf_counter()
                gc_time=flush_time=0.
                full_sweep=False
                expired = group_end and age >= sample[0].lifetime
                if not expired:
                    if group_end:
                        torch.cuda.synchronize()
                        area.park(False)
                        resident=None
                        torch.cuda.synchronize();print(source, "parked", (torch.cuda.mem_get_info()[1]-torch.cuda.mem_get_info()[0])//2**20, "dense",((9<<30)-area.left)//2**20,flush=True)
                    bank[source]=(sample,runner,native_stage,area,age,[p.grad for p in params])
                if expired:
                    area.release()
                sample = runner = native_stage = area = grads = None
                if expired:
                    torch.cuda.synchronize()
                    resident=None
                    retirements+=1
                    pressure = device_used_gib > min(20.,args.vram_limit_gib-1.)
                    full_sweep = pressure or retirements>=8
                    t_gc=time.perf_counter()
                    gc.collect(2 if full_sweep else 1)
                    gc_time=time.perf_counter()-t_gc
                    if full_sweep:
                        retirements=0
                    if pressure:
                        t_flush=time.perf_counter()
                        torch.cuda.empty_cache()
                        flush_time=time.perf_counter()-t_flush
                feedback.update({"timing/retire_s":time.perf_counter()-t_retire,
                                 "timing/world_gc_s":gc_time,"timing/cache_flush_s":flush_time,
                                 "timing/full_sweep":int(full_sweep),"timing/world_expired":int(expired)})
                if free_bytes < 0.15 * total_bytes:
                    torch.cuda.empty_cache()
                    free_bytes, total_bytes = torch.cuda.mem_get_info()
                step += updated
                stagnant = 0 if updated else stagnant + 1
                if stagnant >= len(args.sources) * 4:
                    raise RuntimeError("Repeated native correction failures without an optimizer update")
                trained = time.perf_counter()
                row = {**feedback, "step": step, "source": source,
                       "optimizer/muon_base_lr": control['lr'], "optimizer/adamw_lr": control['lr'], "train/updated": updated,
                       "train/batch_size": batch_size(source), "progress/total_updates": args.updates,
                       "progress/percent": 100 * step / args.updates,
                       "timing/sampling_s": prepared - start,
                       "timing/restore_s": restored-start, "timing/world_or_reseed_s": prepared-restored,
                       "timing/compiled_s": corrected-prepared,"timing/bookkeeping_s":trained-corrected,
                       "sample/prefetched_batch": int(prefetched_batch),
                       "timing/loader_wait_s": sampler.loader_wait_s - loader_start, "timing/correction_s": trained - prepared,
                       "train/end_to_end_updates_s": updated / max(trained - start, 1e-9),
                       "gpu/device_used_gib": device_used_gib,
                       "gpu/torch_reserved_gib": torch.cuda.memory_reserved() / (1 << 30)}
                if args.native_fb:
                    for key in ("fb_force_rms_mean", "fb_force_decrease_fraction", "fb_count"):
                        row["train/" + key] = measures[key]
                    if args.smcg_supervision:
                        keys = ("curvature_loss", "curvature_labels")
                        if args.smcg_supervision not in ("curvature", "pooled", "vertex"):
                            keys += ("direction_loss", "direction_labels")
                        for key in keys:
                            row["train/"+key] = measures[key]
                        row["train/loss"] = measures["direction_loss"] + measures["curvature_loss"]
                    end = [v for v in measures["final_rms"] if v is not None]
                    row["train/final_valid"] = len(end)
                    row["train/continued"] = sum(measures["continued"])
                    row["train/committed"] = sum(measures["committed"])
                    if end:
                        row["train/final_force_rms"] = sum(end) / len(end)
                elif args.al_merit:
                    for key in ("al_merit_delta", "al_descent_fraction", "al_count"):
                        row["train/" + key] = measures[key]
                    row["train/loss"] = measures["al_merit_delta"] / measures["dofs_per_sample"]
                elif measures is not None:
                    row["train/quadratic_energy"] = measures["quadratic_energy"]
                    row["train/loss"] = measures["quadratic_energy"] / measures["dofs_per_sample"]
                else:
                    row["train/relative_residual"] = residual
                    row[f"train/{source}/relative_residual"] = residual
                row.update({f"sample/{s}/{key}": n for (s, key), n in proposals.items()})
                # The supervisor validates all 47 frames outside the training context.
                elapsed = time.perf_counter() - launched
                wall_rate = (step - starting_step) / max(elapsed, 1e-9)
                row.update({"train/wall_updates_s": wall_rate, "progress/elapsed_s": elapsed})
                speed_samples += updated * row["train/batch_size"]
                if step-speed_step >= 8000:
                    now = time.perf_counter()
                    row["speed/mixed_updates_s"] = (step-speed_step)/(now-speed_time)
                    row["speed/mixed_samples_s"] = speed_samples/(now-speed_time)
                    speed_step, speed_time, speed_samples = step, now, 0
                if wall_rate > 0:
                    row["progress/eta_s"] = (args.updates - step) / wall_rate
                row["ema/updates"] = step - control['ema_start']
                row["ema/decay"] = control['decay']
                if old_step == control["last_eval"]:
                    row.update(control['logs'])
                if step == args.updates:
                    (args.output/'fixed47/final-row.json').write_text(json.dumps(row))
                else:
                    print(json.dumps(row), file=log)
                proposal_log.flush()
                if run:
                    run.log({k: v for k, v in row.items() if k not in ("source", "step")}, step=step)
                recycle = args.vram_limit_gib and row["gpu/device_used_gib"] >= args.vram_limit_gib
                if recycle:
                    gc.collect()
                    torch.cuda.empty_cache()
                    free_bytes,total_bytes=torch.cuda.mem_get_info()
                    recycle=(total_bytes-free_bytes)>=args.vram_limit_gib*(1<<30)
                if (old_step // 50000 != step // 50000 or old_step // args.checkpoint_every != step // args.checkpoint_every or step == worker_end
                        or old_step == 0 and step > 0 or recycle):
                    save()
                if recycle:
                    print(f"Releasing native GPU context at step {step} (device {row['gpu/device_used_gib']:.1f} GiB)",
                          flush=True)
                    break
    finally:
        gc.unfreeze()
        bank.clear()
        gc.collect()
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)
        proposal_log.close()
        sampler.close()
        validation.close()
        if run:
            run.finish()


if __name__ == "__main__":
    import traceback, os
    try: main()
    except SystemExit as exc:
        # The checkpoint has been replaced and main's finally block has run.
        # Match the normal worker exit without PyTorch interpreter teardown.
        if exc.code == 75:
            os._exit(75)
        raise
    except Exception:
        traceback.print_exc()
        os._exit(1)
    os._exit(0)
