# FB training with presolve secants

Run `bash start.sh` here. The 500,000-step run starts from seed 317 on an empty train directory. An existing train/checkpoint.pt resumes that run. Archived mesh contacts and synthetic plane contacts were checked in verify.log. The script checks final weights and runs the frozen sphere and held-out panel after training.

The current network input and backward signal use native trial gradients. For a persistent contact, transport the presolve multiplier into the post-step frame and recompute its FB force at the post-step geometry with the current compliance. Store the previous gradient plus J_post^T (F_post(old) - F_post(new)). Subtracting this history from the actual current gradient yields the presolve multiplier secant before feature soft clipping. Unmatched contacts retain the native gradient difference. The solver keeps its own recovered multipliers. Use fb.WorldBatch for inference with these weights.

The launcher waits for the previous run and its evaluations to exit before acquiring the GPU. The first attempt exceeded the 22 GiB device cap while the previous job held allocations. Progress is in train/train.jsonl. The backward pass directly consumes the post-eval trial gradient, so the scalar loss field is null.
