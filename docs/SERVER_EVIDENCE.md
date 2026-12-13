# Server evidence

The 2026-12-07 collection archive passed ZIP integrity checking and all 1,492 collected-file hashes matched its collection report. Archive and imported file hashes are in `provenance/server_evidence.json`.

## Source compatibility

The D/P frozen package contains 18 Python files. Five differ from the retained L-capable core: models.py, engine.py, anchor_cache.py, cli.py, and complexity.py. The model change adds optional temporal width; its default is the spatial width. Four tests compare D/P spatial and temporal modules with strictly identical states, including nonzero temporal corrections. CPU outputs are bitwise identical. This verifies model behavior, not equivalence of all CLI workflows: cache-generation and Lite workflows have additional changes.

The spatial-only L preset contains inactive temporal settings; historical spatial training used temporal_hidden=null and temporal_residual=true. No temporal module is constructed for this spatial model. The active L temporal model uses width 24 and disables the final temporal refiner.

## Configuration records

`experiments/archived_configs` contains deduplicated evidence records, including intermediate runs. Presence here does not mean a run was selected for the paper. Use frozen_dp.json and frozen_l.json to identify selected checkpoints. Historical paths use `${SERVER_HOME}` as a documentation placeholder, not an automatically expanded launcher variable. Original hashes refer to original bytes; destination hashes refer to redacted copies.

The three subset manifests preserve original sample indices. Ridge assets are named by byte hashes and can be resolved from prior_sha256 in the frozen manifest. They are not neural network checkpoints.

Inspected formal ASTRF configs use 100 spatial epochs with cosine scheduling, 30 temporal epochs with fixed learning rate, learning rate 0.0005, weight decay 0.00001, Charbonnier weight 0.05, and AMP disabled. EDSR configs enable AMP and early stopping (maximum 100 epochs, minimum 40, patience 15); seed123 full-data training completed 55 epochs and selected epoch 31 by validation. LPAN uses FP32 and its existing progressive Charbonnier objective. Do not describe all methods as FP32 or exactly 100 epochs.

## LPAN

Pinned commit: b233e652a4cd1532a7e188b18521c688147c4809. Model and objective hashes match the actual baseline run configuration. Seven package files support model/objective and package imports; this is not the full upstream training workflow. The MIT notice is preserved in third_party/LPAN_LICENSE.

## Full-data verification

The 12 full-data source checkpoints are now verified and bound to nine compact models. A portable evaluation entry point is implemented. Portable training and baseline launchers are now implemented. Follow-up work: local archived baseline assets and complete-dataset verification. Original-author LPAN full-data settings are outside the release scope; the retained LPAN source/configs describe the local project adaptation. The original full-data checks used synthetic inputs with trained weights. The subsequent [supplement](SUPPLEMENT.md) includes 30 evaluations on the entire TEST split.
